#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
 inference_local.py  -  Deteksi Helm + Pembacaan Plat Nomor (CPU, lokal)
==============================================================================
Pipeline (urutan yang bisa dijelaskan saat live code walkthrough):

  [1] YOLOv8n (best.pt)  -> deteksi 3 kelas (label mengikuti dataset):
                            motorbike_helmet     = motor + pengendara BERHELM
                            motorbike_no_helmet  = motor + pengendara TANPA HELM
                            plate                = plat nomor
  [2] Tracking ByteTrack -> setiap motor mendapat track_id (video)
  [3] Spatial Logic      -> plat "milik" motor mana? (center point + IoA terhadap
                            bbox motor; bbox motor terkecil yang memuat plat menang)
  [4] Aturan pelanggaran -> bbox motor berkelas motorbike_no_helmet => PELANGGAR
  [5] Crop plat + OpenCV -> grayscale, upscaling, CLAHE, threshold (Otsu)
  [6] EasyOCR            -> baca teks plat, rapikan formatnya (mis. "B 1234 XYZ")
  [7] Output             -> gambar bounding box, teks plat di layar,
                            simpan bukti (foto + crop) dan log CSV + log teks

Contoh pemakaian:
  python inference_local.py --source foto.jpg
  python inference_local.py --source folder_gambar/
  python inference_local.py --source rekaman.mp4 --show --save-video
  python inference_local.py --source 0 --show            # webcam
  python inference_local.py --source rekaman.mp4 --ocr-all   # OCR semua plat

Install (sekali saja):
  pip install ultralytics easyocr opencv-python
==============================================================================
"""

import argparse
import csv
import logging
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO
import easyocr

# ==============================================================================
# 1. KONFIGURASI GLOBAL
# ==============================================================================

# Nama kelas (harus sama persis dengan nama saat training di notebook)
BIKE_HELMET = "motorbike_helmet"          # motor + pengendara berhelm
BIKE_NO_HELMET = "motorbike_no_helmet"    # motor + pengendara tanpa helm  => PELANGGAR
PLATE = "plate"
BIKE_CLASSES = {BIKE_HELMET, BIKE_NO_HELMET}
REQUIRED_CLASSES = {BIKE_HELMET, BIKE_NO_HELMET, PLATE}

# Warna bounding box (format OpenCV = BGR, bukan RGB!)
COLORS = {
    BIKE_HELMET:    (0, 255, 0),      # hijau  = aman
    BIKE_NO_HELMET: (0, 0, 255),      # merah  = pelanggar
    PLATE:          (255, 0, 0),      # biru
}

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}

# Karakter yang boleh dibaca OCR (plat Indonesia hanya huruf kapital & angka)
OCR_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

# Pola plat Indonesia: 1-2 huruf (wilayah) + 1-4 angka + 0-3 huruf (seri)
# contoh: B 1234 XYZ | D 123 AB | AB 1234 CD
PLATE_PATTERN = re.compile(r"^([A-Z]{1,2})(\d{1,4})([A-Z]{0,3})$")

FONT = cv2.FONT_HERSHEY_SIMPLEX

CSV_FIELDS = [
    "timestamp", "source", "frame", "track_id", "status",
    "plate_text", "ocr_conf", "plate_format_valid", "plate_det_conf",
    "evidence_image", "bike_crop", "plate_crop", "plate_crop_processed",
]

log = logging.getLogger("helmet_alpr")


# ==============================================================================
# 2. FUNGSI GEOMETRI (inti dari Spatial Logic)
#    Semua box berformat (x1, y1, x2, y2) dalam piksel.
# ==============================================================================
def box_area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def box_center(b) -> Tuple[float, float]:
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def intersection_area(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def center_inside(inner, outer) -> bool:
    """Titik tengah 'inner' berada di dalam 'outer'? (cara paling sederhana)"""
    cx, cy = box_center(inner)
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def ioa(inner, outer) -> float:
    """
    Intersection over Area (dari box kecil / 'inner').
    Beda dengan IoU: pembaginya HANYA luas box kecil, jadi nilainya 1.0
    jika box kecil sepenuhnya di dalam box besar. IoU biasa tidak cocok di sini
    karena box helm jauh lebih kecil dari box motor (IoU-nya selalu kecil).
    """
    a = box_area(inner)
    return intersection_area(inner, outer) / a if a > 0 else 0.0


def is_inside(inner, outer, ioa_thr: float) -> bool:
    """Kriteria 'milik' = titik tengah di dalam ATAU sebagian besar area di dalam."""
    return center_inside(inner, outer) or ioa(inner, outer) >= ioa_thr


def expand_box(b, ratio: float):
    """
    Perlebar box ke samping (ratio/2 di tiap sisi) dan ke BAWAH (ratio x tinggi).
    Dipakai hanya untuk mencocokkan plat ke box motor: jika box motor hanya menutupi
    badan/pengendara, plat (di belakang motor) bisa jatuh sedikit di bawah box itu.
    """
    w, h = b[2] - b[0], b[3] - b[1]
    return (b[0] - w * ratio / 2, b[1], b[2] + w * ratio / 2, b[3] + h * ratio)


def crop_box(img: np.ndarray, box, pad: float = 0.0) -> Optional[np.ndarray]:
    """Crop gambar sesuai box + padding relatif (pad=0.1 -> 10% lebih lebar)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1 = int(max(0, x1 - bw * pad))
    y1 = int(max(0, y1 - bh * pad))
    x2 = int(min(w, x2 + bw * pad))
    y2 = int(min(h, y2 + bh * pad))
    if x2 <= x1 or y2 <= y1:
        return None
    return img[y1:y2, x1:x2].copy()


# ==============================================================================
# 3. STRUKTUR DATA
# ==============================================================================
@dataclass
class Detection:
    name: str                     # nama kelas
    conf: float                   # confidence YOLO
    box: Tuple[float, float, float, float]
    track_id: Optional[int] = None


@dataclass
class BikeGroup:
    """Satu motor (box motorbike_helmet / motorbike_no_helmet) beserta plat di dalamnya."""
    det: Detection
    track_id: Optional[int]
    plates: List[Detection] = field(default_factory=list)

    @property
    def no_helmet(self) -> bool:
        return self.det.name == BIKE_NO_HELMET

    @property
    def best_plate(self) -> Optional[Detection]:
        # Jika ada >1 plat dalam satu motor, pakai yang confidence-nya tertinggi
        return max(self.plates, key=lambda d: d.conf) if self.plates else None


@dataclass
class Record:
    """Catatan satu kejadian (satu track_id) -> menjadi satu baris CSV."""
    track_id: int
    frame: int
    timestamp: str
    base_name: str                       # dasar nama file bukti
    status: str = "VIOLATION"
    plate_text: str = ""
    ocr_conf: float = 0.0
    plate_valid: bool = False
    plate_det_conf: float = 0.0
    ocr_tries: int = 0
    last_ocr_frame: int = -10 ** 9
    bike_box: Optional[tuple] = None
    plate_box: Optional[tuple] = None
    proc_img: Optional[np.ndarray] = None   # hasil preprocessing plat (sementara)
    dirty: bool = True                      # True = ada data baru yg harus disimpan
    evidence: str = ""
    bike_crop: str = ""
    plate_crop: str = ""
    plate_proc: str = ""

    def score(self) -> float:
        return self.ocr_conf + (0.3 if self.plate_valid else 0.0)


# ==============================================================================
# 4. OCR PLAT NOMOR (Preprocessing OpenCV + EasyOCR)
# ==============================================================================
def preprocess_plate(crop: np.ndarray, target_h: int = 120) -> Dict[str, np.ndarray]:
    """
    Memperjelas crop plat sebelum dibaca OCR. Mengembalikan 2 varian:
      - "gray"   : grayscale + upscaling + CLAHE (kontras lokal)
      - "thresh" : hasil binarisasi Otsu (teks hitam, latar putih)
    Kedua varian dicoba, lalu hasil OCR terbaik yang dipakai.
    """
    h, w = crop.shape[:2]

    # (a) UPSCALING: crop plat dari jarak jauh sangat kecil (mis. 20 px tinggi).
    #     OCR jauh lebih akurat jika tinggi teks >= ~100 px. Pakai INTER_CUBIC.
    scale = min(6.0, max(2.0, target_h / max(h, 1)))
    big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # (b) GRAYSCALE: warna tidak relevan untuk baca huruf, hilangkan noise warna.
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)

    # (c) Denoise ringan yang menjaga tepi huruf (bilateral filter).
    gray = cv2.bilateralFilter(gray, 7, 50, 50)

    # (d) CLAHE: pemerataan kontras lokal, membantu plat terkena bayangan/silau.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # (e) THRESHOLDING Otsu: pisahkan teks vs latar otomatis.
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Plat Indonesia pribadi = latar HITAM, huruf PUTIH. OCR lebih nyaman dengan
    # huruf hitam di latar putih -> jika piksel mayoritas gelap, balik (invert).
    if thresh.mean() < 127:
        thresh = cv2.bitwise_not(thresh)

    # (f) Border putih: EasyOCR sering gagal jika huruf menempel ke tepi gambar.
    thresh = cv2.copyMakeBorder(thresh, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
    gray = cv2.copyMakeBorder(gray, 10, 10, 10, 10, cv2.BORDER_REPLICATE)
    return {"gray": gray, "thresh": thresh}


def format_plate(raw: str) -> Tuple[str, bool]:
    """Bersihkan teks OCR & rapikan jadi 'B 1234 XYZ'. Return (teks, format_valid)."""
    s = re.sub(r"[^A-Z0-9]", "", raw.upper())
    m = PLATE_PATTERN.match(s)
    if m:
        return " ".join(g for g in m.groups() if g), True
    return s, False


class PlateOCR:
    def __init__(self, gpu: bool = False):
        log.info("Memuat EasyOCR (pertama kali akan mengunduh model, mohon tunggu)...")
        self.reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)

    def _read_variant(self, img: np.ndarray) -> Tuple[str, float]:
        results = self.reader.readtext(
            img, allowlist=OCR_ALLOWLIST, detail=1, paragraph=False
        )
        if not results:
            return "", 0.0

        # Plat Indonesia punya baris kecil di bawah (bulan/tahun berlaku, mis. "05.27").
        # Buang teks yang tingginya < 50% dari teks tertinggi supaya tidak ikut terbaca.
        heights = [max(p[1] for p in bb) - min(p[1] for p in bb) for bb, _, _ in results]
        hmax = max(heights)
        kept = [
            (min(p[0] for p in bb), txt, cf)
            for (bb, txt, cf), h in zip(results, heights)
            if h >= 0.5 * hmax
        ]
        kept.sort(key=lambda t: t[0])                 # urutkan kiri -> kanan
        raw = "".join(t[1] for t in kept)
        conf = float(np.mean([t[2] for t in kept])) if kept else 0.0
        return raw, conf

    def read(self, crop: np.ndarray):
        """Return (teks, ocr_conf, format_valid, gambar_preprocess_terbaik)."""
        h, w = crop.shape[:2]
        if h < 10 or w < 30:               # terlalu kecil, OCR hanya buang waktu
            return "", 0.0, False, None

        best = ("", 0.0, False, None, -1.0)   # text, conf, valid, img, score
        for _, img in preprocess_plate(crop).items():
            raw, conf = self._read_variant(img)
            text, valid = format_plate(raw)
            if not text:
                continue
            score = conf + (0.3 if valid else 0.0)  # bonus jika sesuai pola plat RI
            if score > best[4]:
                best = (text, conf, valid, img, score)
        return best[:4]


# ==============================================================================
# 5. PROCESSOR UTAMA (deteksi -> logika -> OCR -> gambar -> simpan -> log)
# ==============================================================================
class ViolationProcessor:
    def __init__(self, args, model: YOLO, ocr: PlateOCR):
        self.args = args
        self.model = model
        self.ocr = ocr

        names = set(model.names.values())
        missing = REQUIRED_CLASSES - names
        if missing:
            raise SystemExit(
                f"[ERROR] Kelas {missing} tidak ada di model. "
                f"Kelas model: {sorted(names)}"
            )

        # Siapkan folder output
        self.out = Path(args.out)
        self.dirs = {k: self.out / k for k in
                     ("evidence", "bike_crops", "plate_crops", "plate_proc", "annotated")}
        for d in self.dirs.values():
            d.mkdir(parents=True, exist_ok=True)

        # File log CSV
        self.csv_path = self.out / "violations.csv"
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

        # State per-sumber (di-reset setiap ganti video/gambar)
        self.records: Dict[int, Record] = {}
        self.hits: Dict[int, int] = {}     # berapa frame track_id terlihat no_helmet
        self.source_name = ""
        self.source_tag = ""
        self.min_hits = args.min_hits
        self.is_video = False

    # ---------------------------------------------------------------- sumber
    def begin_source(self, name: str, is_video: bool):
        self.flush()
        self.source_name = name
        self.source_tag = re.sub(r"[^A-Za-z0-9_-]", "_", Path(name).stem or name)
        # Video: butuh beberapa frame berturut-turut agar tidak false alarm.
        # Gambar tunggal: 1 kali deteksi sudah cukup.
        self.is_video = is_video
        self.min_hits = self.args.min_hits if is_video else 1
        if is_video:
            self.model.predictor = None    # reset tracker agar ID mulai dari awal

    # ---------------------------------------------------------------- deteksi
    def detect(self, frame: np.ndarray, use_tracking: bool) -> List[Detection]:
        a = self.args
        if use_tracking:
            # model.track = deteksi + ByteTrack -> setiap objek punya ID konsisten
            res = self.model.track(frame, persist=True, tracker="bytetrack.yaml",
                                   conf=a.conf, imgsz=a.imgsz, agnostic_nms=True,
                                   verbose=False)[0]
        else:
            # agnostic_nms=True: jika satu motor terdeteksi sebagai 'helmet' DAN 'no_helmet'
            # sekaligus, hanya yang confidence-nya tertinggi yang dipertahankan.
            res = self.model.predict(frame, conf=a.conf, imgsz=a.imgsz,
                                     agnostic_nms=True, verbose=False)[0]

        dets: List[Detection] = []
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return dets
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        ids = (boxes.id.cpu().numpy().astype(int)
               if boxes.id is not None else [None] * len(xyxy))
        for b, c, k, i in zip(xyxy, confs, clss, ids):
            dets.append(Detection(self.model.names[int(k)], float(c),
                                  tuple(float(v) for v in b),
                                  int(i) if i is not None else None))
        return dets

    # --------------------------------------------------------------- diagnosa
    def report_detections(self, dets: List[Detection], frame_idx: int):
        """Ringkas hasil YOLO mentah (sebelum logika pelanggaran) agar mudah men-debug."""
        a = self.args
        if self.is_video and not a.debug:
            return                                   # video: hanya tampil jika --debug
        counts = Counter(d.name for d in dets)
        if not dets:
            log.warning("[DETEKSI] %s: TIDAK ADA objek di atas conf=%.2f. Coba --conf 0.05 "
                        "dan/atau --imgsz 960. Jika tetap kosong, masalahnya ada di model/"
                        "training (bukan di script ini).", self.source_name, a.conf)
            return
        log.info("[DETEKSI] %s (frame %s): %s", self.source_name, frame_idx,
                 ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
        for name in sorted(REQUIRED_CLASSES - set(counts)):
            log.info("           (kelas '%s' tidak terdeteksi)", name)
        if a.debug:
            for d in dets:
                log.info("           %-14s conf=%.2f box=%s", d.name, d.conf,
                         tuple(int(v) for v in d.box))

    # ----------------------------------------------------------- spatial logic
    def build_groups(self, dets: List[Detection], use_tracking: bool) -> List[BikeGroup]:
        """Hubungkan setiap plat ke motor pemiliknya."""
        bikes = sorted((d for d in dets if d.name in BIKE_CLASSES),
                       key=lambda d: d.box[0])
        groups = []
        for i, b in enumerate(bikes):
            # Video: pakai ID dari tracker. Gambar: beri nomor urut 1,2,3...
            tid = b.track_id if use_tracking else i + 1
            groups.append(BikeGroup(det=b, track_id=tid))

        for d in dets:
            if d.name != PLATE:
                continue

            # Area pencocokan boleh diperlebar (--plate-expand, default 0)
            def ref(g):
                if self.args.plate_expand > 0:
                    return expand_box(g.det.box, self.args.plate_expand)
                return g.det.box

            cands = [g for g in groups
                     if is_inside(d.box, ref(g), self.args.inside_thr)]
            if not cands:
                continue
            # Jika motor saling tumpang tindih, pilih bbox motor TERKECIL
            # (paling spesifik) sebagai pemilik plat.
            owner = min(cands, key=lambda g: box_area(g.det.box))
            owner.plates.append(d)
        return groups

    # ---------------------------------------------------------------- proses
    def process(self, frame: np.ndarray, frame_idx: int, use_tracking: bool) -> np.ndarray:
        a = self.args
        dets = self.detect(frame, use_tracking)
        self.report_detections(dets, frame_idx)
        groups = self.build_groups(dets, use_tracking)
        group_of = {id(g.det): g for g in groups}

        for g in groups:
            tid = g.track_id
            if tid is None:                # tracker belum memberi ID -> lewati
                continue

            # ---- ATURAN PELANGGARAN: kelas motor = motorbike_no_helmet ----
            if g.no_helmet:
                self.hits[tid] = self.hits.get(tid, 0) + 1
            confirmed = self.hits.get(tid, 0) >= self.min_hits
            g.confirmed = confirmed                          # type: ignore[attr-defined]

            # OCR hanya untuk pelanggar (atau semua plat jika --ocr-all)
            plate = g.best_plate
            eligible = confirmed or (a.ocr_all and plate is not None)
            if not eligible:
                continue

            rec = self.records.get(tid)
            if rec is None:
                ts = datetime.now()
                rec = Record(
                    track_id=tid, frame=frame_idx,
                    timestamp=ts.strftime("%Y-%m-%d %H:%M:%S"),
                    base_name=f"{self.source_tag}_id{tid}_{ts.strftime('%Y%m%d_%H%M%S')}",
                )
                self.records[tid] = rec
                if confirmed:
                    log.info("[PELANGGARAN] track_id=%s terdeteksi TANPA HELM "
                             "(sumber=%s, frame=%s)", tid, self.source_name, frame_idx)

            new_status = "VIOLATION" if confirmed else "NO_VIOLATION"
            if new_status != rec.status:
                rec.status, rec.dirty = new_status, True
            rec.bike_box = g.det.box
            g.rec = rec                                      # type: ignore[attr-defined]

            # ---- CROP PLAT + OCR (dibatasi agar CPU tidak kewalahan) ----
            if (plate is not None and rec.ocr_tries < a.max_ocr
                    and frame_idx - rec.last_ocr_frame >= a.ocr_every):
                crop = crop_box(frame, plate.box, pad=0.10)
                if crop is not None:
                    text, conf, valid, proc = self.ocr.read(crop)
                    rec.ocr_tries += 1
                    rec.last_ocr_frame = frame_idx
                    if text:
                        cand = conf + (0.3 if valid else 0.0)
                        if cand > rec.score():               # simpan hasil TERBAIK saja
                            rec.plate_text, rec.ocr_conf = text, conf
                            rec.plate_valid, rec.proc_img = valid, proc
                            rec.plate_box, rec.plate_det_conf = plate.box, plate.conf
                            rec.dirty = True
                            log.info("[PLAT TERBACA] track_id=%s -> \"%s\" "
                                     "(ocr_conf=%.2f, format_valid=%s)",
                                     tid, text, conf, valid)

        annotated = self.draw(frame, dets, group_of)

        # ---- Simpan bukti HANYA untuk record yang baru / membaik ----
        for rec in self.records.values():
            if rec.dirty:
                self.save_files(rec, frame, annotated)
        return annotated

    # ------------------------------------------------------------- menggambar
    @staticmethod
    def _label(img, box, color, text, thickness=2, text_scale=0.5):
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        (tw, th), _ = cv2.getTextSize(text, FONT, text_scale, 1)
        ty = max(y1, th + 8)
        cv2.rectangle(img, (x1, ty - th - 8), (x1 + tw + 6, ty), color, -1)
        # warna teks: hitam di latar terang, putih di latar gelap
        lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
        tc = (0, 0, 0) if lum > 128 else (255, 255, 255)
        cv2.putText(img, text, (x1 + 3, ty - 5), FONT, text_scale, tc, 1, cv2.LINE_AA)

    def draw(self, frame, dets, group_of) -> np.ndarray:
        img = frame.copy()
        # motor digambar dulu agar box kecil (plat) tampil di atasnya
        for d in sorted(dets, key=lambda d: d.name not in BIKE_CLASSES):
            color = COLORS.get(d.name, (255, 255, 255))
            label = f"{d.name} {d.conf:.2f}"
            thick = 2
            if d.name in BIKE_CLASSES:
                g = group_of.get(id(d))
                if g is not None and g.track_id is not None:
                    label = f"{d.name} #{g.track_id} {d.conf:.2f}"
                    if getattr(g, "confirmed", False):
                        label += " | PELANGGAR"
                        thick = 4          # tebalkan box pelanggar
            self._label(img, d.box, color, label, thick)

            # Tampilkan teks plat hasil OCR tepat di bawah box plat
            if d.name == PLATE:
                for g in group_of.values():
                    rec = getattr(g, "rec", None)
                    if g.best_plate is d and rec is not None and rec.plate_text:
                        x1, y1, x2, y2 = (int(v) for v in d.box)
                        txt = f"PLAT: {rec.plate_text}"
                        (tw, th), _ = cv2.getTextSize(txt, FONT, 0.8, 2)
                        ty = min(img.shape[0] - 4, y2 + th + 10)
                        cv2.rectangle(img, (x1, ty - th - 8), (x1 + tw + 8, ty + 4),
                                      (255, 0, 0), -1)
                        cv2.putText(img, txt, (x1 + 4, ty - 2), FONT, 0.8,
                                    (255, 255, 255), 2, cv2.LINE_AA)

        n_viol = sum(r.status == "VIOLATION" for r in self.records.values())
        cv2.putText(img, f"Pelanggar: {n_viol}", (10, 28), FONT, 0.8,
                    (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(img, f"Deteksi: {len(dets)} (conf>={self.args.conf})", (10, 56), FONT,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)
        return img

    # ----------------------------------------------------------------- simpan
    def save_files(self, rec: Record, frame: np.ndarray, annotated: np.ndarray):
        """Simpan foto bukti + crop. Nama file tetap -> otomatis menimpa versi lama
        saat hasil OCR membaik."""
        def rel(p: Path) -> str:
            return p.relative_to(self.out).as_posix()

        p = self.dirs["evidence"] / f"{rec.base_name}.jpg"
        cv2.imwrite(str(p), annotated)
        rec.evidence = rel(p)

        if rec.bike_box is not None:
            c = crop_box(frame, rec.bike_box)
            if c is not None:
                p = self.dirs["bike_crops"] / f"{rec.base_name}_bike.jpg"
                cv2.imwrite(str(p), c)
                rec.bike_crop = rel(p)

        if rec.plate_box is not None:
            c = crop_box(frame, rec.plate_box, pad=0.10)
            if c is not None:
                p = self.dirs["plate_crops"] / f"{rec.base_name}_plate.jpg"
                cv2.imwrite(str(p), c)
                rec.plate_crop = rel(p)
        if rec.proc_img is not None:
            p = self.dirs["plate_proc"] / f"{rec.base_name}_plate_proc.png"
            cv2.imwrite(str(p), rec.proc_img)
            rec.plate_proc = rel(p)
        rec.dirty = False

    # -------------------------------------------------------------------- log
    def flush(self):
        """Tulis semua record sumber saat ini ke CSV + log teks, lalu kosongkan."""
        if not self.records:
            return
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            for rec in self.records.values():
                row = {
                    "timestamp": rec.timestamp,
                    "source": self.source_name,
                    "frame": rec.frame,
                    "track_id": rec.track_id,
                    "status": rec.status,
                    "plate_text": rec.plate_text or "TIDAK_TERBACA",
                    "ocr_conf": f"{rec.ocr_conf:.3f}",
                    "plate_format_valid": rec.plate_valid,
                    "plate_det_conf": f"{rec.plate_det_conf:.3f}",
                    "evidence_image": rec.evidence,
                    "bike_crop": rec.bike_crop,
                    "plate_crop": rec.plate_crop,
                    "plate_crop_processed": rec.plate_proc,
                }
                w.writerow(row)
                log.info("[LOG] %s | id=%s | %s | plat=%s | foto=%s",
                         rec.timestamp, rec.track_id, rec.status,
                         row["plate_text"], rec.evidence)
        self.records.clear()
        self.hits.clear()


# ==============================================================================
# 6. RUNNER: gambar, video, webcam
# ==============================================================================
def show_frame(win: str, img: np.ndarray, wait: int) -> bool:
    """Tampilkan frame (diperkecil jika terlalu besar). Return True jika user tekan 'q'."""
    h, w = img.shape[:2]
    if w > 1280:
        img = cv2.resize(img, (1280, int(h * 1280 / w)))
    cv2.imshow(win, img)
    return (cv2.waitKey(wait) & 0xFF) == ord("q")


def run_image(proc: ViolationProcessor, path: Path, args) -> bool:
    frame = cv2.imread(str(path))
    if frame is None:
        log.warning("Gagal membaca gambar: %s", path)
        return False
    proc.begin_source(path.name, is_video=False)
    t0 = time.time()
    annotated = proc.process(frame, 0, use_tracking=False)
    log.info("Gambar %s selesai (%.2f detik)", path.name, time.time() - t0)
    proc.flush()
    cv2.imwrite(str(proc.dirs["annotated"] / f"{path.stem}_annotated.jpg"), annotated)
    return show_frame("Helmet & Plate Detection", annotated, 0) if args.show else False


def run_video(proc: ViolationProcessor, src, label: str, args) -> bool:
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        log.error("Tidak bisa membuka sumber video: %s", src)
        return False
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = None
    quit_all = False
    proc.begin_source(label, is_video=True)
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if args.vid_stride > 1 and idx % args.vid_stride:
                continue        # lewati frame agar CPU laptop sanggup real-time
            t0 = time.time()
            annotated = proc.process(frame, idx, use_tracking=True)
            fps = 1.0 / max(time.time() - t0, 1e-6)
            cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 84), FONT, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)

            if args.save_video:
                if writer is None:
                    hh, ww = annotated.shape[:2]
                    outp = proc.dirs["annotated"] / f"{proc.source_tag}_annotated.mp4"
                    writer = cv2.VideoWriter(str(outp), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps_in / max(args.vid_stride, 1), (ww, hh))
                writer.write(annotated)
            if args.show and show_frame("Helmet & Plate Detection", annotated, 1):
                quit_all = True
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        proc.flush()           # pastikan log tertulis walau dihentikan di tengah jalan
    return quit_all


# ==============================================================================
# 7. MAIN
# ==============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Deteksi helm + OCR plat nomor (CPU)")
    p.add_argument("--weights", default="best.pt", help="path model hasil training")
    p.add_argument("--source", required=True,
                   help="file gambar/video, folder, atau index webcam (mis. 0)")
    p.add_argument("--out", default="output", help="folder hasil")
    p.add_argument("--conf", type=float, default=0.35, help="threshold confidence YOLO")
    p.add_argument("--imgsz", type=int, default=640, help="ukuran input YOLO")
    p.add_argument("--inside-thr", type=float, default=0.5,
                   help="batas IoA agar plat dianggap 'di dalam' box motor")
    p.add_argument("--plate-expand", type=float, default=0.0,
                   help="perlebar box motor (ke samping & bawah) saat mencocokkan plat; "
                        "coba 0.3 jika plat sering tidak terhubung ke motornya")
    p.add_argument("--min-hits", type=int, default=3,
                   help="(video) jumlah frame no_helmet sebelum dianggap pelanggar")
    p.add_argument("--ocr-every", type=int, default=10,
                   help="(video) jeda antar OCR pada track yang sama (dalam frame)")
    p.add_argument("--max-ocr", type=int, default=8,
                   help="maksimum percobaan OCR per track_id")
    p.add_argument("--vid-stride", type=int, default=1,
                   help="proses setiap N frame (naikkan jika CPU lambat)")
    p.add_argument("--ocr-all", action="store_true",
                   help="OCR juga untuk motor yang TIDAK melanggar tapi punya plat")
    p.add_argument("--debug", action="store_true",
                   help="cetak semua deteksi mentah YOLO (kelas, conf, box) di setiap frame")
    p.add_argument("--show", action="store_true", help="tampilkan jendela preview")
    p.add_argument("--save-video", action="store_true", help="simpan video beranotasi")
    p.add_argument("--ocr-gpu", action="store_true", help="EasyOCR pakai GPU (default CPU)")
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.FileHandler(out / "run.log", encoding="utf-8"),
                  logging.StreamHandler(sys.stdout)],   # StreamHandler = print ke layar
    )

    if not Path(args.weights).exists():
        raise SystemExit(f"[ERROR] File model tidak ditemukan: {args.weights}")

    log.info("Memuat YOLO: %s", args.weights)
    model = YOLO(args.weights)
    ocr = PlateOCR(gpu=args.ocr_gpu)
    proc = ViolationProcessor(args, model, ocr)

    # ---- Tentukan jenis sumber ----
    src = args.source
    try:
        if src.isdigit():                                # webcam
            run_video(proc, int(src), f"webcam{src}", args)
        else:
            p = Path(src)
            if not p.exists():
                raise SystemExit(f"[ERROR] Sumber tidak ditemukan: {src}")
            files = sorted(f for f in p.iterdir() if f.is_file()) if p.is_dir() else [p]
            for f in files:
                ext = f.suffix.lower()
                if ext in IMAGE_EXT:
                    if run_image(proc, f, args):
                        break
                elif ext in VIDEO_EXT:
                    if run_video(proc, str(f), f.name, args):
                        break
    finally:
        proc.flush()
        cv2.destroyAllWindows()
    log.info("Selesai. Hasil: %s | Log CSV: %s", out.resolve(), proc.csv_path)


if __name__ == "__main__":
    main()
