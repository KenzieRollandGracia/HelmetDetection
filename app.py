import base64
import logging
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from ultralytics import YOLO

import inference_local as core

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("helmet_alpr.web")


# KONFIGURASI

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML = BASE_DIR / "index.html"

MAX_UPLOAD_BYTES = 10 * 1024 * 1024        # 10 MB
MAX_PIXELS = 40_000_000                    # tolak gambar > 40 MP (cegah kehabisan RAM)
RESULT_MAX_WIDTH = 1280                    # gambar hasil diperkecil agar respons ringan
ALLOWED_IMGSZ = (320, 480, 640, 800, 960, 1280)
OCR_GPU = os.getenv("OCR_GPU", "0") == "1"


def find_weights() -> Path:
    env = os.getenv("WEIGHTS")
    candidates = [Path(env)] if env else [BASE_DIR / "models" / "best.pt", BASE_DIR / "best.pt"]
    for p in candidates:
        if p.exists():
            return p
    raise RuntimeError(
        "File model tidak ditemukan. Letakkan best.pt di folder models/ "
        "atau set environment variable WEIGHTS=path/ke/best.pt"
    )



# LIFESPAN: model & OCR dimuat SEKALI saat server start

@asynccontextmanager
async def lifespan(app: FastAPI):
    weights = find_weights()
    log.info("Memuat YOLO: %s", weights)
    model = YOLO(str(weights))

    missing = core.REQUIRED_CLASSES - set(model.names.values())
    if missing:
        raise RuntimeError(
            f"Kelas {sorted(missing)} tidak ada di model. "
            f"Kelas model: {sorted(model.names.values())}"
        )

    ocr = core.PlateOCR(gpu=OCR_GPU)
    app.state.model = model
    app.state.ocr = ocr
    app.state.weights = str(weights)
    app.state.lock = threading.Lock()      # YOLO & EasyOCR tidak dijamin thread-safe
    log.info("Server siap.")
    yield


app = FastAPI(title="Helmet & Plate Detection", lifespan=lifespan)



# FUNGSI BANTU

def b64_image(img: np.ndarray, ext: str = ".jpg", quality: int = 85) -> str:
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext == ".jpg" else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        return ""
    mime = "image/jpeg" if ext == ".jpg" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def run_yolo(model: YOLO, img: np.ndarray, conf: float, imgsz: int) -> List[core.Detection]:
    # agnostic_nms=True: jika satu motor terdeteksi sebagai 'helmet' DAN 'no_helmet',
    # hanya yang confidence-nya tertinggi yang dipertahankan (sama seperti inference_local.py).
    res = model.predict(img, conf=conf, imgsz=imgsz, agnostic_nms=True, verbose=False)[0]
    boxes = res.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    clss = boxes.cls.cpu().numpy().astype(int)
    return [
        core.Detection(model.names[int(k)], float(c), tuple(float(v) for v in b))
        for b, c, k in zip(xyxy, confs, clss)
    ]


def assign_plates(
    dets: List[core.Detection], inside_thr: float, plate_expand: float
) -> Tuple[List[core.BikeGroup], List[core.Detection]]:
    """Hubungkan setiap plat ke motor pemiliknya (spatial logic yang sama dengan
    ViolationProcessor.build_groups). Return (grup motor, plat tanpa pemilik)."""
    bikes = sorted((d for d in dets if d.name in core.BIKE_CLASSES), key=lambda d: d.box[0])
    groups = [core.BikeGroup(det=b, track_id=i + 1) for i, b in enumerate(bikes)]
    unassigned: List[core.Detection] = []

    def ref(g: core.BikeGroup):
        return core.expand_box(g.det.box, plate_expand) if plate_expand > 0 else g.det.box

    for d in dets:
        if d.name != core.PLATE:
            continue
        cands = [g for g in groups if core.is_inside(d.box, ref(g), inside_thr)]
        if not cands:
            unassigned.append(d)
            continue
        owner = min(cands, key=lambda g: core.box_area(g.det.box))   # motor terkecil menang
        owner.plates.append(d)
    return groups, unassigned


def draw_result(
    img: np.ndarray,
    dets: List[core.Detection],
    groups: List[core.BikeGroup],
    plate_texts: dict,
) -> np.ndarray:
    out = img.copy()
    H, W = out.shape[:2]
    scale = max(0.5, W / 1400)             # ukuran teks/garis mengikuti resolusi gambar
    thick = max(2, W // 500)
    group_of = {id(g.det): g for g in groups}

    # motor digambar dulu agar box kecil (plat) tampil di atasnya
    for d in sorted(dets, key=lambda d: d.name not in core.BIKE_CLASSES):
        color = core.COLORS.get(d.name, (255, 255, 255))
        label, t = f"{d.name} {d.conf:.2f}", thick
        g = group_of.get(id(d))
        if g is not None:
            label = f"{d.name} #{g.track_id} {d.conf:.2f}"
            if g.no_helmet:
                label += " | PELANGGAR"
                t = thick * 2
        core.ViolationProcessor._label(out, d.box, color, label, t, scale)

    # teks plat hasil OCR tepat di bawah box plat
    for g in groups:
        plate, text = g.best_plate, plate_texts.get(g.track_id)
        if plate is None or not text:
            continue
        x1, y1, x2, y2 = (int(v) for v in plate.box)
        txt = f"PLAT: {text}"
        font_scale = scale * 1.4
        (tw, th), _ = cv2.getTextSize(txt, core.FONT, font_scale, 2)
        ty = min(H - 4, y2 + th + 12)
        cv2.rectangle(out, (x1, ty - th - 10), (x1 + tw + 10, ty + 6), (255, 0, 0), -1)
        cv2.putText(out, txt, (x1 + 5, ty - 2), core.FONT, font_scale,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return out


def analyze(app: FastAPI, img: np.ndarray, conf: float, imgsz: int,
            inside_thr: float, plate_expand: float, ocr_all: bool) -> dict:
    model, ocr = app.state.model, app.state.ocr
    H, W = img.shape[:2]

    t0 = time.perf_counter()
    dets = run_yolo(model, img, conf, imgsz)
    t_yolo = time.perf_counter() - t0

    groups, unassigned = assign_plates(dets, inside_thr, plate_expand)

    t1 = time.perf_counter()
    vehicles, plate_texts = [], {}
    for g in groups:
        plate = g.best_plate
        item = {
            "id": g.track_id,
            "class": g.det.name,
            "conf": round(g.det.conf, 3),
            "violation": g.no_helmet,
            "box": [int(v) for v in g.det.box],
            "plate": None,
        }
        if plate is not None:
            p = {"det_conf": round(plate.conf, 3),
                 "box": [int(v) for v in plate.box],
                 "ocr": None}
            # OCR hanya untuk pelanggar (atau semua plat jika ocr_all)
            if g.no_helmet or ocr_all:
                crop = core.crop_box(img, plate.box, pad=0.10)
                if crop is not None:
                    text, oc, valid, proc = ocr.read(crop)
                    p["ocr"] = {
                        "text": text,
                        "conf": round(float(oc), 3),
                        "format_valid": bool(valid),
                        "crop": b64_image(crop),
                        "processed": b64_image(proc, ".png") if proc is not None else "",
                    }
                    if text:
                        plate_texts[g.track_id] = text
            item["plate"] = p
        vehicles.append(item)
    t_ocr = time.perf_counter() - t1

    annotated = draw_result(img, dets, groups, plate_texts)
    if W > RESULT_MAX_WIDTH:
        annotated = cv2.resize(annotated, (RESULT_MAX_WIDTH, int(H * RESULT_MAX_WIDTH / W)),
                               interpolation=cv2.INTER_AREA)

    return {
        "image": b64_image(annotated),
        "width": W,
        "height": H,
        "summary": {
            "motorbikes": len(groups),
            "violations": sum(v["violation"] for v in vehicles),
            "plates_read": sum(1 for v in vehicles
                               if v["plate"] and v["plate"]["ocr"] and v["plate"]["ocr"]["text"]),
            "unassigned_plates": len(unassigned),
        },
        "timing_ms": {
            "detect": round(t_yolo * 1000),
            "ocr": round(t_ocr * 1000),
            "total": round((t_yolo + t_ocr) * 1000),
        },
        "vehicles": vehicles,
    }



# ENDPOINT

@app.get("/", include_in_schema=False)
def index():
    if not INDEX_HTML.exists():
        raise HTTPException(404, "static/index.html tidak ditemukan")
    return FileResponse(INDEX_HTML)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "weights": app.state.weights,
        "classes": sorted(app.state.model.names.values()),
        "ocr_gpu": OCR_GPU,
    }


@app.post("/api/detect")
def detect(
    file: UploadFile = File(...),
    conf: float = Form(0.35, ge=0.01, le=0.95),
    imgsz: int = Form(640),
    plate_expand: float = Form(0.0, ge=0.0, le=1.0),
    inside_thr: float = Form(0.5, ge=0.0, le=1.0),
    ocr_all: bool = Form(False),
):
    if imgsz not in ALLOWED_IMGSZ:
        raise HTTPException(422, f"imgsz harus salah satu dari {list(ALLOWED_IMGSZ)}")

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Ukuran file melebihi {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    if not data:
        raise HTTPException(400, "File kosong.")

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "File bukan gambar yang valid. Gunakan JPG, PNG, BMP, atau WebP.")
    if img.shape[0] * img.shape[1] > MAX_PIXELS:
        raise HTTPException(413, "Resolusi gambar terlalu besar. Perkecil dulu (maksimum 40 megapiksel).")

    with app.state.lock:
        result = analyze(app, img, conf, imgsz, inside_thr, plate_expand, ocr_all)

    s = result["summary"]
    log.info("[DETECT] %s | %dx%d | motor=%d pelanggar=%d plat_terbaca=%d | %d ms",
             file.filename, result["width"], result["height"],
             s["motorbikes"], s["violations"], s["plates_read"], result["timing_ms"]["total"])
    return JSONResponse(result)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
    )
