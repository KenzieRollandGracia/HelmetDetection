# Deteksi Pelanggaran Helm & Pembacaan Plat Nomor Motor (YOLOv8 + EasyOCR)

Proyek Computer Vision untuk mendeteksi **pengendara motor tanpa helm** dan membaca **plat nomornya** secara otomatis dari gambar, video, atau webcam. Model dilatih dengan **YOLOv8n** pada gabungan dua dataset Roboflow, lalu dijalankan di laptop (CPU) menggunakan pipeline: deteksi → tracking → spatial logic → preprocessing → OCR → log bukti pelanggaran.

> ⚠️ Proyek ini dibuat untuk **tujuan pembelajaran/akademik**. Lihat bagian [Etika & Privasi](#-etika--privasi).

<!-- TODO: taruh demo di sini. Contoh: ![Demo](assets/demo.gif) -->

---

## ✨ Fitur

- Deteksi 3 kelas dalam satu model: `motorbike_helmet`, `motorbike_no_helmet`, `plate`
- **Tracking ByteTrack** pada video, setiap motor mendapat `track_id` yang konsisten
- **Spatial logic**: plat dihubungkan ke motor pemiliknya (titik tengah + IoA, motor terkecil menang)
- **Konfirmasi pelanggaran** lewat beberapa frame berturut-turut (`--min-hits`) untuk mengurangi false alarm
- **Preprocessing plat** (upscaling, grayscale, bilateral filter, CLAHE, Otsu) dan **EasyOCR** dengan validasi format plat Indonesia
- **Penyimpanan bukti**: foto beranotasi, crop motor, crop plat, serta log `violations.csv` dan `run.log`
- Mendukung gambar, folder gambar, video, dan webcam

---

## 🧭 Alur Pipeline

```mermaid
flowchart LR
    A[Gambar / Video / Webcam] --> B[YOLOv8n<br/>3 kelas]
    B --> C[ByteTrack<br/>track_id]
    C --> D[Spatial Logic<br/>plat ↔ motor]
    D --> E{Kelas motor =<br/>no_helmet?}
    E -- tidak --> F[Abaikan]
    E -- ya, ≥ min-hits frame --> G[Crop plat]
    G --> H[Preprocessing OpenCV]
    H --> I[EasyOCR]
    I --> J[Validasi format<br/>plat Indonesia]
    J --> K[Bukti + violations.csv]
```

| Tahap | Keterangan |
|---|---|
| 1. Deteksi | YOLOv8n mendeteksi `motorbike_helmet`, `motorbike_no_helmet`, `plate` |
| 2. Tracking | ByteTrack memberi ID pada tiap motor (khusus video) |
| 3. Spatial logic | Plat dianggap milik motor jika titik tengahnya di dalam box motor atau IoA ≥ `--inside-thr` |
| 4. Aturan pelanggaran | Motor berkelas `motorbike_no_helmet` yang terlihat ≥ `--min-hits` frame = pelanggar |
| 5. Preprocessing | Upscaling, grayscale, bilateral filter, CLAHE, threshold Otsu (2 varian: `gray` & `thresh`) |
| 6. OCR | EasyOCR (allowlist huruf kapital + angka). Teks kecil (bulan/tahun berlaku) dibuang, hasil terbaik dipilih |
| 7. Output | Gambar beranotasi, crop bukti, log CSV dan log teks |

---

## 📦 Dataset

Dua dataset dari Roboflow Universe digabung menjadi **3 kelas target** lewat *class remapping*:

| Sumber | Versi | Kelas asli → kelas target |
|---|---|---|
| [karabuk-university-hqtax/motorbike-and-helmet-detect](https://universe.roboflow.com/karabuk-university-hqtax/motorbike-and-helmet-detect) | 8 | `motorbike and helmet` → `motorbike_helmet`<br>`motorbike and no helmet` → `motorbike_no_helmet` |
| [habib-robbani/indonesian-motorcycle-plate](https://universe.roboflow.com/habib-robbani/indonesian-motorcycle-plate) | 1 | `plate` → `plate`<br>`motor` → *dibuang* |

Kelas `motor` dari dataset plat sengaja dibuang karena boxnya tidak membawa informasi helm sehingga bertabrakan dengan label dataset Karabuk.

**Statistik dataset gabungan**

| Sumber / split | Gambar | `motorbike_helmet` | `motorbike_no_helmet` | `plate` |
|---|---:|---:|---:|---:|
| karabuk / train | 1.562 | 1.218 | 688 | 0 |
| karabuk / valid | 438 | 331 | 201 | 0 |
| karabuk / test | 219 | 177 | 91 | 0 |
| plateid / train | 414 | 0 | 0 | 476 |
| plateid / valid* | 72 | 0 | 0 | 84 |

\* Dataset plat tidak punya split `valid`, sehingga 15% dari train dipisahkan secara acak.

Kedua dataset berlisensi **CC BY 4.0**. Lihat bagian [Atribusi](#-atribusi--lisensi).

---

## 📊 Hasil Training

- Model: `yolov8n.pt` (pretrained COCO) → fine-tune 3 kelas
- Konfigurasi: `epochs=35`, `imgsz=640`, `batch=16`, `patience=15`, `close_mosaic=10`, GPU Tesla T4 (Google Colab)
- Evaluasi pada split **validasi** (510 gambar, 616 instance)

| Kelas | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| **Semua kelas** | **0,905** | **0,842** | **0,920** | **0,766** |
| `motorbike_helmet` | 0,815 | 0,767 | 0,864 | 0,767 |
| `motorbike_no_helmet` | 0,942 | 0,841 | 0,933 | 0,861 |
| `plate` | 0,958 | 0,917 | 0,962 | 0,669 |

Kecepatan inference YOLO ≈ 4,1 ms/gambar di T4 (belum termasuk OCR).

<!-- TODO: tambahkan confusion matrix, kurva PR, dan results.png dari folder runs/ -->
<!-- ![Confusion Matrix](assets/confusion_matrix_normalized.png) -->

---

## 🗂️ Struktur Repository

```
.
├── README.md
├── requirements.txt
├── train_colab.ipynb        # training di Google Colab (merge dataset → train → evaluasi)
├── inference_local.py       # inference lokal: gambar / video / webcam
├── models/
│   └── best.pt              # bobot hasil training (atau unduh dari Releases)
├── assets/                  # screenshot, GIF demo, confusion matrix
└── samples/                 # contoh gambar/video uji (opsional)
```

---

## 🚀 Instalasi

```bash
git clone https://github.com/<username>/<nama-repo>.git
cd <nama-repo>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

> Saat pertama kali dijalankan, EasyOCR akan mengunduh model OCR-nya (butuh internet).

---

## 🧠 Training (Google Colab)

1. Buka `train_colab.ipynb` di Google Colab, lalu pilih **Runtime → Change runtime type → T4 GPU**.
2. Simpan API key Roboflow di **Colab Secrets** (ikon 🔑) dengan nama `ROBOFLOW_API_KEY`. **Jangan menulis API key langsung di dalam notebook.**
3. Jalankan sel dari atas ke bawah:
   - Download dua dataset dan gabungkan menjadi 3 kelas
   - Cek visual label, lalu training YOLOv8n
   - Evaluasi (mAP, confusion matrix) dan uji pada foto sendiri
4. Unduh `best.pt` dan letakkan di folder `models/`.

<!-- TODO (opsional): tambahkan badge "Open in Colab" setelah repo dipublish -->

---

## 🎥 Inference Lokal

```bash
# Satu gambar
python inference_local.py --weights models/best.pt --source foto.jpg

# Folder gambar
python inference_local.py --weights models/best.pt --source folder_gambar/

# Video, tampilkan preview dan simpan video hasil
python inference_local.py --weights models/best.pt --source rekaman.mp4 --show --save-video

# Webcam
python inference_local.py --weights models/best.pt --source 0 --show

# Baca plat semua motor (bukan hanya pelanggar)
python inference_local.py --weights models/best.pt --source rekaman.mp4 --ocr-all
```

Tekan `q` pada jendela preview untuk berhenti.

### Argumen

| Argumen | Default | Fungsi |
|---|---|---|
| `--weights` | `best.pt` | Path model hasil training |
| `--source` | *(wajib)* | File gambar/video, folder, atau index webcam (mis. `0`) |
| `--out` | `output` | Folder hasil |
| `--conf` | `0.35` | Threshold confidence YOLO |
| `--imgsz` | `640` | Ukuran input YOLO (coba `960` untuk plat kecil/jauh) |
| `--inside-thr` | `0.5` | Batas IoA agar plat dianggap berada di dalam box motor |
| `--plate-expand` | `0.0` | Perlebar box motor saat mencocokkan plat (coba `0.3` bila plat sering tidak terhubung) |
| `--min-hits` | `3` | (Video) jumlah frame `no_helmet` sebelum dianggap pelanggar |
| `--ocr-every` | `10` | (Video) jeda antar OCR pada track yang sama (frame) |
| `--max-ocr` | `8` | Maksimum percobaan OCR per `track_id` |
| `--vid-stride` | `1` | Proses setiap N frame (naikkan bila CPU lambat) |
| `--ocr-all` | off | OCR juga untuk motor yang tidak melanggar |
| `--debug` | off | Cetak semua deteksi mentah YOLO |
| `--show` | off | Tampilkan jendela preview |
| `--save-video` | off | Simpan video beranotasi |
| `--ocr-gpu` | off | EasyOCR memakai GPU |

### Struktur output

```
output/
├── evidence/        # foto bukti beranotasi
├── bike_crops/      # crop motor + pengendara
├── plate_crops/     # crop plat asli
├── plate_proc/      # crop plat setelah preprocessing (yang dibaca OCR)
├── annotated/       # gambar/video hasil deteksi
├── violations.csv   # log pelanggaran
└── run.log          # log proses
```

Kolom `violations.csv`: `timestamp, source, frame, track_id, status, plate_text, ocr_conf, plate_format_valid, plate_det_conf, evidence_image, bike_crop, plate_crop, plate_crop_processed`

---

## ⚠️ Keterbatasan

- **Label tidak lengkap pada data gabungan.** Gambar Karabuk tidak punya label plat (plat yang tampak dianggap *background*), sedangkan gambar dataset plat tidak punya label motor. Akibatnya recall `plate` pada foto jalan bisa lebih rendah daripada angka validasi.
- **Domain gap.** Dataset helm (Karabuk University) belum tentu mewakili kondisi jalan, jenis motor, dan gaya helm di Indonesia.
- **Plat kecil/jauh/blur** sulit dideteksi dan dibaca. Pada satu foto uji di luar dataset, hasil deteksi sangat bergantung pada `imgsz` (640 vs 960), jadi hasil bisa berubah antar resolusi.
- **Validasi plat belum bebas dari kebocoran.** Split `valid` dataset plat diambil acak dari train, sehingga foto yang mirip (sesi pengambilan sama) bisa muncul di kedua split.
- **OCR belum dievaluasi secara kuantitatif.** Dataset plat hanya berisi bounding box tanpa teks plat, sehingga akurasi OCR (exact match / CER) belum diukur.
- Hasil evaluasi di atas memakai split validasi, bukan split `test`.

---

## 🛣️ Rencana Pengembangan

- [ ] Evaluasi pada split `test` dan pada foto/video jalan Indonesia yang dilabeli sendiri
- [ ] Ukur akurasi OCR (exact match & Character Error Rate) pada ±50 plat yang dilabeli manual
- [ ] Latih dengan `imgsz=960` untuk plat kecil
- [ ] Tambah data jalan Indonesia dengan label lengkap (motor + status helm + plat)
- [ ] Bandingkan `yolov8n` vs `yolov8s`, serta EasyOCR vs PaddleOCR
- [ ] Voting hasil OCR dari beberapa frame per `track_id`
- [ ] Export ONNX untuk inference CPU yang lebih cepat
- [ ] Demo web (Streamlit/Gradio)

---

## 🔒 Etika & Privasi

Sistem ini memproses data yang dapat mengidentifikasi orang (plat nomor dan wajah). Gunakan hanya untuk keperluan belajar/penelitian pada data yang boleh digunakan, jangan dipakai untuk menindak atau menuduh seseorang tanpa verifikasi manusia, dan jangan mempublikasikan foto yang memuat plat atau wajah orang tanpa disamarkan.

---

## 📚 Atribusi & Lisensi

**Dataset** (CC BY 4.0, Roboflow Universe):
- Karabuk University, *Motorbike and Helmet Detect* — https://universe.roboflow.com/karabuk-university-hqtax/motorbike-and-helmet-detect
- Habib Robbani, *Indonesian Motorcycle Plate* — https://universe.roboflow.com/habib-robbani/indonesian-motorcycle-plate

**Tools:** [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0), [EasyOCR](https://github.com/JaidedAI/EasyOCR), [OpenCV](https://opencv.org/), [Roboflow](https://roboflow.com/)

> Ultralytics YOLOv8 berlisensi **AGPL-3.0**. Jika kode proyek ini dipublikasikan atau dipakai sebagai layanan, perhatikan ketentuan lisensi tersebut saat memilih lisensi repository.

**Lisensi kode:** `<pilih lisensi, mis. MIT/AGPL-3.0>` — lihat file `LICENSE`.

---

## 👤 Penulis

`Reyven Theo Bastian Pribadi 2702244290` — Mata kuliah Computer Vision, `<Binus/2026>`
`Kenzie Rolland Gracia 2702234232` — Mata kuliah Computer Vision, `<Binus/2026>`
