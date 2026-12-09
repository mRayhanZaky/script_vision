"""
convert_model.py
================
Jalankan SEKALI untuk mengonversi best.pt → OpenVINO IR format.
OpenVINO dioptimasi khusus untuk hardware Intel (CPU + Iris Xe GPU).

Cara pakai:
    pip install ultralytics openvino
    python convert_model.py

Output: folder  best_openvino_model/
    ├── best.xml
    └── best.bin
"""

from ultralytics import YOLO

MODEL_PATH  = "/home/roobics/script_vision/model/best.pt"
IMGSZ       = 320          # Lebih kecil = lebih cepat, cukup untuk deteksi R2
EXPORT_FP16 = True         # FP16 lebih cepat di Iris Xe

model = YOLO(MODEL_PATH)

print("=== Mengonversi ke OpenVINO IR format ===")
model.export(
    format="openvino",
    imgsz=IMGSZ,
    half=EXPORT_FP16,       # FP16 untuk Iris Xe
    dynamic=False,
)
print("=== Selesai! Folder: best_openvino_model/ ===")
print("Sekarang jalankan: python yolo_worker_optimized.py")