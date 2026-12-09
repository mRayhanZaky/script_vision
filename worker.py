"""
yolo_worker_optimized.py
========================
YOLO detection pipeline yang dioptimasi untuk Intel i5-125H (tanpa dedicated GPU).

Strategi optimasi:
  1. OpenVINO IR inference  → 3–5× lebih cepat vs PyTorch CPU
  2. Intel Iris Xe GPU      → dipakai otomatis jika OpenVINO detect
  3. Downscale sebelum remap → hemat ~75% CPU untuk fisheye correction
  4. imgsz=320              → 30% lebih cepat vs 416, akurasi cukup
  5. Frame drop + latest-only → tidak pernah proses frame basi
  6. Benchmark timer built-in → mudah monitor performa
"""

import cv2
import math
import json
import socket
import threading
import queue
import time
import numpy as np

# ============================================================
#  KONFIGURASI
# ============================================================
# --- Path model ---
# Prioritas: OpenVINO > ONNX > PyTorch
OPENVINO_MODEL_PATH = "/home/roobics/script_vision/model/best_openvino_model"
ONNX_MODEL_PATH     = "/home/roobics/script_vision/model/best.onnx"
PT_MODEL_PATH       = "/home/roobics/script_vision/model/best.pt"

CLASS_NAMES         = ['R2']
CONF_THRESHOLD      = 0.5
CAMERA_INDEX        = 0
UDP_IP              = "127.0.0.1"
UDP_PORT            = 5005

# --- Resolusi inference (lebih kecil = lebih cepat) ---
INFER_WIDTH  = 960    # Downscale dari 1920 sebelum remap & deteksi
INFER_HEIGHT = 540    # Downscale dari 1080

YOLO_IMGSZ   = 320    # Input size ke YOLO

# --- Parameter undistorsi fisheye (sudah di-scale ke INFER_WIDTH/HEIGHT) ---
_SCALE_X = INFER_WIDTH  / 1920.0
_SCALE_Y = INFER_HEIGHT / 1080.0
FISHEYE_FX = 503 * _SCALE_X
FISHEYE_CX = 984 * _SCALE_X
FISHEYE_CY = 613 * _SCALE_Y
FISHEYE_K1 = 0.100
FISHEYE_K2 = -0.072

# --- Benchmark ---
PRINT_FPS_EVERY = 30   # Print FPS setiap N frame
# ============================================================


# ── Deteksi dan load backend inference ──────────────────────
def _load_model():
    """
    Load model dengan prioritas:
      OpenVINO (Intel-optimized) → ONNX → PyTorch CPU fallback
    Return: (model_obj, backend_name)
    """
    import os

    # 1. Coba OpenVINO
    if os.path.exists(OPENVINO_MODEL_PATH):
        try:
            from ultralytics import YOLO
            model = YOLO(OPENVINO_MODEL_PATH, task="detect")
            print(f"[✓] Backend: OpenVINO  →  {OPENVINO_MODEL_PATH}")
            return model, "openvino"
        except Exception as e:
            print(f"[!] OpenVINO gagal: {e}")

    # 2. Coba ONNX
    if os.path.exists(ONNX_MODEL_PATH):
        try:
            from ultralytics import YOLO
            model = YOLO(ONNX_MODEL_PATH, task="detect")
            print(f"[✓] Backend: ONNX  →  {ONNX_MODEL_PATH}")
            return model, "onnx"
        except Exception as e:
            print(f"[!] ONNX gagal: {e}")

    # 3. Fallback PyTorch CPU
    from ultralytics import YOLO
    import torch
    torch.set_num_threads(8)   # Manfaatkan core i5-125H
    model = YOLO(PT_MODEL_PATH)
    model.fuse()
    print(f"[!] Backend: PyTorch CPU (lambat) → {PT_MODEL_PATH}")
    print("    Jalankan convert_model.py untuk performa optimal!")
    return model, "pytorch"


model, BACKEND = _load_model()


# ── Setup kamera ─────────────────────────────────────────────
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
cap.set(cv2.CAP_PROP_FPS, 1000)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)

if not cap.isOpened():
    raise RuntimeError("Kamera tidak bisa dibuka")

print(f"[✓] Kamera: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}×"
      f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")


# ── Buat undistortion map (di resolusi INFER, bukan full 1920×1080) ──
#    Keuntungan: remap jauh lebih cepat karena pixel yang diproses 4× lebih sedikit
_K = np.array([
    [FISHEYE_FX, 0,          FISHEYE_CX],
    [0,          FISHEYE_FX, FISHEYE_CY],
    [0,          0,          1.0        ]
], dtype=np.float64)
_D = np.array([[FISHEYE_K1], [FISHEYE_K2], [0.0], [0.0]])

_map1, _map2 = cv2.fisheye.initUndistortRectifyMap(
    _K, _D, np.eye(3), _K,
    (INFER_WIDTH, INFER_HEIGHT),
    cv2.CV_16SC2
)
print(f"[✓] Undistortion map: {INFER_WIDTH}×{INFER_HEIGHT}  (downscaled)")


# ── UDP socket ───────────────────────────────────────────────
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)


# ── Thread-safe queues (maxsize=1 → always latest frame only) ─
frame_queue  = queue.Queue(maxsize=1)
result_queue = queue.Queue(maxsize=1)

NO_DETECTION = {
    "detected": False, "class_id": -1, "class_name": "",
    "confidence": 0.0, "dx": 0, "dy": 0, "distance": 0.0
}


# ── Helper: drop & put (selalu simpan yang terbaru) ──────────
def _put_latest(q: queue.Queue, item):
    """Buang item lama, masukkan item baru. Non-blocking."""
    try:
        q.get_nowait()
    except queue.Empty:
        pass
    q.put_nowait(item)


# ── YOLO Worker Thread ───────────────────────────────────────
def yolo_worker():
    """
    Pipeline per frame:
      1. Resize 1920×1080 → 960×540   (4× pixel lebih sedikit)
      2. Fisheye remap di resolusi kecil
      3. YOLO predict imgsz=320
      4. Annotate & hitung dx/dy
      5. Push ke result_queue
    """
    frame_count = 0
    t_total     = 0.0
    cx0 = INFER_WIDTH  // 2
    cy0 = INFER_HEIGHT // 2

    while True:
        frame = frame_queue.get()
        if frame is None:
            break

        t_start = time.perf_counter()

        # ── 1. Downscale dulu (INTER_NEAREST = tercepat) ──────
        small = cv2.resize(frame, (INFER_WIDTH, INFER_HEIGHT),
                           interpolation=cv2.INTER_NEAREST)

        # ── 2. Fisheye undistort di resolusi kecil ────────────
        undist = cv2.remap(small, _map1, _map2,
                           interpolation=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT)

        # ── 3. YOLO Inference ─────────────────────────────────
        results = model.predict(
            undist,
            conf=CONF_THRESHOLD,
            imgsz=YOLO_IMGSZ,
            verbose=False,
            half=(BACKEND == "openvino"),  # FP16 hanya di OpenVINO
        )

        # ── 4. Post-process: cari objek terdekat dari center ──
        closest  = None
        min_dist = float('inf')
        closest_cx = closest_cy = 0
        annotated  = undist.copy()

        # Crosshair center
        cv2.drawMarker(annotated, (cx0, cy0), (255, 0, 0),
                       markerType=cv2.MARKER_CROSS,
                       markerSize=20, thickness=2)

        boxes = results[0].boxes
        if boxes is not None and len(boxes):
            xyxys   = boxes.xyxy.cpu().numpy().astype(int)
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            confs   = boxes.conf.cpu().numpy()

            ui_y = 25
            for (x1, y1, x2, y2), cls_id, conf in zip(xyxys, cls_ids, confs):
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                dist = math.hypot(cx - cx0, cy - cy0)

                if dist < min_dist:
                    min_dist   = dist
                    closest_cx = cx
                    closest_cy = cy
                    closest = {
                        "detected":   True,
                        "class_id":   int(cls_id),
                        "class_name": CLASS_NAMES[int(cls_id)],
                        "confidence": float(conf),
                        "dx":         int(cx - cx0),   # + = kanan, - = kiri
                        "dy":         int(cy0 - cy),   # + = atas,  - = bawah
                        "distance":   float(dist),
                    }

                # Gambar bounding box
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(annotated, (cx, cy), 4, (0, 0, 255), -1)
                label = f"{CLASS_NAMES[cls_id]} {conf:.2f}"
                cv2.putText(annotated, label, (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                cv2.putText(annotated, label, (10, ui_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                ui_y += 20

        # ── 5. Annotasi target & no-detection ─────────────────
        h_frame = annotated.shape[0]

        if closest is None:
            closest = NO_DETECTION
            cv2.putText(annotated, "No Object Detected", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            cv2.line(annotated, (cx0, cy0),
                     (closest_cx, closest_cy), (255, 255, 0), 2)
            mid_x = (cx0 + closest_cx) // 2
            mid_y = (cy0 + closest_cy) // 2
            cv2.putText(annotated,
                        f"D={closest['distance']:.1f}px",
                        (mid_x + 5, mid_y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            cv2.putText(annotated,
                        f"TARGET: {closest['class_name']} {closest['confidence']:.2f}",
                        (10, h_frame - 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(annotated,
                        f"dx: {closest['dx']}  dy: {closest['dy']}",
                        (10, h_frame - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # ── 6. Benchmark overlay ──────────────────────────────
        elapsed_ms = (time.perf_counter() - t_start) * 1000
        t_total    += elapsed_ms
        frame_count += 1

        fps_text = f"{BACKEND.upper()} | {elapsed_ms:.0f}ms"
        cv2.putText(annotated, fps_text, (10, h_frame - 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        if frame_count % PRINT_FPS_EVERY == 0:
            avg = t_total / frame_count
            print(f"[PERF] avg={avg:.1f}ms  last={elapsed_ms:.1f}ms  "
                  f"fps≈{1000/avg:.1f}  backend={BACKEND}")

        # ── 7. Push result ────────────────────────────────────
        _put_latest(result_queue, (annotated, closest))


# ── Start worker thread ──────────────────────────────────────
worker = threading.Thread(target=yolo_worker, daemon=True)
worker.start()
print(f"[✓] Worker thread started  |  target: <100ms/frame pada i5-125H")

# ── Main loop: capture → queue → display + UDP ───────────────
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        # Selalu kirim frame terbaru ke worker
        _put_latest(frame_queue, frame)

        # Non-blocking: ambil result kalau sudah ada
        try:
            annotated, data = result_queue.get_nowait()
            sock.sendto(json.dumps(data).encode(), (UDP_IP, UDP_PORT))
            cv2.imshow("YOLO Optimized", annotated)
        except queue.Empty:
            pass

        if cv2.waitKey(1) & 0xFF == 27:   # ESC untuk keluar
            break
finally:
    _put_latest(frame_queue, None)
    worker.join(timeout=2)
    cap.release()
    sock.close()
    cv2.destroyAllWindows()
    print("[✓] Selesai.")