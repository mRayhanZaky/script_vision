import cv2
import math
import json
import socket
import threading
import queue
import time
import numpy as np
import os

# ============================================================
#  KONFIGURASI  —  OpenVINO + Intel Iris Xe
# ============================================================
OPENVINO_MODEL_PATH = "/home/roobics/script_vision/model/best_openvino_model_xe"
PT_MODEL_PATH       = "/home/roobics/script_vision/model/best.pt"

CLASS_NAMES         = ['R2']
CONF_THRESHOLD      = 0.1
CAMERA_INDEX        = 0
UDP_IP              = "127.0.0.1"
UDP_PORT            = 5005

# --- Resolusi inference ---
INFER_WIDTH  = 960
INFER_HEIGHT = 540
YOLO_IMGSZ   = 320

# --- Parameter undistorsi fisheye ---
FISHEYE_FX = 503
FISHEYE_CX = 984
FISHEYE_CY = 613
FISHEYE_K1 = 0.100
FISHEYE_K2 = -0.072

# --- Focus awal (0 = infinity) ---
INIT_FOCUS = 0

# --- Benchmark ---
PRINT_FPS_EVERY = 30
# ============================================================


# ── Convert model khusus Iris Xe (FP16=False) ────────────────
if not os.path.exists(OPENVINO_MODEL_PATH):
    print("[!] Model Iris Xe belum ada, mengonversi sekarang...")
    from ultralytics import YOLO as _YOLO
    _m = _YOLO(PT_MODEL_PATH)
    _m.export(format="openvino", imgsz=YOLO_IMGSZ, half=False, dynamic=False)
    default_folder = PT_MODEL_PATH.replace(".pt", "_openvino_model")
    if os.path.exists(default_folder):
        os.rename(default_folder, OPENVINO_MODEL_PATH)
    print(f"[✓] Model tersimpan di: {OPENVINO_MODEL_PATH}")


# ── Load model ───────────────────────────────────────────────
from ultralytics import YOLO

BACKEND = "openvino-xe"
try:
    model = YOLO(OPENVINO_MODEL_PATH, task="detect")
    print(f"[✓] Model loaded: {OPENVINO_MODEL_PATH}")
except Exception as e:
    print(f"[!] Gagal load OpenVINO model: {e}")
    raise


# ── UDP socket ───────────────────────────────────────────────
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)

# ── Thread-safe queues ───────────────────────────────────────
frame_queue  = queue.Queue(maxsize=1)
result_queue = queue.Queue(maxsize=1)

# ── Buka kamera ──────────────────────────────────────────────
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
cap.set(cv2.CAP_PROP_FPS, 1000)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)   # Matikan autofocus
cap.set(cv2.CAP_PROP_FOCUS, INIT_FOCUS)

if not cap.isOpened():
    raise RuntimeError("Kamera tidak bisa dibuka")

print(f"[✓] Kamera: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}×"
      f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

# ── Undistortion map ─────────────────────────────────────────
_sx = INFER_WIDTH  / 1920.0
_sy = INFER_HEIGHT / 1080.0
_K = np.array([
    [FISHEYE_FX * _sx, 0,                 FISHEYE_CX * _sx],
    [0,                FISHEYE_FX * _sx,  FISHEYE_CY * _sy],
    [0,                0,                 1.0              ]
], dtype=np.float64)
_D = np.array([[FISHEYE_K1], [FISHEYE_K2], [0.0], [0.0]])

_map1, _map2 = cv2.fisheye.initUndistortRectifyMap(
    _K, _D, np.eye(3), _K,
    (INFER_WIDTH, INFER_HEIGHT),
    cv2.CV_16SC2
)
print(f"[✓] Undistortion map: {INFER_WIDTH}×{INFER_HEIGHT} (downscaled)")
print("YOLO + Camera UDP CLIENT running  [Iris Xe]")
print("Slider FOCUS: geser untuk adjust fokus kamera")

NO_DETECTION = {
    "detected": False, "class_id": -1, "class_name": "",
    "confidence": 0.0, "dx": 0, "dy": 0, "distance": 0.0
}


def _put_latest(q: queue.Queue, item):
    try:
        q.get_nowait()
    except queue.Empty:
        pass
    q.put_nowait(item)


# ── YOLO Worker ──────────────────────────────────────────────
def yolo_worker():
    frame_count = 0
    t_total     = 0.0
    cx0 = INFER_WIDTH  // 2
    cy0 = INFER_HEIGHT // 2

    while True:
        frame = frame_queue.get()
        if frame is None:
            break

        t_start = time.perf_counter()

        # 1. Downscale
        small = cv2.resize(frame, (INFER_WIDTH, INFER_HEIGHT),
                           interpolation=cv2.INTER_NEAREST)

        # 2. Fisheye undistort
        undist = cv2.remap(small, _map1, _map2,
                           interpolation=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT)

        # 3. YOLO Inference
        results = model.predict(
            undist,
            conf=CONF_THRESHOLD,
            imgsz=YOLO_IMGSZ,
            verbose=False,
            half=False,
        )

        # 4. Post-process
        closest    = None
        min_dist   = float('inf')
        closest_cx = closest_cy = 0
        annotated  = undist.copy()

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
                        "dx":         int(cx - cx0),
                        "dy":         int(cy0 - cy),
                        "distance":   float(dist),
                    }

                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(annotated, (cx, cy), 4, (0, 0, 255), -1)
                cv2.putText(annotated,
                            f"{CLASS_NAMES[cls_id]} | {conf:.2f}",
                            (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.putText(annotated,
                            f"{CLASS_NAMES[cls_id]} : {conf:.2f}",
                            (10, ui_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                ui_y += 22

        h_frame = annotated.shape[0]

        if closest is None:
            closest = NO_DETECTION
            cv2.putText(annotated, "No Object Detected",
                        (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            cv2.line(annotated, (cx0, cy0),
                     (closest_cx, closest_cy), (255, 255, 0), 2)
            mid_x = (cx0 + closest_cx) // 2
            mid_y = (cy0 + closest_cy) // 2
            cv2.putText(annotated,
                        f"D={closest['distance']:.1f}px",
                        (mid_x + 5, mid_y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(annotated,
                        f"TARGET: {closest['class_name']} | "
                        f"{closest['confidence']:.2f}",
                        (10, h_frame - 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(annotated,
                        f"dx: {closest['dx']}  dy: {closest['dy']}",
                        (10, h_frame - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Benchmark overlay
        elapsed_ms  = (time.perf_counter() - t_start) * 1000
        t_total    += elapsed_ms
        frame_count += 1

        focus_val = cv2.getTrackbarPos("FOCUS", "YOLO Iris Xe")
        cv2.putText(annotated,
                    f"OPENVINO-XE | {elapsed_ms:.0f}ms | focus={focus_val}",
                    (10, h_frame - 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

        if frame_count % PRINT_FPS_EVERY == 0:
            avg = t_total / frame_count
            print(f"[PERF] avg={avg:.1f}ms  last={elapsed_ms:.1f}ms  "
                  f"fps≈{1000/avg:.1f}  focus={focus_val}")

        _put_latest(result_queue, (annotated, closest))


# ── Start worker thread ──────────────────────────────────────
worker = threading.Thread(target=yolo_worker, daemon=True)
worker.start()
print("[✓] Worker thread started  [Intel Iris Xe]")

# ── Window + slider FOCUS ────────────────────────────────────
cv2.namedWindow("YOLO Iris Xe", cv2.WINDOW_NORMAL)
cv2.resizeWindow("YOLO Iris Xe", 960, 580)
cv2.createTrackbar("FOCUS", "YOLO Iris Xe", INIT_FOCUS, 255,
                   lambda val: cap.set(cv2.CAP_PROP_FOCUS, val))

# ── Main loop ────────────────────────────────────────────────
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        _put_latest(frame_queue, frame)

        try:
            annotated, data = result_queue.get_nowait()
            sock.sendto(json.dumps(data).encode(), (UDP_IP, UDP_PORT))
            cv2.imshow("YOLO Iris Xe", annotated)
        except queue.Empty:
            pass

        if cv2.waitKey(1) & 0xFF == 27:
            break
finally:
    _put_latest(frame_queue, None)
    worker.join(timeout=2)
    cap.release()
    sock.close()
    cv2.destroyAllWindows()
    print("[✓] Selesai.")