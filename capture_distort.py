import cv2
import numpy as np

# ============================================================
#  KONFIGURASI AWAL  (dari object_detection.py)
# ============================================================
CAMERA_INDEX = 0
INFER_WIDTH  = 960
INFER_HEIGHT = 540

# Nilai awal slider (dari hasil tune sebelumnya)
INIT_FX = 503
INIT_CX = 984
INIT_CY = 613
INIT_K1 = 100   # K1 × 1000  →  0.100
INIT_K2 = -72   # K2 × 1000  →  -0.072
# ============================================================

WINDOW = "Fisheye Tuner  |  ESC = keluar  |  S = simpan"

# ── Buka kamera ──────────────────────────────────────────────
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)

if not cap.isOpened():
    raise RuntimeError("Kamera tidak bisa dibuka")

print(f"[✓] Kamera: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}×"
      f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

# ── Setup window + slider ─────────────────────────────────────
cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW, INFER_WIDTH, INFER_HEIGHT + 160)

# Slider ranges:
#   FX  : 100 – 1500   (focal length)
#   CX  : 0   – 1920   (center x, dalam koordinat asli)
#   CY  : 0   – 1080   (center y, dalam koordinat asli)
#   K1  : -500 – 500   (× 0.001)
#   K2  : -500 – 500   (× 0.001)
#
# OpenCV trackbar tidak support nilai negatif → K1/K2 di-offset +500
# Nilai asli = (slider - 500) / 1000.0

OFFSET = 500

cv2.createTrackbar("FX  (focal)",  WINDOW, INIT_FX,          1500, lambda x: None)
cv2.createTrackbar("CX  (center)", WINDOW, INIT_CX,          1920, lambda x: None)
cv2.createTrackbar("CY  (center)", WINDOW, INIT_CY,          1080, lambda x: None)
cv2.createTrackbar("K1 x1000",     WINDOW, INIT_K1 + OFFSET, 1000, lambda x: None)
cv2.createTrackbar("K2 x1000",     WINDOW, INIT_K2 + OFFSET, 1000, lambda x: None)

print("Slider siap. Tekan S untuk simpan nilai, ESC untuk keluar.")
print("─" * 50)


def build_map(fx, cx, cy, k1, k2):
    """Buat undistortion map dari parameter fisheye."""
    sx = INFER_WIDTH  / 1920.0
    sy = INFER_HEIGHT / 1080.0
    K = np.array([
        [fx * sx, 0,       cx * sx],
        [0,       fx * sx, cy * sy],
        [0,       0,       1.0    ]
    ], dtype=np.float64)
    D = np.array([[k1], [k2], [0.0], [0.0]])
    m1, m2 = cv2.fisheye.initUndistortRectifyMap(
        K, D, np.eye(3), K,
        (INFER_WIDTH, INFER_HEIGHT),
        cv2.CV_16SC2
    )
    return m1, m2


def save_params(fx, cx, cy, k1, k2):
    """Cetak parameter siap copy-paste ke object_detection.py."""
    print("\n" + "=" * 50)
    print("  HASIL TUNE — copy ke object_detection.py:")
    print("=" * 50)
    print(f"  FISHEYE_FX = {fx}")
    print(f"  FISHEYE_CX = {cx}")
    print(f"  FISHEYE_CY = {cy}")
    print(f"  FISHEYE_K1 = {k1:.3f}")
    print(f"  FISHEYE_K2 = {k2:.3f}")
    print("=" * 50 + "\n")


# Cache map supaya tidak rebuild setiap frame kalau slider tidak berubah
prev_params = (None, None, None, None, None)
map1, map2  = build_map(INIT_FX, INIT_CX, INIT_CY,
                         INIT_K1 / 1000.0, INIT_K2 / 1000.0)

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        # Baca slider
        fx =  cv2.getTrackbarPos("FX  (focal)",  WINDOW)
        cx =  cv2.getTrackbarPos("CX  (center)", WINDOW)
        cy =  cv2.getTrackbarPos("CY  (center)", WINDOW)
        k1 = (cv2.getTrackbarPos("K1 x1000",     WINDOW) - OFFSET) / 1000.0
        k2 = (cv2.getTrackbarPos("K2 x1000",     WINDOW) - OFFSET) / 1000.0

        # Rebuild map hanya kalau ada perubahan
        cur_params = (fx, cx, cy, k1, k2)
        if cur_params != prev_params:
            try:
                map1, map2 = build_map(fx, cx, cy, k1, k2)
                prev_params = cur_params
            except Exception:
                pass   # Abaikan kombinasi parameter yang invalid

        # Downscale → remap
        small  = cv2.resize(frame, (INFER_WIDTH, INFER_HEIGHT),
                             interpolation=cv2.INTER_NEAREST)
        undist = cv2.remap(small, map1, map2,
                           interpolation=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT)

        # Overlay nilai parameter di frame
        info = (f"FX={fx}  CX={cx}  CY={cy}  "
                f"K1={k1:.3f}  K2={k2:.3f}")
        cv2.putText(undist, info, (10, INFER_HEIGHT - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(undist, "S = simpan  |  ESC = keluar",
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Crosshair center sebagai referensi
        cv2.drawMarker(undist,
                       (INFER_WIDTH // 2, INFER_HEIGHT // 2),
                       (255, 0, 0),
                       markerType=cv2.MARKER_CROSS,
                       markerSize=30, thickness=2)

        cv2.imshow(WINDOW, undist)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:        # ESC
            break
        elif key == ord('s') or key == ord('S'):
            save_params(fx, cx, cy, k1, k2)

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("[✓] Fisheye Tuner selesai.")