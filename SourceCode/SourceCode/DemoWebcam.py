import time
import threading
import queue
from collections import deque
import cv2
import numpy as np
import tensorflow as tf

# ───────────────────────── CẤU HÌNH ─────────────────────────
MODEL_PATH      = "improved_final_done.keras"
FRAME_SIZE      = (112, 112)
SEQUENCE_LENGTH = 8
FRAME_SKIP      = 8
CLASS_NAMES     = ['Awake', 'Distracted', 'Eyes_Closed', 'Yawning']

CAM_INDEX       = 0
SMOOTH_WINDOW   = 5
ALERT_FRAMES    = 8
USE_CLAHE       = False

# Tham số làm mượt Face Tracking (0.0 đến 1.0)
# Càng nhỏ càng mượt nhưng bám theo mặt chậm hơn.
TRACKING_ALPHA  = 0.15 

COLORS = {
    'Awake':       (0, 200, 0),     # Xanh lá
    'Distracted':  (0, 165, 255),   # Cam
    'Eyes_Closed': (0, 0, 255),     # Đỏ
    'Yawning':     (0, 0, 255),     # Đỏ
}
DROWSY_STATES = {'Eyes_Closed', 'Yawning'}

# ───────────────────────── NẠP MODEL & CASCADE ─────────────────────────
print("Đang nạp model AI…")
try:
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    dummy_input = np.zeros((1, SEQUENCE_LENGTH, FRAME_SIZE[0], FRAME_SIZE[1], 3), dtype=np.float32)
    model(dummy_input, training=False)
except Exception as e:
    raise SystemExit(f"\n[LỖI] Không nạp được model '{MODEL_PATH}'.\nChi tiết: {e}")
print("✅ Model đã sẵn sàng.")

print("Đang nạp Face Tracker…")
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
if face_cascade.empty():
    raise SystemExit("[LỖI] Không tìm thấy file haarcascade_frontalface_default.xml của OpenCV.")
print("✅ Face Tracker đã sẵn sàng.")

# ───────────────── XỬ LÝ ÁNH SÁNG NGƯỢC (CLAHE) ─────────────────
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def apply_clahe(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = _clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

def preprocess(frame_bgr, use_clahe):
    img = apply_clahe(frame_bgr) if use_clahe else frame_bgr
    img = cv2.resize(img, FRAME_SIZE)
    return img.astype(np.float32) / 255.0

# ───────────────────────── LUỒNG AI (WORKER THREAD) ─────────────────────────
inference_queue = queue.Queue(maxsize=1)
prob_hist       = deque(maxlen=SMOOTH_WINDOW)

current_label   = "Dang tim khuon mat..."
current_conf    = 0.0
current_avg     = [0.0] * len(CLASS_NAMES)
drowsy_count    = 0

def inference_worker():
    global current_label, current_conf, current_avg, drowsy_count
    while True:
        seq = inference_queue.get()
        if seq is None:
            break
        
        preds = model(seq, training=False).numpy()[0]
        prob_hist.append(preds)
        
        avg = np.mean(prob_hist, axis=0)
        idx = int(np.argmax(avg))
        
        current_avg = avg
        current_label = CLASS_NAMES[idx]
        current_conf = float(avg[idx])
        
        if current_label in DROWSY_STATES:
            drowsy_count += 1
        else:
            drowsy_count = 0

ai_thread = threading.Thread(target=inference_worker, daemon=True)
ai_thread.start()

# ───────────────────────── VÒNG LẶP WEBCAM (MAIN THREAD) ─────────────────────────
cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    raise SystemExit(f"[LỖI] Không mở được webcam (CAM_INDEX={CAM_INDEX}).")

buffer   = deque(maxlen=SEQUENCE_LENGTH)
frame_id = 0
t_prev   = time.time()
fps      = 0.0

# Biến lưu trữ tọa độ crop mượt (Smoothed Bounding Box)
smooth_x, smooth_y, smooth_size = None, None, None

print("Bấm 'q' để thoát, 'c' để bật/tắt chống ánh sáng ngược.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1
    h_frame, w_frame = frame.shape[:2]

    # === BƯỚC 1: NHẬN DIỆN VÀ THEO DÕI KHUÔN MẶT ===
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(100, 100))

    if len(faces) > 0:
        # Lấy khuôn mặt lớn nhất (gần camera nhất)
        faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
        fx, fy, fw, fh = faces[0]

        # Tính tâm khuôn mặt và mở rộng khung (tạo hình vuông bao quanh đầu)
        center_x = fx + fw // 2
        center_y = fy + fh // 2
        target_size = int(max(fw, fh) * 1.6) # Phóng to 1.6 lần để lấy cả cằm và tóc

        # Làm mượt (Chống rung lắc)
        if smooth_size is None:
            smooth_x, smooth_y, smooth_size = center_x, center_y, target_size
        else:
            smooth_x = int(TRACKING_ALPHA * center_x + (1 - TRACKING_ALPHA) * smooth_x)
            smooth_y = int(TRACKING_ALPHA * center_y + (1 - TRACKING_ALPHA) * smooth_y)
            smooth_size = int(TRACKING_ALPHA * target_size + (1 - TRACKING_ALPHA) * smooth_size)
    else:
        # Nếu mất dấu mặt (do quay đi hoặc che khuất), giữ nguyên tọa độ cũ một lúc
        # Hoặc nếu chưa từng thấy mặt, dùng Center Crop làm mặc định
        if smooth_size is None:
            smooth_size = min(h_frame, w_frame)
            smooth_x = w_frame // 2
            smooth_y = h_frame // 2

    # Tính toán x1, y1 sao cho luôn là hình vuông hoàn hảo
    x1 = smooth_x - smooth_size // 2
    y1 = smooth_y - smooth_size // 2
    crop_size = smooth_size

    # Xử lý va chạm biên (Ép khung hình không vượt quá mép camera nhưng vẫn giữ form vuông)
    if x1 < 0: x1 = 0
    if y1 < 0: y1 = 0
    if x1 + crop_size > w_frame: x1 = w_frame - crop_size
    if y1 + crop_size > h_frame: y1 = h_frame - crop_size

    # Cắt ảnh
    cropped_frame = frame[y1:y1 + crop_size, x1:x1 + crop_size]

    # === BƯỚC 2: GOM KHUNG HÌNH VÀ ĐẨY VÀO HÀNG ĐỢI ===
    # Đảm bảo ảnh đã crop thành công và không bị lỗi size = 0
    if cropped_frame.shape[0] > 0 and cropped_frame.shape[1] > 0:
        if frame_id % FRAME_SKIP == 0:
            buffer.append(preprocess(cropped_frame, USE_CLAHE))

            if len(buffer) == SEQUENCE_LENGTH:
                seq = np.expand_dims(np.asarray(buffer, dtype=np.float32), axis=0)
                if inference_queue.empty():
                    inference_queue.put(seq)

    # Tính FPS
    now = time.time()
    fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
    t_prev = now

    # ================= HIỂN THỊ ĐỒ HỌA =================
    # Vẽ khung vuông bám theo mặt
    cv2.rectangle(frame, (x1, y1), (x1 + crop_size, y1 + crop_size), (0, 255, 255), 2)
    cv2.putText(frame, "Tracking", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

    color = COLORS.get(current_label, (255, 255, 255))
    cv2.putText(frame, f"{current_label}  {current_conf * 100:.0f}%", (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2)
    cv2.putText(frame, f"FPS: {fps:.0f}   CLAHE: {'ON' if USE_CLAHE else 'OFF'}",
                (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    y_offset = 140
    cv2.putText(frame, "Raw Probabilities:", (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    for i, class_name in enumerate(CLASS_NAMES):
        prob = current_avg[i] * 100
        text_color = (0, 255, 0) if prob > 50 else (200, 200, 200)
        cv2.putText(frame, f"{class_name:<15}: {prob:5.1f}%", (20, y_offset + 30 + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)

    if drowsy_count >= ALERT_FRAMES:
        cv2.rectangle(frame, (0, 0), (w_frame, h_frame), (0, 0, 255), 12)
        cv2.putText(frame, "!!! CANH BAO BUON NGU !!!", (20, h_frame - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    cv2.imshow("Driver Drowsiness Monitor", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        USE_CLAHE = not USE_CLAHE
        prob_hist.clear()

inference_queue.put(None)
ai_thread.join()
cap.release()
cv2.destroyAllWindows()
print("Đã thoát.")