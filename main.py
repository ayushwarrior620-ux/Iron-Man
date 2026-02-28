import cv2
import mediapipe as mp
import numpy as np
import math
import time

# -------- MediaPipe Setup --------
mp_tasks = mp.tasks.vision
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

model_path = "hand_landmarker.task"

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)

landmarker = HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

frame_count = 0
blocks = []
current_block = None
pinching = False

def count_fingers(landmarks):
    fingers = 0
    if landmarks[8].y < landmarks[6].y: fingers += 1
    if landmarks[12].y < landmarks[10].y: fingers += 1
    if landmarks[16].y < landmarks[14].y: fingers += 1
    if landmarks[20].y < landmarks[18].y: fingers += 1
    return fingers

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    overlay = frame.copy()

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    result = landmarker.detect_for_video(mp_image, frame_count)
    frame_count += 1

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:

            index_tip = hand_landmarks[8]
            thumb_tip = hand_landmarks[4]
            middle_tip = hand_landmarks[12]

            ix, iy = int(index_tip.x * w), int(index_tip.y * h)
            tx, ty = int(thumb_tip.x * w), int(thumb_tip.y * h)

            distance = math.hypot(ix - tx, iy - ty)

            fingers = count_fingers(hand_landmarks)

            # 🔥 CLEAR ALL (Open Palm)
            if fingers >= 4:
                blocks = []

            # 🔷 PINCH CREATE / MOVE
            if distance < 30:
                if not pinching:
                    current_block = {
                        "x": ix,
                        "y": iy,
                        "size": 40,
                        "color": (255, 150, 0)
                    }
                    blocks.append(current_block)
                    pinching = True
                else:
                    current_block["x"] = ix
                    current_block["y"] = iy

            else:
                pinching = False
                current_block = None

            # 📏 RESIZE using index-middle distance
            spread = math.hypot(ix - int(middle_tip.x * w),
                                iy - int(middle_tip.y * h))

            if current_block:
                current_block["size"] = int(spread)

            cv2.circle(frame, (ix, iy), 8, (0,255,0), -1)

    # 🔷 Draw Blocks (Insane Glow Effect)
    for block in blocks:
        x, y = block["x"], block["y"]
        size = block["size"]

        pulse = int(10 * abs(math.sin(time.time()*3)))

        # Outer Glow
        cv2.rectangle(overlay,
                      (x-size-pulse, y-size-pulse),
                      (x+size+pulse, y+size+pulse),
                      (255, 100, 0), -1)

        # Inner Core
        cv2.rectangle(frame,
                      (x-size, y-size),
                      (x+size, y+size),
                      (255, 200, 0), -1)

    # Blend glow
    frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)

    cv2.imshow("⚡ Stark Hologram Builder", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()