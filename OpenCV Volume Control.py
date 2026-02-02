"""OpenCV Volume Control using MediaPipe Tasks API
- Downloads a hand_landmarker.task model if missing
- Uses MediaPipe Tasks `HandLandmarker` (Video mode)
- Detects thumb vs index finger vertical positions and presses volume keys
- Rate-limits actions to avoid spamming
"""

import os
import time
import urllib.request
import cv2
import pyautogui
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Model download URL and local path
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")

# Download model if not present
if not os.path.exists(MODEL_PATH):
    print(f"Downloading model to {MODEL_PATH} ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model downloaded.")

# Aliases for Tasks API
BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode

# Create the hand landmarker in VIDEO mode
base_options = BaseOptions(model_asset_path=MODEL_PATH)
options = HandLandmarkerOptions(base_options=base_options,
                                running_mode=VisionRunningMode.VIDEO,
                                num_hands=1,
                                min_hand_detection_confidence=0.5,
                                min_tracking_confidence=0.5)
landmarker = HandLandmarker.create_from_options(options)

# OpenCV video capture
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError('Could not open camera.')

# Landmark indices (MediaPipe canonical)
THUMB_TIP = 4
INDEX_FINGER_TIP = 8

# Rate limiting: seconds between consecutive volume actions
ACTION_COOLDOWN = 0.35
last_action_time = 0.0

print("Starting video stream. Press 'q' to quit.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert BGR->RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(time.time() * 1000)

        # Run detection on this frame
        detection_result = landmarker.detect_for_video(mp_image, timestamp_ms)

        # Draw landmarks if present
        if detection_result.hand_landmarks:
            # Use first detected hand
            hand_landmarks = detection_result.hand_landmarks[0]

            # Get normalized y coordinates
            index_y = hand_landmarks[INDEX_FINGER_TIP].y
            thumb_y = hand_landmarks[THUMB_TIP].y

            current_time = time.time()
            # Decide gesture
            if index_y < thumb_y - 0.02:  # index above thumb (smaller y)
                if current_time - last_action_time > ACTION_COOLDOWN:
                    pyautogui.press('volumeup')
                    last_action_time = current_time
            elif index_y > thumb_y + 0.02:  # index below thumb
                if current_time - last_action_time > ACTION_COOLDOWN:
                    pyautogui.press('volumedown')
                    last_action_time = current_time

            # Visualization using Tasks drawing utilities
            try:
                mp_drawing = vision.drawing_utils
                mp_draw_styles = vision.drawing_styles
                mp_hands = vision.HandLandmarksConnections

                annotated = frame.copy()
                mp_drawing.draw_landmarks(
                    annotated,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_draw_styles.get_default_hand_landmarks_style(),
                    mp_draw_styles.get_default_hand_connections_style())

                cv2.putText(annotated, f"Index Y: {index_y:.3f} Thumb Y: {thumb_y:.3f}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow('Hand Gesture', annotated)
            except Exception:
                cv2.imshow('Hand Gesture', frame)
        else:
            cv2.imshow('Hand Gesture', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
