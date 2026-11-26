import cv2
import csv
import os
import time
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# PATHS
# ============================================================

MODEL_PATH = "models/mediapipe/face_landmarker.task"

OUTPUT_DIR = "data/raw/test_visual"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "visual_features.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# LANDMARK INDICES
# ============================================================

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

NOSE_TIP = 1

LEFT_FACE = 234
RIGHT_FACE = 454

FOREHEAD = 10
CHIN = 152


# ============================================================
# SETTINGS
# ============================================================

EAR_THRESHOLD = 0.21
BLINK_MIN_FRAMES = 2
CAMERA_INDEX = 0


# ============================================================
# EAR CALCULATION
# ============================================================

def calculate_ear(landmarks, eye_indices):

    p1 = np.array([
        landmarks[eye_indices[0]].x,
        landmarks[eye_indices[0]].y
    ])

    p2 = np.array([
        landmarks[eye_indices[1]].x,
        landmarks[eye_indices[1]].y
    ])

    p3 = np.array([
        landmarks[eye_indices[2]].x,
        landmarks[eye_indices[2]].y
    ])

    p4 = np.array([
        landmarks[eye_indices[3]].x,
        landmarks[eye_indices[3]].y
    ])

    p5 = np.array([
        landmarks[eye_indices[4]].x,
        landmarks[eye_indices[4]].y
    ])

    p6 = np.array([
        landmarks[eye_indices[5]].x,
        landmarks[eye_indices[5]].y
    ])

    vertical_1 = np.linalg.norm(p2 - p6)
    vertical_2 = np.linalg.norm(p3 - p5)

    horizontal = np.linalg.norm(p1 - p4)

    if horizontal == 0:
        return 0.0

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)

    return float(ear)


# ============================================================
# DISTANCE
# ============================================================

def distance(p1, p2):

    return float(
        np.sqrt(
            (p1.x - p2.x) ** 2 +
            (p1.y - p2.y) ** 2
        )
    )


# ============================================================
# MEDIAPIPE MODEL
# ============================================================

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

detector = vision.FaceLandmarker.create_from_options(options)


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    detector.close()
    exit()


print("=" * 60)
print("VISUAL FEATURE COLLECTION STARTED")
print("=" * 60)
print("Click the camera window and press Q to stop.")
print("Press ESC also stops the program.")
print("=" * 60)
print()


# ============================================================
# CSV
# ============================================================

csv_file = open(
    OUTPUT_FILE,
    mode="w",
    newline=""
)

writer = csv.writer(csv_file)

writer.writerow([
    "timestamp",
    "frame",
    "face_detected",

    "left_ear",
    "right_ear",
    "avg_ear",

    "nose_x",
    "nose_y",

    "face_width",
    "face_height",

    "head_movement_x",
    "head_movement_y",

    "face_center_x",
    "face_center_y"
])


# ============================================================
# VARIABLES
# ============================================================

frame_number = 0

blink_count = 0
blink_frames = 0

previous_nose_x = None
previous_nose_y = None

start_time = time.time()


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Could not read frame.")
        break

    frame_number += 1

    # --------------------------------------------------------
    # Convert BGR → RGB
    # --------------------------------------------------------

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    timestamp_ms = int(
        (time.time() - start_time) * 1000
    )

    # --------------------------------------------------------
    # Face detection
    # --------------------------------------------------------

    result = detector.detect_for_video(
        mp_image,
        timestamp_ms
    )

    face_detected = 0

    left_ear = 0.0
    right_ear = 0.0
    avg_ear = 0.0

    nose_x = 0.0
    nose_y = 0.0

    face_width = 0.0
    face_height = 0.0

    head_movement_x = 0.0
    head_movement_y = 0.0

    face_center_x = 0.0
    face_center_y = 0.0

    # --------------------------------------------------------
    # Process face
    # --------------------------------------------------------

    if result.face_landmarks:

        face_detected = 1

        landmarks = result.face_landmarks[0]

        # ----------------------------------------------------
        # EAR
        # ----------------------------------------------------

        left_ear = calculate_ear(
            landmarks,
            LEFT_EYE
        )

        right_ear = calculate_ear(
            landmarks,
            RIGHT_EYE
        )

        avg_ear = (
            left_ear +
            right_ear
        ) / 2.0

        # ----------------------------------------------------
        # NOSE
        # ----------------------------------------------------

        nose = landmarks[NOSE_TIP]

        nose_x = nose.x
        nose_y = nose.y

        # ----------------------------------------------------
        # FACE SIZE
        # ----------------------------------------------------

        left_point = landmarks[LEFT_FACE]
        right_point = landmarks[RIGHT_FACE]

        forehead = landmarks[FOREHEAD]
        chin = landmarks[CHIN]

        face_width = distance(
            left_point,
            right_point
        )

        face_height = distance(
            forehead,
            chin
        )

        # ----------------------------------------------------
        # FACE CENTER
        # ----------------------------------------------------

        face_center_x = (
            left_point.x +
            right_point.x
        ) / 2.0

        face_center_y = (
            forehead.y +
            chin.y
        ) / 2.0

        # ----------------------------------------------------
        # HEAD MOVEMENT
        # ----------------------------------------------------

        if previous_nose_x is not None:

            head_movement_x = abs(
                nose_x -
                previous_nose_x
            )

            head_movement_y = abs(
                nose_y -
                previous_nose_y
            )

        previous_nose_x = nose_x
        previous_nose_y = nose_y

        # ----------------------------------------------------
        # BLINK DETECTION
        # ----------------------------------------------------

        if avg_ear < EAR_THRESHOLD:

            blink_frames += 1

        else:

            if blink_frames >= BLINK_MIN_FRAMES:

                blink_count += 1

            blink_frames = 0

        # ----------------------------------------------------
        # DRAW LANDMARKS
        # ----------------------------------------------------

        for index in (
            LEFT_EYE +
            RIGHT_EYE +
            [NOSE_TIP]
        ):

            landmark = landmarks[index]

            x = int(
                landmark.x *
                frame.shape[1]
            )

            y = int(
                landmark.y *
                frame.shape[0]
            )

            cv2.circle(
                frame,
                (x, y),
                2,
                (0, 255, 0),
                -1
            )

    # ========================================================
    # SAVE CSV
    # ========================================================

    writer.writerow([
        timestamp_ms,
        frame_number,
        face_detected,

        left_ear,
        right_ear,
        avg_ear,

        nose_x,
        nose_y,

        face_width,
        face_height,

        head_movement_x,
        head_movement_y,

        face_center_x,
        face_center_y
    ])

    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.putText(
        frame,
        f"EAR: {avg_ear:.3f}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Blinks: {blink_count}",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Head X: {head_movement_x:.4f}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Head Y: {head_movement_y:.4f}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Q = Stop | ESC = Stop",
        (20, 155),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow(
        "Cognitive Load - Visual Features",
        frame
    )

    # ========================================================
    # KEYBOARD CONTROL
    # ========================================================

    key = cv2.waitKeyEx(10)

    if key != -1:

        print(f"Key detected: {key}")

        # Q / q
        if key == ord("q") or key == ord("Q"):

            print("Q pressed - stopping...")
            break

        # ESC
        if key == 27:

            print("ESC pressed - stopping...")
            break


# ============================================================
# CLEANUP
# ============================================================

print()
print("Cleaning up...")

cap.release()

cv2.destroyAllWindows()

csv_file.close()

detector.close()


print()
print("=" * 60)
print("VISUAL FEATURE COLLECTION COMPLETED")
print("=" * 60)
print(f"Frames collected : {frame_number}")
print(f"Blink count      : {blink_count}")
print(f"CSV saved to     : {OUTPUT_FILE}")
print("=" * 60)