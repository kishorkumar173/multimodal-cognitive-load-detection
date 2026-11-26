import cv2
import csv
import os
import time
import threading
from datetime import datetime

import numpy as np
import mediapipe as mp
from pynput import keyboard, mouse

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/mediapipe/face_landmarker.task"

WINDOW_NAME = "Cognitive Load Experiment Recorder"

CAMERA_INDEX = 0

SESSION_DURATION = 180       # seconds for testing
CALIBRATION_DURATION = 30   # seconds


# ============================================================
# PARTICIPANT INFORMATION
# ============================================================

participant_id = input(
    "Enter Participant ID (example P01): "
).strip()

session_id = input(
    "Enter Session ID (example S01): "
).strip()

condition = input(
    "Enter condition (baseline/low/medium/high): "
).strip().lower()

if not participant_id:
    participant_id = "P01"

if not session_id:
    session_id = "S01"

if not condition:
    condition = "baseline"


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

SESSION_DIR = os.path.join(
    "data",
    "raw",
    participant_id,
    session_id,
    condition
)

os.makedirs(
    SESSION_DIR,
    exist_ok=True
)

VISUAL_FILE = os.path.join(
    SESSION_DIR,
    "visual_features.csv"
)

BEHAVIOUR_FILE = os.path.join(
    SESSION_DIR,
    "behaviour_events.csv"
)

METADATA_FILE = os.path.join(
    SESSION_DIR,
    "metadata.txt"
)


# ============================================================
# SHARED STATE
# ============================================================

running = True

start_time = None

lock = threading.Lock()

behaviour_events = []

last_mouse_x = None
last_mouse_y = None


# ============================================================
# TIME FUNCTION
# ============================================================

def elapsed_time():

    if start_time is None:
        return 0.0

    return time.time() - start_time


# ============================================================
# KEYBOARD LISTENER
# ============================================================

def on_key_press(key):

    global running

    timestamp = elapsed_time()

    # --------------------------------------------------------
    # ESC = stop experiment
    # --------------------------------------------------------

    if key == keyboard.Key.esc:

        print("\nESC detected. Stopping experiment...")

        running = False

        return False

    # --------------------------------------------------------
    # Store behaviour without storing typed content
    # --------------------------------------------------------

    if key == keyboard.Key.backspace:

        action = "backspace"

    elif key == keyboard.Key.enter:

        action = "enter"

    elif key == keyboard.Key.space:

        action = "space"

    elif key == keyboard.Key.tab:

        action = "tab"

    elif key == keyboard.Key.shift:

        action = "shift"

    elif key == keyboard.Key.ctrl_l or key == keyboard.Key.ctrl_r:

        action = "ctrl"

    elif key == keyboard.Key.alt_l or key == keyboard.Key.alt_r:

        action = "alt"

    else:

        action = "keypress"

    with lock:

        behaviour_events.append([
            timestamp,
            "keyboard",
            action
        ])


# ============================================================
# MOUSE MOVE
# ============================================================

def on_mouse_move(x, y):

    global last_mouse_x
    global last_mouse_y

    timestamp = elapsed_time()

    if last_mouse_x is not None:

        dx = x - last_mouse_x
        dy = y - last_mouse_y

        distance = float(
            np.sqrt(
                dx * dx +
                dy * dy
            )
        )

    else:

        distance = 0.0

    last_mouse_x = x
    last_mouse_y = y

    # Avoid saving thousands of tiny movements
    if distance > 0:

        with lock:

            behaviour_events.append([
                timestamp,
                "mouse",
                f"move:{distance:.4f}"
            ])


# ============================================================
# MOUSE CLICK
# ============================================================

def on_mouse_click(
    x,
    y,
    button,
    pressed
):

    if not pressed:
        return

    timestamp = elapsed_time()

    with lock:

        behaviour_events.append([
            timestamp,
            "mouse",
            f"click:{button}"
        ])


# ============================================================
# MOUSE SCROLL
# ============================================================

def on_mouse_scroll(
    x,
    y,
    dx,
    dy
):

    timestamp = elapsed_time()

    with lock:

        behaviour_events.append([
            timestamp,
            "mouse",
            f"scroll:{dx},{dy}"
        ])


# ============================================================
# START LISTENERS
# ============================================================

keyboard_listener = keyboard.Listener(
    on_press=on_key_press
)

mouse_listener = mouse.Listener(
    on_move=on_mouse_move,
    on_click=on_mouse_click,
    on_scroll=on_mouse_scroll
)


# ============================================================
# MEDIAPIPE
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

detector = vision.FaceLandmarker.create_from_options(
    options
)


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(
    CAMERA_INDEX
)

if not cap.isOpened():

    print("ERROR: Could not open webcam.")

    detector.close()

    exit()


# ============================================================
# VISUAL CSV
# ============================================================

visual_file = open(
    VISUAL_FILE,
    "w",
    newline=""
)

visual_writer = csv.writer(
    visual_file
)

visual_writer.writerow([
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
# METADATA
# ============================================================

with open(
    METADATA_FILE,
    "w"
) as f:

    f.write(
        f"participant_id={participant_id}\n"
    )

    f.write(
        f"session_id={session_id}\n"
    )

    f.write(
        f"condition={condition}\n"
    )

    f.write(
        f"created_at={datetime.now().isoformat()}\n"
    )

    f.write(
        f"session_duration={SESSION_DURATION}\n"
    )


# ============================================================
# START
# ============================================================

print()
print("=" * 65)
print("MULTIMODAL COGNITIVE LOAD EXPERIMENT")
print("=" * 65)

print(f"Participant : {participant_id}")
print(f"Session     : {session_id}")
print(f"Condition   : {condition}")

print()
print(
    f"Calibration: {CALIBRATION_DURATION} seconds"
)

print(
    f"Recording: {SESSION_DURATION} seconds"
)

print()
print("Press ESC to stop early.")
print("=" * 65)


# ============================================================
# CALIBRATION
# ============================================================

print()
print("CALIBRATION STARTED")

calibration_start = time.time()

while (
    time.time() - calibration_start
    < CALIBRATION_DURATION
):

    remaining = (
        CALIBRATION_DURATION -
        (time.time() - calibration_start)
    )

    print(
        f"\rCalibration remaining: "
        f"{remaining:.1f}s",
        end=""
    )

    time.sleep(0.1)

print("\nCalibration completed.")


# ============================================================
# START RECORDING
# ============================================================

start_time = time.time()

keyboard_listener.start()

mouse_listener.start()

frame_number = 0

previous_nose_x = None
previous_nose_y = None

blink_frames = 0
blink_count = 0

print()
print("RECORDING STARTED")
print("Work normally...")
print()


# ============================================================
# RECORDING LOOP
# ============================================================

try:

    while running:

        elapsed = elapsed_time()

        if elapsed >= SESSION_DURATION:

            print("\nSession duration completed.")

            break

        ret, frame = cap.read()

        if not ret:

            print(
                "\nCould not read webcam frame."
            )

            break

        frame_number += 1

        # ----------------------------------------------------
        # RGB conversion
        # ----------------------------------------------------

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = int(
            elapsed * 1000
        )

        # ----------------------------------------------------
        # Face detection
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # Process face
        # ----------------------------------------------------

        if result.face_landmarks:

            face_detected = 1

            landmarks = result.face_landmarks[0]

            # Eye landmarks
            left_eye = [
                33,
                160,
                158,
                133,
                153,
                144
            ]

            right_eye = [
                362,
                385,
                387,
                263,
                373,
                380
            ]

            def ear(indices):

                p1 = np.array([
                    landmarks[indices[0]].x,
                    landmarks[indices[0]].y
                ])

                p2 = np.array([
                    landmarks[indices[1]].x,
                    landmarks[indices[1]].y
                ])

                p3 = np.array([
                    landmarks[indices[2]].x,
                    landmarks[indices[2]].y
                ])

                p4 = np.array([
                    landmarks[indices[3]].x,
                    landmarks[indices[3]].y
                ])

                p5 = np.array([
                    landmarks[indices[4]].x,
                    landmarks[indices[4]].y
                ])

                p6 = np.array([
                    landmarks[indices[5]].x,
                    landmarks[indices[5]].y
                ])

                horizontal = np.linalg.norm(
                    p1 - p4
                )

                if horizontal == 0:

                    return 0.0

                vertical_1 = np.linalg.norm(
                    p2 - p6
                )

                vertical_2 = np.linalg.norm(
                    p3 - p5
                )

                return (
                    vertical_1 +
                    vertical_2
                ) / (
                    2.0 *
                    horizontal
                )

            left_ear = ear(
                left_eye
            )

            right_ear = ear(
                right_eye
            )

            avg_ear = (
                left_ear +
                right_ear
            ) / 2.0

            # ------------------------------------------------
            # Nose
            # ------------------------------------------------

            nose = landmarks[1]

            nose_x = nose.x
            nose_y = nose.y

            # ------------------------------------------------
            # Face geometry
            # ------------------------------------------------

            left_face = landmarks[234]

            right_face = landmarks[454]

            forehead = landmarks[10]

            chin = landmarks[152]

            face_width = np.sqrt(
                (left_face.x - right_face.x) ** 2 +
                (left_face.y - right_face.y) ** 2
            )

            face_height = np.sqrt(
                (forehead.x - chin.x) ** 2 +
                (forehead.y - chin.y) ** 2
            )

            face_center_x = (
                left_face.x +
                right_face.x
            ) / 2.0

            face_center_y = (
                forehead.y +
                chin.y
            ) / 2.0

            # ------------------------------------------------
            # Head movement
            # ------------------------------------------------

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

            # ------------------------------------------------
            # Blink
            # ------------------------------------------------

            if avg_ear < 0.21:

                blink_frames += 1

            else:

                if blink_frames >= 2:

                    blink_count += 1

                blink_frames = 0

        # ----------------------------------------------------
        # Save visual row
        # ----------------------------------------------------

        visual_writer.writerow([
            elapsed,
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

        # ----------------------------------------------------
        # Display
        # ----------------------------------------------------

        cv2.putText(
            frame,
            f"Participant: {participant_id}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Condition: {condition}",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Time: {elapsed:.1f}/{SESSION_DURATION}s",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"EAR: {avg_ear:.3f}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Blinks: {blink_count}",
            (20, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "ESC = Stop",
            (20, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            WINDOW_NAME,
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == 27:

            running = False

            break


except KeyboardInterrupt:

    print(
        "\nCtrl+C detected."
    )


# ============================================================
# CLEANUP
# ============================================================

running = False

keyboard_listener.stop()

mouse_listener.stop()

cap.release()

cv2.destroyAllWindows()

visual_file.close()

detector.close()


# ============================================================
# SAVE BEHAVIOURAL EVENTS
# ============================================================

with open(
    BEHAVIOUR_FILE,
    "w",
    newline=""
) as behaviour_file:

    writer = csv.writer(
        behaviour_file
    )

    writer.writerow([
        "timestamp",
        "source",
        "action"
    ])

    with lock:

        for event in behaviour_events:

            writer.writerow(event)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 65)
print("EXPERIMENT COMPLETED")
print("=" * 65)

print(
    f"Participant       : {participant_id}"
)

print(
    f"Session           : {session_id}"
)

print(
    f"Condition         : {condition}"
)

print(
    f"Frames collected  : {frame_number}"
)

print(
    f"Behaviour events  : {len(behaviour_events)}"
)

print()
print("Files:")

print(
    f"Visual     : {VISUAL_FILE}"
)

print(
    f"Behaviour  : {BEHAVIOUR_FILE}"
)

print(
    f"Metadata   : {METADATA_FILE}"
)

print("=" * 65)