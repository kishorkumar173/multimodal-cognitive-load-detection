
import os
import json
import time
import threading
from collections import deque

import cv2
import csv
import numpy as np
import pandas as pd
import tensorflow as tf
import mediapipe as mp
from pynput import keyboard, mouse


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/deep_learning/multimodal_cnn_gru.keras"
BASELINE_STATS_PATH = "models/deep_learning/P01_baseline_stats.json"
FACE_MODEL_PATH = "models/mediapipe/face_landmarker.task"

CAMERA_INDEX = 0

WINDOW_SECONDS = 10.0
STEP_SECONDS = 5.0
SEQUENCE_LENGTH = 3

EAR_BLINK_THRESHOLD = 0.21
PAUSE_THRESHOLD = 1.0
Z_SCORE_LIMIT = 5.0

WINDOW_NAME = "Real-Time Cognitive Load Detection"

LIVE_RESULTS_PATH = "results/realtime/live_predictions.csv"
LATEST_FRAME_PATH = "results/realtime/latest_frame.jpg"

LABEL_NAMES = {
    0: "LOW",
    1: "MEDIUM",
    2: "HIGH"
}

VISUAL_KEYWORDS = [
    "left_ear",
    "right_ear",
    "avg_ear",
    "nose_",
    "face_",
    "head_movement",
    "blink_frame_ratio"
]


# ============================================================
# LOAD MODEL + BASELINE STATS
# ============================================================

print("=" * 70)
print("REAL-TIME MULTIMODAL COGNITIVE LOAD DETECTION")
print("=" * 70)

print("\nLoading trained CNN-GRU model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded.")

print("\nLoading baseline statistics...")
with open(BASELINE_STATS_PATH, "r", encoding="utf-8") as f:
    baseline_stats = json.load(f)

FEATURE_COLUMNS = baseline_stats["feature_columns"]
BASELINE_MEAN = pd.Series(baseline_stats["baseline_mean"], dtype=float)
BASELINE_STD = pd.Series(baseline_stats["baseline_std"], dtype=float)

print(f"Total features: {len(FEATURE_COLUMNS)}")


# ============================================================
# FEATURE INDICES
# ============================================================

VISUAL_FEATURES = [
    f for f in FEATURE_COLUMNS
    if any(f.startswith(k) for k in VISUAL_KEYWORDS)
]

BEHAVIOUR_FEATURES = [
    f for f in FEATURE_COLUMNS
    if f not in VISUAL_FEATURES
]

if len(VISUAL_FEATURES) != 46 or len(BEHAVIOUR_FEATURES) != 31:
    raise ValueError(
        f"Unexpected feature split: "
        f"{len(VISUAL_FEATURES)} visual, "
        f"{len(BEHAVIOUR_FEATURES)} behaviour. "
        f"Expected 46 + 31."
    )

VISUAL_INDICES = [FEATURE_COLUMNS.index(f) for f in VISUAL_FEATURES]
BEHAVIOUR_INDICES = [FEATURE_COLUMNS.index(f) for f in BEHAVIOUR_FEATURES]

print(f"Visual features: {len(VISUAL_FEATURES)}")
print(f"Behaviour features: {len(BEHAVIOUR_FEATURES)}")


# ============================================================
# MEDIAPIPE FACE LANDMARKER
# ============================================================

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=FACE_MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

detector = FaceLandmarker.create_from_options(options)


# ============================================================
# LANDMARKS
# ============================================================

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

NOSE_TIP = 1
LEFT_FACE = 234
RIGHT_FACE = 454
FOREHEAD = 10
CHIN = 152


# ============================================================
# SHARED INPUT STATE
# ============================================================

running = True
state_lock = threading.Lock()

behaviour_events = []

last_mouse_x = None
last_mouse_y = None

previous_nose_x = None
previous_nose_y = None


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def distance(p1, p2):
    return float(np.sqrt(
        (p1[0] - p2[0]) ** 2 +
        (p1[1] - p2[1]) ** 2
    ))


def calculate_ear(landmarks, indices):
    points = [(landmarks[i].x, landmarks[i].y) for i in indices]

    vertical_1 = distance(points[1], points[5])
    vertical_2 = distance(points[2], points[4])
    horizontal = distance(points[0], points[3])

    if horizontal <= 1e-9:
        return 0.0

    return (vertical_1 + vertical_2) / (2.0 * horizontal)


# ============================================================
# KEYBOARD / MOUSE CALLBACKS
# ============================================================

def on_key_press(key):
    global running

    if key == keyboard.Key.esc:
        running = False
        return

    timestamp = time.time()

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
    elif key == keyboard.Key.ctrl:
        action = "ctrl"
    elif key == keyboard.Key.alt:
        action = "alt"
    else:
        action = "keypress"

    with state_lock:
        behaviour_events.append({
            "timestamp": timestamp,
            "source": "keyboard",
            "action": action
        })


def on_mouse_move(x, y):
    global last_mouse_x, last_mouse_y

    timestamp = time.time()

    if last_mouse_x is None:
        move_distance = 0.0
    else:
        move_distance = float(np.sqrt(
            (x - last_mouse_x) ** 2 +
            (y - last_mouse_y) ** 2
        ))

    last_mouse_x = x
    last_mouse_y = y

    with state_lock:
        behaviour_events.append({
            "timestamp": timestamp,
            "source": "mouse",
            "action": f"move:{move_distance:.4f}"
        })


def on_mouse_click(x, y, button, pressed):
    if not pressed:
        return

    with state_lock:
        behaviour_events.append({
            "timestamp": time.time(),
            "source": "mouse",
            "action": f"click:{button}"
        })


def on_mouse_scroll(x, y, dx, dy):
    with state_lock:
        behaviour_events.append({
            "timestamp": time.time(),
            "source": "mouse",
            "action": f"scroll:{dx},{dy}"
        })


keyboard_listener = keyboard.Listener(on_press=on_key_press)
mouse_listener = mouse.Listener(
    on_move=on_mouse_move,
    on_click=on_mouse_click,
    on_scroll=on_mouse_scroll
)

keyboard_listener.start()
mouse_listener.start()


# ============================================================
# VISUAL WINDOW FEATURES
# ============================================================

def calculate_visual_features(rows):
    result = {}

    stat_columns = [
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
    ]

    if not rows:
        for column in stat_columns:
            result[f"{column}_mean"] = 0.0
            result[f"{column}_std"] = 0.0
            result[f"{column}_min"] = 0.0
            result[f"{column}_max"] = 0.0

        result["face_detection_ratio"] = 0.0
        result["blink_frame_ratio"] = 0.0
        return result

    df = pd.DataFrame(rows)

    for column in stat_columns:
        values = pd.to_numeric(
            df[column],
            errors="coerce"
        ).fillna(0.0)

        result[f"{column}_mean"] = float(values.mean())
        result[f"{column}_std"] = float(values.std(ddof=0))
        result[f"{column}_min"] = float(values.min())
        result[f"{column}_max"] = float(values.max())

    result["face_detection_ratio"] = float(
        pd.to_numeric(
            df["face_detected"],
            errors="coerce"
        ).fillna(0).mean()
    )

    result["blink_frame_ratio"] = float(
        pd.to_numeric(
            df["blink"],
            errors="coerce"
        ).fillna(0).mean()
    )

    return result


# ============================================================
# BEHAVIOUR WINDOW FEATURES
# ============================================================

def calculate_behaviour_features(events, start_time, end_time):
    duration = max(end_time - start_time, 0.001)

    total_events = len(events)

    keyboard_events = [
        e for e in events if e["source"] == "keyboard"
    ]

    mouse_events = [
        e for e in events if e["source"] == "mouse"
    ]

    def count_action(name):
        return sum(e["action"] == name for e in keyboard_events)

    keypress_count = count_action("keypress")
    ctrl_count = count_action("ctrl")
    alt_count = count_action("alt")
    tab_count = count_action("tab")
    space_count = count_action("space")
    shift_count = count_action("shift")
    enter_count = count_action("enter")
    backspace_count = count_action("backspace")

    key_timestamps = sorted(
        e["timestamp"] for e in keyboard_events
    )

    intervals = np.diff(key_timestamps) if len(key_timestamps) >= 2 else np.array([])

    if len(intervals):
        key_interval_mean = float(np.mean(intervals))
        key_interval_std = float(np.std(intervals))
        key_interval_min = float(np.min(intervals))
        key_interval_max = float(np.max(intervals))
    else:
        key_interval_mean = 0.0
        key_interval_std = 0.0
        key_interval_min = 0.0
        key_interval_max = 0.0

    typing_pause_count = int(
        np.sum(intervals > PAUSE_THRESHOLD)
    ) if len(intervals) else 0

    typing_pause_ratio = (
        typing_pause_count / max(len(intervals), 1)
    )

    mouse_distances = []
    mouse_click_count = 0
    mouse_scroll_count = 0

    for event in mouse_events:
        action = event["action"]

        if action.startswith("move:"):
            try:
                mouse_distances.append(
                    float(action.split(":", 1)[1])
                )
            except ValueError:
                pass

        elif action.startswith("click:"):
            mouse_click_count += 1

        elif action.startswith("scroll:"):
            mouse_scroll_count += 1

    if mouse_distances:
        mouse_distance_mean = float(np.mean(mouse_distances))
        mouse_distance_std = float(np.std(mouse_distances))
        mouse_distance_total = float(np.sum(mouse_distances))
    else:
        mouse_distance_mean = 0.0
        mouse_distance_std = 0.0
        mouse_distance_total = 0.0

    unique_actions = set()
    unique_sources = set()

    for event in events:
        unique_sources.add(event["source"])
        action = event["action"]

        if action.startswith("move:"):
            unique_actions.add("mouse_move")
        elif action.startswith("click:"):
            unique_actions.add("mouse_click")
        elif action.startswith("scroll:"):
            unique_actions.add("mouse_scroll")
        elif event["source"] == "keyboard":
            if action == "keypress":
                unique_actions.add("keypress")
            else:
                unique_actions.add("keyboard_special")
        else:
            unique_actions.add("other")

    return {
        "total_events": total_events,
        "events_per_second": total_events / duration,
        "keyboard_events": len(keyboard_events),
        "mouse_events": len(mouse_events),
        "keyboard_events_per_second": len(keyboard_events) / duration,
        "mouse_events_per_second": len(mouse_events) / duration,
        "keypress_count": keypress_count,
        "ctrl_count": ctrl_count,
        "alt_count": alt_count,
        "tab_count": tab_count,
        "space_count": space_count,
        "shift_count": shift_count,
        "enter_count": enter_count,
        "backspace_count": backspace_count,
        "key_interval_mean": key_interval_mean,
        "key_interval_std": key_interval_std,
        "key_interval_min": key_interval_min,
        "key_interval_max": key_interval_max,
        "typing_pause_count": typing_pause_count,
        "typing_pause_ratio": typing_pause_ratio,
        "mouse_move_count": len(mouse_distances),
        "mouse_move_distance_mean": mouse_distance_mean,
        "mouse_move_distance_std": mouse_distance_std,
        "mouse_move_distance_total": mouse_distance_total,
        "mouse_click_count": mouse_click_count,
        "mouse_scroll_count": mouse_scroll_count,
        "mouse_movement_rate": len(mouse_distances) / duration,
        "mouse_click_rate": mouse_click_count / duration,
        "mouse_scroll_rate": mouse_scroll_count / duration,
        "unique_action_count": len(unique_actions),
        "unique_source_count": len(unique_sources)
    }


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_features(raw_features):
    values = pd.Series(
        [
            raw_features.get(feature, 0.0)
            for feature in FEATURE_COLUMNS
        ],
        index=FEATURE_COLUMNS,
        dtype=float
    )

    normalized = (
        values - BASELINE_MEAN
    ) / BASELINE_STD

    normalized = normalized.replace(
        [np.inf, -np.inf],
        0.0
    ).fillna(0.0)

    normalized = normalized.clip(
        -Z_SCORE_LIMIT,
        Z_SCORE_LIMIT
    )

    return normalized.to_numpy(dtype=np.float32)


# ============================================================
# REAL-TIME STATE
# ============================================================

visual_samples = deque()
sequence_buffer = deque(maxlen=SEQUENCE_LENGTH)
prediction_history = deque(maxlen=3)

window_count = 0
last_window_end = None

last_prediction = None
last_confidence = 0.0
last_probabilities = np.zeros(3, dtype=np.float32)
last_latency_ms = 0.0

previous_nose_x = None
previous_nose_y = None

timestamp_ms = 0


# ============================================================
# PREDICTION
# ============================================================

def predict(normalized_vector):
    global last_latency_ms

    sequence_buffer.append(normalized_vector)

    if len(sequence_buffer) < SEQUENCE_LENGTH:
        return None

    sequence = np.stack(
        list(sequence_buffer),
        axis=0
    ).astype(np.float32)

    sequence = np.expand_dims(
        sequence,
        axis=0
    )

    x_visual = sequence[:, :, VISUAL_INDICES]
    x_behaviour = sequence[:, :, BEHAVIOUR_INDICES]

    start = time.perf_counter()

    probabilities = model.predict(
        [x_visual, x_behaviour],
        verbose=0
    )[0]

    last_latency_ms = (
        time.perf_counter() - start
    ) * 1000.0

    raw_prediction = int(
        np.argmax(probabilities)
    )

    prediction_history.append(raw_prediction)

    counts = np.bincount(
        np.asarray(prediction_history),
        minlength=3
    )

    smoothed_prediction = int(
        np.argmax(counts)
    )

    return (
        smoothed_prediction,
        float(probabilities[smoothed_prediction]),
        probabilities
    )


# ============================================================
# DASHBOARD
# ============================================================

def draw_dashboard(frame, elapsed):
    height, width = frame.shape[:2]

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (0, 0),
        (width, 190),
        (15, 15, 15),
        -1
    )

    frame = cv2.addWeighted(
        overlay,
        0.82,
        frame,
        0.18,
        0
    )

    cv2.putText(
        frame,
        "REAL-TIME COGNITIVE LOAD",
        (20, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2
    )

    if last_prediction is None:
        status = "Collecting 3 temporal windows..."
        color = (255, 255, 255)
        load_text = "Load: --"
    else:
        load_text = (
            f"Load: {LABEL_NAMES[last_prediction]}"
        )

        confidence_text = (
            f"Confidence: {last_confidence * 100:.1f}%"
        )

        if last_prediction == 0:
            color = (0, 220, 0)
        elif last_prediction == 1:
            color = (0, 220, 255)
        else:
            color = (0, 0, 255)

        cv2.putText(
            frame,
            confidence_text,
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2
        )

        status = (
            f"Inference: {last_latency_ms:.1f} ms"
        )

    cv2.putText(
        frame,
        load_text,
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        color,
        3
    )

    cv2.putText(
        frame,
        status,
        (20, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        2
    )

    cv2.putText(
        frame,
        f"Windows: {window_count}",
        (width - 180, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    cv2.putText(
        frame,
        f"Time: {elapsed:.0f}s",
        (width - 180, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    cv2.putText(
        frame,
        "ESC: Stop",
        (width - 180, 84),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (220, 220, 220),
        1
    )

    return frame


# ============================================================
# LIVE RESULT LOG
# ============================================================

os.makedirs(
    os.path.dirname(LIVE_RESULTS_PATH),
    exist_ok=True
)

live_log_file = open(
    LIVE_RESULTS_PATH,
    "w",
    newline="",
    encoding="utf-8"
)

live_log_writer = csv.writer(live_log_file)

live_log_writer.writerow([
    "timestamp",
    "elapsed_seconds",
    "window_number",
    "prediction",
    "confidence",
    "prob_low",
    "prob_medium",
    "prob_high",
    "inference_latency_ms"
])


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError(
        "Could not open webcam. Check CAMERA_INDEX."
    )

print("\nCamera started.")
print("Work normally in front of the camera.")
print("The first prediction appears after 3 windows.")
print("Press ESC to stop.\n")


# ============================================================
# MAIN LOOP
# ============================================================

start_time = time.time()
last_step_time = start_time

try:
    while running:
        ret, frame = cap.read()

        if not ret:
            print("Could not read webcam frame.")
            break

        now = time.time()
        elapsed = now - start_time

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp_ms += 33

        detection = detector.detect_for_video(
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
        blink = 0

        if detection.face_landmarks:
            landmarks = detection.face_landmarks[0]

            face_detected = 1

            left_ear = calculate_ear(
                landmarks,
                LEFT_EYE
            )

            right_ear = calculate_ear(
                landmarks,
                RIGHT_EYE
            )

            avg_ear = (
                left_ear + right_ear
            ) / 2.0

            nose = landmarks[NOSE_TIP]
            nose_x = float(nose.x)
            nose_y = float(nose.y)

            left_face = landmarks[LEFT_FACE]
            right_face = landmarks[RIGHT_FACE]
            forehead = landmarks[FOREHEAD]
            chin = landmarks[CHIN]

            face_width = abs(
                right_face.x - left_face.x
            )

            face_height = abs(
                chin.y - forehead.y
            )

            face_center_x = (
                left_face.x + right_face.x
            ) / 2.0

            face_center_y = (
                forehead.y + chin.y
            ) / 2.0

            if previous_nose_x is not None:
                head_movement_x = abs(
                    nose_x - previous_nose_x
                )

                head_movement_y = abs(
                    nose_y - previous_nose_y
                )

            previous_nose_x = nose_x
            previous_nose_y = nose_y

            blink = int(
                avg_ear < EAR_BLINK_THRESHOLD
            )

        visual_samples.append({
            "timestamp": now,
            "face_detected": face_detected,
            "left_ear": left_ear,
            "right_ear": right_ear,
            "avg_ear": avg_ear,
            "nose_x": nose_x,
            "nose_y": nose_y,
            "face_width": face_width,
            "face_height": face_height,
            "head_movement_x": head_movement_x,
            "head_movement_y": head_movement_y,
            "face_center_x": face_center_x,
            "face_center_y": face_center_y,
            "blink": blink
        })

        # ----------------------------------------------------
        # Every 5 seconds, form a rolling 10-second window
        # ----------------------------------------------------

        if now - last_step_time >= STEP_SECONDS:
            window_end = now
            window_start = now - WINDOW_SECONDS

            # Keep only the exact 10-second visual interval.
            visual_window = [
                row for row in visual_samples
                if window_start <= row["timestamp"] <= window_end
            ]

            visual_features = calculate_visual_features(
                visual_window
            )

            with state_lock:
                events_window = [
                    event for event in behaviour_events
                    if window_start <= event["timestamp"] <= window_end
                ]

            behaviour_features = calculate_behaviour_features(
                events_window,
                window_start,
                window_end
            )

            raw_features = {}
            raw_features.update(visual_features)
            raw_features.update(behaviour_features)

            normalized_vector = normalize_features(
                raw_features
            )

            prediction_result = predict(
                normalized_vector
            )

            window_count += 1
            last_window_end = window_end

            if prediction_result is not None:
                (
                    last_prediction,
                    last_confidence,
                    last_probabilities
                ) = prediction_result

                print(
                    f"Window {window_count:03d} | "
                    f"Load: {LABEL_NAMES[last_prediction]:6s} | "
                    f"Confidence: {last_confidence * 100:6.2f}% | "
                    f"LOW={last_probabilities[0]:.2f} "
                    f"MED={last_probabilities[1]:.2f} "
                    f"HIGH={last_probabilities[2]:.2f} | "
                    f"Inference={last_latency_ms:.1f} ms"
                )

                live_log_writer.writerow([
                    time.strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    round(elapsed, 2),
                    window_count,
                    LABEL_NAMES[last_prediction],
                    round(last_confidence, 4),
                    round(float(last_probabilities[0]), 4),
                    round(float(last_probabilities[1]), 4),
                    round(float(last_probabilities[2]), 4),
                    round(last_latency_ms, 2)
                ])

                live_log_file.flush()
            else:
                print(
                    f"Window {window_count:03d} | "
                    f"Collecting temporal context "
                    f"({len(sequence_buffer)}/{SEQUENCE_LENGTH})"
                )

            # Remove samples older than the next possible 10-sec window.
            cutoff = now - WINDOW_SECONDS
            while visual_samples and visual_samples[0]["timestamp"] < cutoff:
                visual_samples.popleft()

            # Remove behaviour events that can no longer be used.
            with state_lock:
                behaviour_events[:] = [
                    event for event in behaviour_events
                    if event["timestamp"] >= cutoff
                ]

            last_step_time = now

        frame = draw_dashboard(
            frame,
            elapsed
        )

        # Publish the SAME camera frame used by the ML pipeline.
        # The FastAPI server serves this file to the React dashboard.
        try:
            ok, encoded = cv2.imencode(
                ".jpg",
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 82]
            )

            if ok:
                temp_frame_path = LATEST_FRAME_PATH + ".tmp"
                with open(temp_frame_path, "wb") as frame_file:
                    frame_file.write(encoded.tobytes())
                os.replace(
                    temp_frame_path,
                    LATEST_FRAME_PATH
                )
        except Exception as frame_error:
            print(
                f"Frame publishing warning: {frame_error}"
            )

        # The React dashboard displays this same frame through FastAPI.
        # No separate OpenCV window is opened.
        # FastAPI controls the lifetime of this process.

except KeyboardInterrupt:
    print("\nStopped by keyboard interrupt.")

finally:
    running = False

    cap.release()
    cv2.destroyAllWindows()

    keyboard_listener.stop()
    mouse_listener.stop()

    try:
        detector.close()
    except Exception:
        pass

    try:
        live_log_file.close()
    except Exception:
        pass

    print("\n" + "=" * 70)
    print(f"Live predictions saved to: {LIVE_RESULTS_PATH}")
    print("REAL-TIME DETECTOR STOPPED")
    print("=" * 70)
