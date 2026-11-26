import os
import glob
import pandas as pd
import numpy as np

# ==============================
# CONFIGURATION
# ==============================

RAW_ROOT = "data/raw"
OUTPUT_DIR = "data/processed"

WINDOW_SIZE = 10       # seconds
STEP_SIZE = 5          # seconds


# ==============================
# LOAD VISUAL DATA
# ==============================

def load_visual(path):
    df = pd.read_csv(path)

    if df.empty:
        return df

    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])

    return df


# ==============================
# LOAD BEHAVIOUR DATA
# ==============================

def load_behaviour(path):
    df = pd.read_csv(path)

    if df.empty:
        return df

    # Display available columns so we can adapt
    # the feature extraction to the recorder.
    return df


# ==============================
# VISUAL WINDOW FEATURES
# ==============================

def extract_visual_features(df):

    if df.empty:
        return {}

    features = {}

    numeric_columns = [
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
        "face_center_y",
    ]

    for col in numeric_columns:

        if col not in df.columns:
            continue

        values = pd.to_numeric(df[col], errors="coerce").dropna()

        if len(values) == 0:
            continue

        features[f"{col}_mean"] = values.mean()
        features[f"{col}_std"] = values.std()
        features[f"{col}_min"] = values.min()
        features[f"{col}_max"] = values.max()

    # Face detection ratio
    if "face_detected" in df.columns:
        features["face_detection_ratio"] = df["face_detected"].mean()

    # Blink-related feature
    if "avg_ear" in df.columns:

        ear = pd.to_numeric(
            df["avg_ear"],
            errors="coerce"
        ).dropna()

        if len(ear) > 0:

            blink_threshold = 0.21

            blink_frames = (ear < blink_threshold).sum()

            features["blink_frame_ratio"] = (
                blink_frames / len(ear)
            )

    return features


# ==============================
# BEHAVIOUR WINDOW FEATURES
# ==============================

def extract_behaviour_features(df):

    features = {}

    if df.empty:
        features["behaviour_event_count"] = 0
        return features

    features["behaviour_event_count"] = len(df)

    # Automatically inspect numerical columns.
    numeric_columns = df.select_dtypes(
        include=[np.number]
    ).columns

    for col in numeric_columns:

        values = pd.to_numeric(
            df[col],
            errors="coerce"
        ).dropna()

        if len(values) == 0:
            continue

        # Avoid blindly treating timestamps as behavioural features.
        if "time" in col.lower() or "timestamp" in col.lower():
            continue

        features[f"{col}_mean"] = values.mean()
        features[f"{col}_std"] = values.std()

    return features


# ==============================
# PROCESS ONE SESSION
# ==============================

def process_session(
    visual_path,
    behaviour_path,
    participant_id,
    session_id,
    condition
):

    visual = load_visual(visual_path)
    behaviour = load_behaviour(behaviour_path)

    if visual.empty:
        print("Skipping empty visual file:", visual_path)
        return []

    start_time = visual["timestamp"].min()
    end_time = visual["timestamp"].max()

    results = []

    current_start = start_time

    while current_start + WINDOW_SIZE <= end_time:

        current_end = current_start + WINDOW_SIZE

        visual_window = visual[
            (visual["timestamp"] >= current_start)
            &
            (visual["timestamp"] < current_end)
        ]

        # Behaviour timestamp detection
        behaviour_window = behaviour

        if not behaviour.empty:

            timestamp_column = None

            for col in behaviour.columns:

                if (
                    "timestamp" in col.lower()
                    or col.lower() == "time"
                ):
                    timestamp_column = col
                    break

            if timestamp_column:

                behaviour_time = pd.to_numeric(
                    behaviour[timestamp_column],
                    errors="coerce"
                )

                behaviour_window = behaviour[
                    (behaviour_time >= current_start)
                    &
                    (behaviour_time < current_end)
                ]

        features = {}

        features.update(
            extract_visual_features(
                visual_window
            )
        )

        features.update(
            extract_behaviour_features(
                behaviour_window
            )
        )

        features["participant_id"] = participant_id
        features["session_id"] = session_id
        features["condition"] = condition
        features["window_start"] = current_start
        features["window_end"] = current_end

        results.append(features)

        current_start += STEP_SIZE

    return results


# ==============================
# MAIN
# ==============================

def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    all_windows = []

    pattern = (
    f"{RAW_ROOT}/*/*/*/"
    "visual_features.csv"
)

    visual_files = glob.glob(pattern)

    print(
        f"Found {len(visual_files)} "
        "visual recordings."
    )

    for visual_path in visual_files:

        session_dir = os.path.dirname(
            visual_path
        )

        condition = os.path.basename(
            session_dir
        )

        session_dir_parent = os.path.dirname(
            session_dir
        )

        session_id = os.path.basename(
            session_dir_parent
        )

        participant_id = os.path.basename(
            os.path.dirname(
                session_dir_parent
            )
        )

        behaviour_path = os.path.join(
            session_dir,
            "behaviour_events.csv"
        )

        if not os.path.exists(
            behaviour_path
        ):
            print(
                "WARNING: behaviour file missing:",
                behaviour_path
            )
            continue

        print(
            f"Processing "
            f"{participant_id}/"
            f"{session_id}/"
            f"{condition}"
        )

        windows = process_session(
            visual_path,
            behaviour_path,
            participant_id,
            session_id,
            condition
        )

        all_windows.extend(windows)

    if not all_windows:

        print(
            "\nERROR: No windows generated."
        )
        return

    output_path = os.path.join(
        OUTPUT_DIR,
        "P01_windows.csv"
    )

    dataset = pd.DataFrame(
        all_windows
    )

    dataset.to_csv(
        output_path,
        index=False
    )

    print("\n==============================")
    print("WINDOW GENERATION COMPLETE")
    print("==============================")
    print(
        "Total windows:",
        len(dataset)
    )
    print(
        "Output:",
        output_path
    )

    print("\nCondition distribution:")
    print(
        dataset["condition"].value_counts()
    )

    print("\nDataset shape:")
    print(dataset.shape)


if __name__ == "__main__":
    main()