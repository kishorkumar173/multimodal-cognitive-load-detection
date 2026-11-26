import os
import glob
import numpy as np
import pandas as pd


RAW_ROOT = "data/raw"
VISUAL_WINDOWS = "data/processed/P01_windows.csv"

OUTPUT_ROOT = "data/processed/behaviour"
OUTPUT_PATH = os.path.join(
    OUTPUT_ROOT,
    "P01_behaviour_features.csv"
)


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(df, start_time, end_time):

    window = df[
        (df["timestamp"] >= start_time) &
        (df["timestamp"] < end_time)
    ].copy()

    duration = end_time - start_time

    features = {}

    # ========================================================
    # GENERAL BEHAVIOUR
    # ========================================================

    features["total_events"] = len(window)

    features["events_per_second"] = (
        len(window) / duration
        if duration > 0
        else 0
    )

    # --------------------------------------------------------
    # Separate keyboard and mouse events
    # --------------------------------------------------------

    keyboard = window[
        window["source"] == "keyboard"
    ]

    mouse = window[
        window["source"] == "mouse"
    ]

    features["keyboard_events"] = len(keyboard)
    features["mouse_events"] = len(mouse)

    features["keyboard_events_per_second"] = (
        len(keyboard) / duration
        if duration > 0
        else 0
    )

    features["mouse_events_per_second"] = (
        len(mouse) / duration
        if duration > 0
        else 0
    )

    # ========================================================
    # KEYBOARD FEATURES
    # ========================================================

    actions = (
        keyboard["action"].astype(str)
        if len(keyboard) > 0
        else pd.Series(dtype=str)
    )

    # --------------------------------------------------------
    # Keyboard action counts
    # --------------------------------------------------------

    features["keypress_count"] = (
        (actions == "keypress").sum()
    )

    features["ctrl_count"] = (
        (actions == "ctrl").sum()
    )

    features["alt_count"] = (
        (actions == "alt").sum()
    )

    features["tab_count"] = (
        (actions == "tab").sum()
    )

    features["space_count"] = (
        (actions == "space").sum()
    )

    features["shift_count"] = (
        (actions == "shift").sum()
    )

    features["enter_count"] = (
        (actions == "enter").sum()
    )

    features["backspace_count"] = (
        actions.str.contains(
            "backspace",
            case=False,
            na=False
        ).sum()
    )

    # --------------------------------------------------------
    # Keyboard timing
    # --------------------------------------------------------

    if len(keyboard) > 1:

        key_times = np.sort(
            keyboard["timestamp"].values
        )

        intervals = np.diff(key_times)

        # Remove invalid/negative intervals
        intervals = intervals[
            np.isfinite(intervals) &
            (intervals >= 0)
        ]

        if len(intervals) > 0:

            features["key_interval_mean"] = (
                intervals.mean()
            )

            features["key_interval_std"] = (
                intervals.std()
            )

            features["key_interval_min"] = (
                intervals.min()
            )

            features["key_interval_max"] = (
                intervals.max()
            )

            # A typing pause is defined as
            # more than 2 seconds between keyboard events.
            pause_mask = intervals > 2.0

            features["typing_pause_count"] = (
                pause_mask.sum()
            )

            # This is a true ratio between 0 and 1.
            features["typing_pause_ratio"] = (
                pause_mask.mean()
            )

        else:

            features["key_interval_mean"] = 0
            features["key_interval_std"] = 0
            features["key_interval_min"] = 0
            features["key_interval_max"] = 0
            features["typing_pause_count"] = 0
            features["typing_pause_ratio"] = 0

    else:

        features["key_interval_mean"] = 0
        features["key_interval_std"] = 0
        features["key_interval_min"] = 0
        features["key_interval_max"] = 0
        features["typing_pause_count"] = 0
        features["typing_pause_ratio"] = 0

    # ========================================================
    # MOUSE FEATURES
    # ========================================================

    mouse_actions = (
        mouse["action"].astype(str)
        if len(mouse) > 0
        else pd.Series(dtype=str)
    )

    move_mask = mouse_actions.str.startswith(
        "move:"
    )

    click_mask = mouse_actions.str.startswith(
        "click:"
    )

    scroll_mask = mouse_actions.str.startswith(
        "scroll:"
    )

    # --------------------------------------------------------
    # Mouse movement values
    # --------------------------------------------------------

    move_values = []

    for action in mouse_actions[move_mask]:

        try:

            value = float(
                action.split(":", 1)[1]
            )

            if np.isfinite(value):
                move_values.append(value)

        except (ValueError, IndexError):

            pass

    move_values = np.array(
        move_values,
        dtype=float
    )

    features["mouse_move_count"] = len(
        move_values
    )

    features["mouse_move_distance_mean"] = (
        move_values.mean()
        if len(move_values) > 0
        else 0
    )

    features["mouse_move_distance_std"] = (
        move_values.std()
        if len(move_values) > 1
        else 0
    )

    features["mouse_move_distance_total"] = (
        move_values.sum()
        if len(move_values) > 0
        else 0
    )

    features["mouse_click_count"] = (
        click_mask.sum()
    )

    features["mouse_scroll_count"] = (
        scroll_mask.sum()
    )

    features["mouse_movement_rate"] = (
        move_mask.sum() / duration
        if duration > 0
        else 0
    )

    features["mouse_click_rate"] = (
        click_mask.sum() / duration
        if duration > 0
        else 0
    )

    features["mouse_scroll_rate"] = (
        scroll_mask.sum() / duration
        if duration > 0
        else 0
    )

    # ========================================================
    # BEHAVIOURAL DIVERSITY
    # ========================================================

    # IMPORTANT:
    # Do NOT count unique raw action strings.
    #
    # Example:
    # move:8.54
    # move:21.47
    # move:13.12
    #
    # These are all mouse_move, not three different
    # behavioural categories.

    if len(window) > 0:

        action_categories = set()

        for action in window["action"].astype(str):

            if action.startswith("move:"):

                action_categories.add(
                    "mouse_move"
                )

            elif action.startswith("click:"):

                action_categories.add(
                    "mouse_click"
                )

            elif action.startswith("scroll:"):

                action_categories.add(
                    "mouse_scroll"
                )

            elif action == "keypress":

                action_categories.add(
                    "keypress"
                )

            elif action in [
                "ctrl",
                "alt",
                "shift",
                "tab",
                "space",
                "enter",
                "backspace"
            ]:

                action_categories.add(
                    "keyboard_special"
                )

            else:

                action_categories.add(
                    "other"
                )

        features["unique_action_count"] = (
            len(action_categories)
        )

    else:

        features["unique_action_count"] = 0

    # --------------------------------------------------------
    # Number of input sources used
    # --------------------------------------------------------

    features["unique_source_count"] = (
        window["source"]
        .astype(str)
        .nunique()
        if len(window) > 0
        else 0
    )

    return features


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # Load visual windows
    # --------------------------------------------------------

    visual = pd.read_csv(
        VISUAL_WINDOWS
    )

    print(
        "Visual windows:",
        len(visual)
    )

    results = []

    # --------------------------------------------------------
    # Process each visual window
    # --------------------------------------------------------

    for _, row in visual.iterrows():

        participant = row[
            "participant_id"
        ]

        session = row[
            "session_id"
        ]

        condition = row[
            "condition"
        ]

        start = row[
            "window_start"
        ]

        end = row[
            "window_end"
        ]

        # ----------------------------------------------------
        # Locate behaviour file
        # ----------------------------------------------------

        behaviour_path = os.path.join(
            RAW_ROOT,
            participant,
            session,
            condition,
            "behaviour_events.csv"
        )

        # Handle possible session-name case differences
        if not os.path.exists(
            behaviour_path
        ):

            session_candidates = glob.glob(
                os.path.join(
                    RAW_ROOT,
                    participant,
                    "*",
                    condition,
                    "behaviour_events.csv"
                )
            )

            matching = [
                p
                for p in session_candidates
                if os.path.basename(
                    os.path.dirname(
                        os.path.dirname(p)
                    )
                ).lower()
                == str(session).lower()
            ]

            if matching:

                behaviour_path = matching[0]

        # ----------------------------------------------------
        # Load behaviour data
        # ----------------------------------------------------

        if not os.path.exists(
            behaviour_path
        ):

            print(
                "WARNING: Missing:",
                behaviour_path
            )

            behaviour = pd.DataFrame(
                columns=[
                    "timestamp",
                    "source",
                    "action"
                ]
            )

        else:

            behaviour = pd.read_csv(
                behaviour_path
            )

            behaviour["timestamp"] = (
                pd.to_numeric(
                    behaviour["timestamp"],
                    errors="coerce"
                )
            )

            behaviour = behaviour.dropna(
                subset=["timestamp"]
            )

        # ----------------------------------------------------
        # Extract features inside visual window
        # ----------------------------------------------------

        features = extract_features(
            behaviour,
            start,
            end
        )

        # ----------------------------------------------------
        # Metadata
        # ----------------------------------------------------

        features["participant_id"] = (
            participant
        )

        features["session_id"] = (
            session
        )

        features["condition"] = (
            condition
        )

        features["window_start"] = (
            start
        )

        features["window_end"] = (
            end
        )

        results.append(
            features
        )

    # ========================================================
    # SAVE
    # ========================================================

    final_df = pd.DataFrame(
        results
    )

    os.makedirs(
        OUTPUT_ROOT,
        exist_ok=True
    )

    final_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    # ========================================================
    # REPORT
    # ========================================================

    print()
    print("==============================")
    print("SYNCHRONIZED BEHAVIOUR FEATURES")
    print("==============================")

    print(
        "Shape:",
        final_df.shape
    )

    print()
    print("Condition distribution:")

    print(
        final_df["condition"].value_counts()
    )

    print()
    print("Session distribution:")

    print(
        final_df.groupby(
            ["session_id", "condition"]
        ).size()
    )

    print()
    print("Saved to:")

    print(
        OUTPUT_PATH
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()