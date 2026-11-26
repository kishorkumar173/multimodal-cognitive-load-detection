import pandas as pd
import os

VISUAL_PATH = "data/processed/P01_windows.csv"
BEHAVIOUR_PATH = "data/processed/behaviour/P01_behaviour_features.csv"

OUTPUT_PATH = "data/processed/P01_multimodal.csv"


def main():

    visual = pd.read_csv(VISUAL_PATH)
    behaviour = pd.read_csv(BEHAVIOUR_PATH)

    print("Visual shape:", visual.shape)
    print("Behaviour shape:", behaviour.shape)

    # --------------------------------------------------
    # Remove old simple behaviour feature
    # --------------------------------------------------

    if "behaviour_event_count" in visual.columns:
        visual = visual.drop(
            columns=["behaviour_event_count"]
        )

    # --------------------------------------------------
    # Round timestamps to avoid floating-point mismatch
    # --------------------------------------------------

    for df in [visual, behaviour]:

        df["window_start_key"] = (
            df["window_start"].round(3)
        )

        df["window_end_key"] = (
            df["window_end"].round(3)
        )

    # --------------------------------------------------
    # Merge using rounded synchronized windows
    # --------------------------------------------------

    keys = [
        "participant_id",
        "session_id",
        "condition",
        "window_start_key",
        "window_end_key"
    ]

    merged = pd.merge(
        visual,
        behaviour,
        on=keys,
        how="inner",
        suffixes=("_visual", "_behaviour")
    )

    # --------------------------------------------------
    # Restore clean window columns
    # --------------------------------------------------

    if "window_start_visual" in merged.columns:
        merged["window_start"] = (
            merged["window_start_visual"]
        )

    if "window_end_visual" in merged.columns:
        merged["window_end"] = (
            merged["window_end_visual"]
        )

    # --------------------------------------------------
    # Remove synchronization helper columns
    # --------------------------------------------------

    helper_columns = [
        "window_start_key",
        "window_end_key",
        "window_start_visual",
        "window_end_visual",
        "window_start_behaviour",
        "window_end_behaviour"
    ]

    merged = merged.drop(
        columns=[
            col for col in helper_columns
            if col in merged.columns
        ]
    )

    # --------------------------------------------------
    # Remove duplicate columns
    # --------------------------------------------------

    merged = merged.loc[
        :,
        ~merged.columns.duplicated()
    ]

    # --------------------------------------------------
    # Sort
    # --------------------------------------------------

    merged = merged.sort_values(
        [
            "participant_id",
            "session_id",
            "window_start"
        ]
    ).reset_index(drop=True)

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    os.makedirs(
        os.path.dirname(OUTPUT_PATH),
        exist_ok=True
    )

    merged.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n==============================")
    print("MULTIMODAL DATASET CREATED")
    print("==============================")

    print(
        "Shape:",
        merged.shape
    )

    print("\nCondition distribution:")

    print(
        merged["condition"].value_counts()
    )

    print("\nSession distribution:")

    print(
        merged.groupby(
            ["session_id", "condition"]
        ).size()
    )

    print("\nMissing values:")

    missing = merged.isna().sum()

    print(
        missing[missing > 0]
    )

    print("\nSaved to:")

    print(
        OUTPUT_PATH
    )

    print("\nTotal columns:")

    print(
        len(merged.columns)
    )


if __name__ == "__main__":
    main()