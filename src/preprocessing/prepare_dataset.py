import pandas as pd
import numpy as np
import os

INPUT_PATH = "data/processed/P01_windows.csv"
OUTPUT_PATH = "data/processed/P01_ml_dataset.csv"

df = pd.read_csv(INPUT_PATH)

print("Original shape:", df.shape)

# --------------------------------------------------
# 1. Separate baseline and workload recordings
# --------------------------------------------------

baseline = df[df["condition"] == "baseline"].copy()

workload = df[
    df["condition"].isin(["low", "medium", "high"])
].copy()

print("Baseline windows:", len(baseline))
print("Workload windows:", len(workload))


# --------------------------------------------------
# 2. Features that should NOT enter the model
# --------------------------------------------------

metadata_columns = [
    "participant_id",
    "session_id",
    "condition",
    "window_start",
    "window_end"
]

# --------------------------------------------------
# 3. Numerical feature columns
# --------------------------------------------------

feature_columns = [
    col for col in workload.columns
    if col not in metadata_columns
]

print("\nNumber of model features:", len(feature_columns))


# --------------------------------------------------
# 4. Personal baseline normalization
# --------------------------------------------------

for col in feature_columns:

    baseline_values = pd.to_numeric(
        baseline[col],
        errors="coerce"
    )

    baseline_mean = baseline_values.mean()
    baseline_std = baseline_values.std()

    # Prevent division by zero
    if pd.isna(baseline_std) or baseline_std < 1e-6:
        baseline_std = 1.0

    workload[col] = (
        pd.to_numeric(
            workload[col],
            errors="coerce"
        )
        - baseline_mean
    ) / baseline_std


# --------------------------------------------------
# 5. Convert workload condition to numeric label
# --------------------------------------------------

label_mapping = {
    "low": 0,
    "medium": 1,
    "high": 2
}

workload["label"] = workload["condition"].map(
    label_mapping
)


# --------------------------------------------------
# 6. Remove unnecessary metadata from ML features
# --------------------------------------------------

output_columns = feature_columns + [
    "participant_id",
    "session_id",
    "condition",
    "window_start",
    "window_end",
    "label"
]

workload = workload[output_columns]


# --------------------------------------------------
# 7. Save
# --------------------------------------------------

os.makedirs(
    os.path.dirname(OUTPUT_PATH),
    exist_ok=True
)

workload.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n==============================")
print("ML DATASET CREATED")
print("==============================")

print("Shape:", workload.shape)

print("\nClass distribution:")
print(workload["condition"].value_counts())

print("\nLabels:")
print(workload["label"].value_counts())

print("\nSaved to:")
print(OUTPUT_PATH)