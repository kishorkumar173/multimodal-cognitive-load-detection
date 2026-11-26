import os
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "data/processed/P01_multimodal.csv"

OUTPUT_FILE = "data/processed/P01_final_dataset.csv"

# Prevent extremely small baseline standard deviations
# from producing unstable normalized values.
MIN_BASELINE_STD = 0.1

# Final robust limit for normalized features.
Z_SCORE_LIMIT = 5.0


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("MULTIMODAL DATASET PREPARATION")
print("=" * 60)

print("Original dataset:", df.shape)


# ============================================================
# METADATA
# ============================================================

metadata_columns = [
    "participant_id",
    "session_id",
    "condition",
    "window_start",
    "window_end"
]


# ============================================================
# NUMERICAL FEATURES
# ============================================================

numeric_columns = df.select_dtypes(
    include=[np.number]
).columns.tolist()

feature_columns = [
    col
    for col in numeric_columns
    if col not in [
        "window_start",
        "window_end"
    ]
]

print()
print(
    "Number of numerical features:",
    len(feature_columns)
)


# ============================================================
# BASELINE / WORKLOAD
# ============================================================

baseline = df[
    df["condition"].str.lower() == "baseline"
].copy()

workload = df[
    df["condition"].str.lower().isin(
        ["low", "medium", "high"]
    )
].copy()

print()
print("Baseline windows:", len(baseline))
print("Workload windows:", len(workload))


# ============================================================
# BASELINE STATISTICS
# ============================================================

baseline_mean = baseline[
    feature_columns
].mean()

baseline_std = baseline[
    feature_columns
].std(ddof=0)


# ============================================================
# PROTECT AGAINST NEAR-ZERO VARIANCE
# ============================================================

safe_std = baseline_std.copy()

safe_std[
    safe_std < MIN_BASELINE_STD
] = MIN_BASELINE_STD


# ============================================================
# BASELINE NORMALIZATION
# ============================================================

normalized_workload = (
    workload[feature_columns]
    - baseline_mean
) / safe_std


# ============================================================
# ROBUST Z-SCORE LIMIT
# ============================================================

normalized_workload = normalized_workload.clip(
    lower=-Z_SCORE_LIMIT,
    upper=Z_SCORE_LIMIT
)


# ============================================================
# BUILD FINAL DATASET
# ============================================================

final_df = workload[
    metadata_columns
].copy()

for column in feature_columns:

    final_df[column] = (
        normalized_workload[column].values
    )


# ============================================================
# LABEL ENCODING
# ============================================================

label_mapping = {
    "low": 0,
    "medium": 1,
    "high": 2
}

final_df["label"] = (
    final_df["condition"]
    .str.lower()
    .map(label_mapping)
)


# ============================================================
# VALIDATION
# ============================================================

print()
print("=" * 60)
print("VALIDATION")
print("=" * 60)


# Missing values
missing_values = final_df.isnull().sum()

if missing_values.sum() == 0:
    print()
    print("Missing values:")
    print("None")
else:
    print()
    print("Missing values:")
    print(
        missing_values[
            missing_values > 0
        ]
    )


# Infinite values
numeric_final = final_df[
    feature_columns
]

infinite_count = np.isinf(
    numeric_final.values
).sum()

print()
print(
    "Infinite values:",
    infinite_count
)


# Maximum normalized values
max_abs = (
    numeric_final
    .abs()
    .max()
    .sort_values(
        ascending=False
    )
)

print()
print("Largest absolute normalized values:")

print(
    max_abs.head(15)
)


# ============================================================
# FINAL DATASET SUMMARY
# ============================================================

print()
print("=" * 60)
print("FINAL ML DATASET CREATED")
print("=" * 60)

print(
    "Shape:",
    final_df.shape
)

print()
print("Class distribution:")

print(
    final_df["condition"].value_counts()
)

print()
print("Label distribution:")

print(
    final_df["label"]
    .value_counts()
    .sort_index()
)


# ============================================================
# SAVE
# ============================================================

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)

final_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print()
print("Saved to:")
print(OUTPUT_FILE)

print()
print("Normalization settings:")
print(
    "Minimum baseline std:",
    MIN_BASELINE_STD
)

print(
    "Z-score limit:",
    Z_SCORE_LIMIT
)