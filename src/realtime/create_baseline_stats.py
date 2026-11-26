import os
import json
import numpy as np
import pandas as pd


INPUT_FILE = "data/processed/P01_multimodal.csv"

OUTPUT_FILE = "models/deep_learning/P01_baseline_stats.json"

MIN_BASELINE_STD = 0.1
Z_SCORE_LIMIT = 5.0


df = pd.read_csv(INPUT_FILE)

metadata_columns = [
    "participant_id",
    "session_id",
    "condition",
    "window_start",
    "window_end"
]

numeric_columns = df.select_dtypes(
    include=[np.number]
).columns.tolist()

feature_columns = [
    col for col in numeric_columns
    if col not in [
        "window_start",
        "window_end"
    ]
]

baseline = df[
    df["condition"].str.lower() == "baseline"
].copy()


baseline_mean = baseline[
    feature_columns
].mean()

baseline_std = baseline[
    feature_columns
].std(ddof=0)


safe_std = baseline_std.copy()

safe_std[
    safe_std < MIN_BASELINE_STD
] = MIN_BASELINE_STD


stats = {
    "feature_columns": feature_columns,
    "baseline_mean": {
        column: float(baseline_mean[column])
        for column in feature_columns
    },
    "baseline_std": {
        column: float(safe_std[column])
        for column in feature_columns
    },
    "min_baseline_std": MIN_BASELINE_STD,
    "z_score_limit": Z_SCORE_LIMIT
}


os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)

with open(
    OUTPUT_FILE,
    "w"
) as f:

    json.dump(
        stats,
        f,
        indent=2
    )


print("=" * 65)
print("BASELINE STATISTICS CREATED")
print("=" * 65)

print(
    "Baseline windows:",
    len(baseline)
)

print(
    "Features:",
    len(feature_columns)
)

print()
print("Saved:")
print(OUTPUT_FILE)