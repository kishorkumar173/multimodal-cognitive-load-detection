import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "results/realtime/live_predictions.csv"
OUTPUT_DIR = "results/realtime"

SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "realtime_summary.csv"
)

PREDICTION_PLOT = os.path.join(
    OUTPUT_DIR,
    "prediction_distribution.png"
)

PROBABILITY_PLOT = os.path.join(
    OUTPUT_DIR,
    "probability_trend.png"
)

LATENCY_PLOT = os.path.join(
    OUTPUT_DIR,
    "latency_analysis.png"
)

REPORT_FILE = os.path.join(
    OUTPUT_DIR,
    "realtime_evaluation_report.txt"
)

# First prediction is normally TensorFlow/model warm-up.
WARMUP_PREDICTIONS = 1


# ============================================================
# LOAD DATA
# ============================================================

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"\nCould not find:\n{INPUT_FILE}\n\n"
        "Make sure realtime_cognitive_load_v2.py "
        "has generated live_predictions.csv first."
    )

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

if df.empty:
    raise ValueError(
        "live_predictions.csv is empty."
    )


# ============================================================
# BASIC CLEANING
# ============================================================

df["prediction"] = (
    df["prediction"]
    .astype(str)
    .str.upper()
)

numeric_columns = [
    "confidence",
    "prob_low",
    "prob_medium",
    "prob_high",
    "inference_latency_ms",
    "elapsed_seconds",
    "window_number",
]

for col in numeric_columns:

    if col in df.columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )


required_columns = [
    "prediction",
    "confidence",
    "prob_low",
    "prob_medium",
    "prob_high",
    "inference_latency_ms",
]

df = df.dropna(
    subset=required_columns
).reset_index(drop=True)


# ============================================================
# REMOVE FIRST WARM-UP PREDICTION
# ============================================================

if len(df) > WARMUP_PREDICTIONS:

    analysis_df = (
        df.iloc[WARMUP_PREDICTIONS:]
        .copy()
    )

else:

    analysis_df = df.copy()

analysis_df.reset_index(
    drop=True,
    inplace=True
)


# ============================================================
# PREDICTION DISTRIBUTION
# ============================================================

prediction_counts = (
    analysis_df["prediction"]
    .value_counts()
    .reindex(
        ["LOW", "MEDIUM", "HIGH"],
        fill_value=0
    )
)

prediction_percent = (
    prediction_counts
    / len(analysis_df)
    * 100
)


# ============================================================
# CONFIDENCE STATISTICS
# ============================================================

confidence_mean = (
    analysis_df["confidence"].mean()
)

confidence_median = (
    analysis_df["confidence"].median()
)

confidence_min = (
    analysis_df["confidence"].min()
)

confidence_max = (
    analysis_df["confidence"].max()
)


# ============================================================
# PROBABILITY STATISTICS
# ============================================================

prob_low_mean = (
    analysis_df["prob_low"].mean()
)

prob_medium_mean = (
    analysis_df["prob_medium"].mean()
)

prob_high_mean = (
    analysis_df["prob_high"].mean()
)

prob_high_max = (
    analysis_df["prob_high"].max()
)

high_probability_windows = (
    analysis_df["prob_high"] >= 0.50
).sum()


# ============================================================
# PREDICTION TRANSITIONS
# ============================================================

analysis_df["previous_prediction"] = (
    analysis_df["prediction"].shift(1)
)

transition_count = (
    analysis_df["prediction"]
    != analysis_df["previous_prediction"]
).sum()

# First row has no previous prediction,
# so remove it from the transition count.
if transition_count > 0:
    transition_count -= 1


# ============================================================
# CONTINUOUS STATE PERIODS
# ============================================================

# Create a group ID every time the prediction changes.
state_group = (
    analysis_df["prediction"]
    != analysis_df["prediction"].shift(1)
).cumsum()


# IMPORTANT:
# We group ONLY by the generated group ID.
# This avoids the pandas "prediction already exists" error.
state_periods = (
    analysis_df
    .groupby(state_group)
    .agg(
        state=("prediction", "first"),
        windows=("prediction", "size")
    )
    .reset_index(drop=True)
)


if not state_periods.empty:

    longest_state = (
        state_periods
        .sort_values(
            "windows",
            ascending=False
        )
        .iloc[0]
    )

    longest_state_name = (
        longest_state["state"]
    )

    longest_state_windows = int(
        longest_state["windows"]
    )

else:

    longest_state_name = "N/A"
    longest_state_windows = 0


# ============================================================
# HIGH LOAD PERIODS
# ============================================================

high_df = analysis_df[
    analysis_df["prediction"] == "HIGH"
].copy()

high_prediction_count = len(high_df)


if high_prediction_count > 0:

    high_start_window = int(
        high_df["window_number"].min()
    )

    high_end_window = int(
        high_df["window_number"].max()
    )

    high_start_time = (
        high_df["elapsed_seconds"].min()
    )

    high_end_time = (
        high_df["elapsed_seconds"].max()
    )

else:

    high_start_window = None
    high_end_window = None
    high_start_time = None
    high_end_time = None


# ============================================================
# LATENCY ANALYSIS
# ============================================================

latency = (
    analysis_df["inference_latency_ms"]
)

latency_mean = latency.mean()

latency_median = latency.median()

latency_min = latency.min()

latency_max = latency.max()

latency_p95 = latency.quantile(0.95)


# ============================================================
# SUMMARY DATAFRAME
# ============================================================

summary_rows = [

    [
        "Total raw predictions",
        len(df)
    ],

    [
        "Predictions used for analysis",
        len(analysis_df)
    ],

    [
        "LOW predictions",
        prediction_counts["LOW"]
    ],

    [
        "MEDIUM predictions",
        prediction_counts["MEDIUM"]
    ],

    [
        "HIGH predictions",
        prediction_counts["HIGH"]
    ],

    [
        "LOW percentage",
        prediction_percent["LOW"]
    ],

    [
        "MEDIUM percentage",
        prediction_percent["MEDIUM"]
    ],

    [
        "HIGH percentage",
        prediction_percent["HIGH"]
    ],

    [
        "Mean confidence",
        confidence_mean
    ],

    [
        "Median confidence",
        confidence_median
    ],

    [
        "Minimum confidence",
        confidence_min
    ],

    [
        "Maximum confidence",
        confidence_max
    ],

    [
        "Mean LOW probability",
        prob_low_mean
    ],

    [
        "Mean MEDIUM probability",
        prob_medium_mean
    ],

    [
        "Mean HIGH probability",
        prob_high_mean
    ],

    [
        "Maximum HIGH probability",
        prob_high_max
    ],

    [
        "Windows with HIGH probability >= 0.50",
        high_probability_windows
    ],

    [
        "Prediction transitions",
        transition_count
    ],

    [
        "Longest continuous state",
        longest_state_name
    ],

    [
        "Longest continuous state windows",
        longest_state_windows
    ],

    [
        "HIGH prediction windows",
        high_prediction_count
    ],

    [
        "Mean inference latency (ms)",
        latency_mean
    ],

    [
        "Median inference latency (ms)",
        latency_median
    ],

    [
        "P95 inference latency (ms)",
        latency_p95
    ],

    [
        "Minimum inference latency (ms)",
        latency_min
    ],

    [
        "Maximum inference latency (ms)",
        latency_max
    ],
]


summary_df = pd.DataFrame(
    summary_rows,
    columns=[
        "Metric",
        "Value"
    ]
)


summary_df.to_csv(
    SUMMARY_FILE,
    index=False
)


# ============================================================
# PLOT 1 — PREDICTION DISTRIBUTION
# ============================================================

plt.figure(
    figsize=(8, 5)
)

prediction_counts.plot(
    kind="bar"
)

plt.title(
    "Real-Time Cognitive Load Prediction Distribution"
)

plt.xlabel(
    "Cognitive Load State"
)

plt.ylabel(
    "Number of Windows"
)

plt.xticks(
    rotation=0
)

plt.tight_layout()

plt.savefig(
    PREDICTION_PLOT,
    dpi=200
)

plt.close()


# ============================================================
# PLOT 2 — PROBABILITY TREND
# ============================================================

plt.figure(
    figsize=(12, 6)
)

x = analysis_df["window_number"]


plt.plot(
    x,
    analysis_df["prob_low"],
    label="LOW probability"
)

plt.plot(
    x,
    analysis_df["prob_medium"],
    label="MEDIUM probability"
)

plt.plot(
    x,
    analysis_df["prob_high"],
    label="HIGH probability"
)


plt.xlabel(
    "Window Number"
)

plt.ylabel(
    "Model Probability"
)

plt.title(
    "Real-Time Cognitive Load Probability Trend"
)

plt.ylim(
    0,
    1
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    PROBABILITY_PLOT,
    dpi=200
)

plt.close()


# ============================================================
# PLOT 3 — LATENCY ANALYSIS
# ============================================================

plt.figure(
    figsize=(12, 5)
)

plt.plot(
    analysis_df["window_number"],
    analysis_df["inference_latency_ms"]
)


plt.axhline(
    latency_median,
    linestyle="--",
    label=(
        f"Median = "
        f"{latency_median:.2f} ms"
    )
)


plt.axhline(
    latency_p95,
    linestyle=":",
    label=(
        f"P95 = "
        f"{latency_p95:.2f} ms"
    )
)


plt.xlabel(
    "Window Number"
)

plt.ylabel(
    "Inference Latency (ms)"
)

plt.title(
    "Real-Time Model Inference Latency"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    LATENCY_PLOT,
    dpi=200
)

plt.close()


# ============================================================
# TEXT REPORT
# ============================================================

with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "====================================================\n"
    )

    f.write(
        "REAL-TIME COGNITIVE LOAD EVALUATION REPORT\n"
    )

    f.write(
        "====================================================\n\n"
    )

    f.write(
        "Dataset:\n"
    )

    f.write(
        f"{INPUT_FILE}\n\n"
    )

    f.write(
        "IMPORTANT:\n"
    )

    f.write(
        "This evaluation represents a P01 personalized/pilot "
        "real-time experiment. It should not be interpreted "
        "as evidence of subject-independent generalization.\n\n"
    )


    # --------------------------------------------------------
    # Prediction distribution
    # --------------------------------------------------------

    f.write(
        "----------------------------------------------------\n"
    )

    f.write(
        "1. PREDICTION DISTRIBUTION\n"
    )

    f.write(
        "----------------------------------------------------\n"
    )


    for state in [
        "LOW",
        "MEDIUM",
        "HIGH"
    ]:

        f.write(
            f"{state}: "
            f"{prediction_counts[state]} windows "
            f"({prediction_percent[state]:.2f}%)\n"
        )


    f.write("\n")


    # --------------------------------------------------------
    # Confidence
    # --------------------------------------------------------

    f.write(
        "----------------------------------------------------\n"
    )

    f.write(
        "2. MODEL CONFIDENCE\n"
    )

    f.write(
        "----------------------------------------------------\n"
    )


    f.write(
        f"Mean confidence: "
        f"{confidence_mean:.4f}\n"
    )

    f.write(
        f"Median confidence: "
        f"{confidence_median:.4f}\n"
    )

    f.write(
        f"Minimum confidence: "
        f"{confidence_min:.4f}\n"
    )

    f.write(
        f"Maximum confidence: "
        f"{confidence_max:.4f}\n\n"
    )


    # --------------------------------------------------------
    # Probabilities
    # --------------------------------------------------------

    f.write(
        "----------------------------------------------------\n"
    )

    f.write(
        "3. CLASS PROBABILITY STATISTICS\n"
    )

    f.write(
        "----------------------------------------------------\n"
    )


    f.write(
        f"Mean LOW probability: "
        f"{prob_low_mean:.4f}\n"
    )

    f.write(
        f"Mean MEDIUM probability: "
        f"{prob_medium_mean:.4f}\n"
    )

    f.write(
        f"Mean HIGH probability: "
        f"{prob_high_mean:.4f}\n"
    )

    f.write(
        f"Maximum HIGH probability: "
        f"{prob_high_max:.4f}\n"
    )

    f.write(
        f"HIGH probability >= 0.50: "
        f"{high_probability_windows} windows\n\n"
    )


    # --------------------------------------------------------
    # Transitions
    # --------------------------------------------------------

    f.write(
        "----------------------------------------------------\n"
    )

    f.write(
        "4. STATE TRANSITIONS\n"
    )

    f.write(
        "----------------------------------------------------\n"
    )


    f.write(
        f"Prediction transitions: "
        f"{transition_count}\n"
    )

    f.write(
        f"Longest continuous state: "
        f"{longest_state_name}\n"
    )

    f.write(
        f"Longest continuous state duration: "
        f"{longest_state_windows} windows\n\n"
    )


    # --------------------------------------------------------
    # High-load period
    # --------------------------------------------------------

    f.write(
        "----------------------------------------------------\n"
    )

    f.write(
        "5. HIGH LOAD PERIOD\n"
    )

    f.write(
        "----------------------------------------------------\n"
    )


    if high_prediction_count > 0:

        f.write(
            f"HIGH prediction windows: "
            f"{high_prediction_count}\n"
        )

        f.write(
            f"First HIGH window: "
            f"{high_start_window}\n"
        )

        f.write(
            f"Last HIGH window: "
            f"{high_end_window}\n"
        )

        f.write(
            f"Approximate HIGH period: "
            f"{high_start_time:.2f}s - "
            f"{high_end_time:.2f}s\n"
        )

    else:

        f.write(
            "No HIGH predictions were detected.\n"
        )


    f.write("\n")


    # --------------------------------------------------------
    # Latency
    # --------------------------------------------------------

    f.write(
        "----------------------------------------------------\n"
    )

    f.write(
        "6. REAL-TIME LATENCY\n"
    )

    f.write(
        "----------------------------------------------------\n"
    )


    f.write(
        f"Mean latency: "
        f"{latency_mean:.2f} ms\n"
    )

    f.write(
        f"Median latency: "
        f"{latency_median:.2f} ms\n"
    )

    f.write(
        f"P95 latency: "
        f"{latency_p95:.2f} ms\n"
    )

    f.write(
        f"Minimum latency: "
        f"{latency_min:.2f} ms\n"
    )

    f.write(
        f"Maximum latency: "
        f"{latency_max:.2f} ms\n\n"
    )


    # --------------------------------------------------------
    # Interpretation
    # --------------------------------------------------------

    f.write(
        "----------------------------------------------------\n"
    )

    f.write(
        "7. INTERPRETATION\n"
    )

    f.write(
        "----------------------------------------------------\n"
    )


    f.write(
        "The real-time system generated predictions across "
        "the LOW, MEDIUM and HIGH cognitive-load classes "
        "during the analyzed pilot session.\n\n"
    )


    f.write(
        "The probability trends provide additional information "
        "about model uncertainty beyond the hard class "
        "prediction alone.\n\n"
    )


    f.write(
        "Inference latency is reported using mean, median and "
        "95th-percentile latency. The first prediction was "
        "excluded from this analysis as a model warm-up "
        "prediction.\n\n"
    )


    f.write(
        "The current evaluation should be described as "
        "personalized/pilot real-time validation because the "
        "current dataset contains one participant. Therefore, "
        "it does not establish generalization to unseen "
        "participants.\n"
    )


# ============================================================
# FINAL CONSOLE OUTPUT
# ============================================================

print()
print("=" * 60)
print("REAL-TIME ANALYSIS COMPLETED")
print("=" * 60)

print()

print(
    f"Predictions analyzed : "
    f"{len(analysis_df)}"
)

print()

print(
    "Prediction distribution:"
)

for state in [
    "LOW",
    "MEDIUM",
    "HIGH"
]:

    print(
        f"  {state:<7}: "
        f"{prediction_counts[state]:>3} "
        f"({prediction_percent[state]:6.2f}%)"
    )


print()

print(
    f"Mean confidence      : "
    f"{confidence_mean:.4f}"
)

print(
    f"Median confidence    : "
    f"{confidence_median:.4f}"
)


print()

print(
    f"Mean latency         : "
    f"{latency_mean:.2f} ms"
)

print(
    f"Median latency       : "
    f"{latency_median:.2f} ms"
)

print(
    f"P95 latency          : "
    f"{latency_p95:.2f} ms"
)


print()

print(
    f"Prediction transitions: "
    f"{transition_count}"
)

print(
    f"Longest state        : "
    f"{longest_state_name} "
    f"({longest_state_windows} windows)"
)


print()

print("Generated files:")

print(
    f"  {SUMMARY_FILE}"
)

print(
    f"  {PREDICTION_PLOT}"
)

print(
    f"  {PROBABILITY_PLOT}"
)

print(
    f"  {LATENCY_PLOT}"
)

print(
    f"  {REPORT_FILE}"
)

print()

print("=" * 60)