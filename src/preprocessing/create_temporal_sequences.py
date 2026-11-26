import os
import numpy as np
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "data/processed/P01_final_dataset.csv"
OUTPUT_FILE = "data/processed/P01_temporal_sequences.npz"

SEQUENCE_LENGTH = 3

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("TEMPORAL SEQUENCE GENERATION")
print("=" * 60)

print(f"Original dataset shape: {df.shape}")

# ------------------------------------------------------------
# Metadata columns
# ------------------------------------------------------------

metadata_columns = [
    "participant_id",
    "session_id",
    "condition",
    "window_start",
    "window_end",
    "label"
]

feature_columns = [
    col for col in df.columns
    if col not in metadata_columns
]

print(f"Number of features: {len(feature_columns)}")

# ============================================================
# CREATE SEQUENCES
# ============================================================

X_sequences = []
y_sequences = []

sequence_conditions = []
sequence_sessions = []

# Process each session separately
# This prevents sequences from crossing
# baseline/workload session boundaries.

for session_id, session_df in df.groupby("session_id"):

    # Sort chronologically
    session_df = session_df.sort_values("window_start")

    X = session_df[feature_columns].values.astype(np.float32)
    y = session_df["label"].values.astype(np.int64)

    # --------------------------------------------------------
    # Sliding temporal sequences
    # --------------------------------------------------------

    for i in range(len(session_df) - SEQUENCE_LENGTH + 1):

        sequence = X[i:i + SEQUENCE_LENGTH]

        # Label = label of the final window
        target = y[i + SEQUENCE_LENGTH - 1]

        X_sequences.append(sequence)
        y_sequences.append(target)

        sequence_conditions.append(
            session_df.iloc[i + SEQUENCE_LENGTH - 1]["condition"]
        )

        sequence_sessions.append(session_id)

# ============================================================
# CONVERT TO NUMPY
# ============================================================

X_sequences = np.array(X_sequences, dtype=np.float32)
y_sequences = np.array(y_sequences, dtype=np.int64)

sequence_conditions = np.array(sequence_conditions)
sequence_sessions = np.array(sequence_sessions)

# ============================================================
# SAVE
# ============================================================

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

np.savez(
    OUTPUT_FILE,
    X=X_sequences,
    y=y_sequences,
    conditions=sequence_conditions,
    sessions=sequence_sessions,
    feature_names=np.array(feature_columns)
)

# ============================================================
# RESULTS
# ============================================================

print()
print("=" * 60)
print("TEMPORAL DATASET CREATED")
print("=" * 60)

print(f"X shape: {X_sequences.shape}")
print(f"y shape: {y_sequences.shape}")

print()
print("Expected format:")
print("(samples, timesteps, features)")

print()
print("Class distribution:")

unique, counts = np.unique(y_sequences, return_counts=True)

for label, count in zip(unique, counts):
    name = {
        0: "LOW",
        1: "MEDIUM",
        2: "HIGH"
    }.get(label, str(label))

    print(f"{label} ({name}): {count}")

print()
print(f"Saved to:")
print(OUTPUT_FILE)

print()
print("Feature count:", len(feature_columns))
print("Sequence length:", SEQUENCE_LENGTH)