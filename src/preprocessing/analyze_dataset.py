import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "data/processed/P01_final_dataset.csv"
OUTPUT_DIR = "results/dataset_analysis"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("DATASET QUALITY ANALYSIS")
print("=" * 60)

print("Dataset shape:", df.shape)

# ============================================================
# BASIC INFORMATION
# ============================================================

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

X = df[feature_columns]
y = df["label"]

print()
print("Number of features:", len(feature_columns))
print("Number of samples:", len(df))

# ============================================================
# MISSING VALUES
# ============================================================

print()
print("=" * 60)
print("MISSING VALUE CHECK")
print("=" * 60)

missing = X.isnull().sum()

if missing.sum() == 0:
    print("No missing values found.")
else:
    print(missing[missing > 0])

# ============================================================
# DUPLICATES
# ============================================================

print()
print("=" * 60)
print("DUPLICATE CHECK")
print("=" * 60)

print("Duplicate rows:", df.duplicated().sum())

# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print()
print("=" * 60)
print("CLASS DISTRIBUTION")
print("=" * 60)

class_counts = df["condition"].value_counts()

print(class_counts)

plt.figure(figsize=(7, 5))

class_counts.reindex(["low", "medium", "high"]).plot(
    kind="bar"
)

plt.title("Cognitive Load Class Distribution")
plt.xlabel("Cognitive Load")
plt.ylabel("Number of Windows")
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "class_distribution.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# FEATURE STATISTICS
# ============================================================

print()
print("=" * 60)
print("FEATURE STATISTICS")
print("=" * 60)

statistics = X.describe().T

statistics.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "feature_statistics.csv"
    )
)

print(statistics.head(10))

# ============================================================
# FEATURE VARIANCE
# ============================================================

variance = X.var().sort_values()

print()
print("=" * 60)
print("LOW-VARIANCE FEATURES")
print("=" * 60)

print(variance.head(10))

# ============================================================
# CORRELATION
# ============================================================

correlation = X.corr()

correlation.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "feature_correlation.csv"
    )
)

# Plot correlation matrix
plt.figure(figsize=(14, 12))

plt.imshow(
    correlation,
    aspect="auto"
)

plt.colorbar()

plt.title("Feature Correlation Matrix")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "correlation_matrix.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# PCA
# ============================================================

print()
print("=" * 60)
print("PCA ANALYSIS")
print("=" * 60)

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

print(
    "Explained variance ratio:",
    pca.explained_variance_ratio_
)

print(
    "Total explained variance:",
    pca.explained_variance_ratio_.sum()
)

# ============================================================
# PCA PLOT
# ============================================================

plt.figure(figsize=(8, 6))

labels = {
    0: "Low",
    1: "Medium",
    2: "High"
}

for label in sorted(y.unique()):

    mask = y == label

    plt.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        label=labels[label],
        alpha=0.7
    )

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.title(
    "PCA Projection of Multimodal Cognitive Load Features"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "pca_visualization.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# SAVE PCA DATA
# ============================================================

pca_df = pd.DataFrame(
    {
        "PC1": X_pca[:, 0],
        "PC2": X_pca[:, 1],
        "condition": df["condition"],
        "label": df["label"]
    }
)

pca_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "pca_results.csv"
    ),
    index=False
)

# ============================================================
# FINAL REPORT
# ============================================================

print()
print("=" * 60)
print("ANALYSIS COMPLETE")
print("=" * 60)

print()
print("Results saved to:")

print(OUTPUT_DIR)

print()
print("Generated files:")

print("1. class_distribution.png")
print("2. feature_statistics.csv")
print("3. feature_correlation.csv")
print("4. correlation_matrix.png")
print("5. pca_visualization.png")
print("6. pca_results.csv")