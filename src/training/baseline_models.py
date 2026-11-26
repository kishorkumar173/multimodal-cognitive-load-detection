import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/processed/P01_final_dataset.csv"
RESULTS_DIR = "results/baselines"

N_SPLITS = 4
PURGE_GAP = 1
RANDOM_STATE = 42

LABEL_NAMES = {
    0: "LOW",
    1: "MEDIUM",
    2: "HIGH"
}

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("CLASSICAL ML BASELINE EXPERIMENT")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

print(f"\nDataset shape: {df.shape}")

# Make sure rows are ordered correctly
df = df.sort_values(
    by=["session_id", "window_start"]
).reset_index(drop=True)


# ============================================================
# SELECT FEATURES
# ============================================================

NON_FEATURE_COLUMNS = [
    "participant_id",
    "session_id",
    "condition",
    "window_start",
    "window_end",
    "label"
]

feature_columns = [
    col for col in df.columns
    if col not in NON_FEATURE_COLUMNS
]

X = df[feature_columns].copy()
y = df["label"].astype(int).values

print(f"Number of features: {len(feature_columns)}")
print(f"Number of samples: {len(X)}")

print("\nClass distribution:")
print(df["condition"].value_counts())


# ============================================================
# CREATE CONTIGUOUS BLOCK FOLDS
# ============================================================

print("\nCreating block-aware folds...")

df["fold"] = -1

for condition in ["low", "medium", "high"]:

    indices = df.index[
        df["condition"] == condition
    ].tolist()

    blocks = np.array_split(indices, N_SPLITS)

    for fold_id, block in enumerate(blocks):
        df.loc[block, "fold"] = fold_id


print("\nFold distribution:")

print(
    pd.crosstab(
        df["fold"],
        df["condition"]
    )
)


# ============================================================
# MODELS
# ============================================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "SVM RBF": SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1
    )
}


# ============================================================
# STORAGE
# ============================================================

all_results = []
all_predictions = {}

feature_importance_accumulator = np.zeros(len(feature_columns))


# ============================================================
# CROSS-VALIDATION
# ============================================================

for model_name, base_model in models.items():

    print("\n")
    print("=" * 70)
    print(model_name)
    print("=" * 70)

    fold_results = []

    y_true_all = []
    y_pred_all = []

    for fold in range(N_SPLITS):

        test_mask = df["fold"].values == fold

        # ----------------------------------------------------
        # Purged training mask
        # ----------------------------------------------------

        train_mask = ~test_mask

        # Remove neighboring windows around the test block
        if PURGE_GAP > 0:

            test_indices = np.where(test_mask)[0]

            remove_indices = set()

            for idx in test_indices:

                for gap in range(
                    -PURGE_GAP,
                    PURGE_GAP + 1
                ):

                    candidate = idx + gap

                    if 0 <= candidate < len(df):
                        remove_indices.add(candidate)

            for idx in remove_indices:
                train_mask[idx] = False

        # ----------------------------------------------------
        # Data split
        # ----------------------------------------------------

        X_train = X.iloc[train_mask]
        X_test = X.iloc[test_mask]

        y_train = y[train_mask]
        y_test = y[test_mask]

        print(
            f"\nFold {fold + 1}: "
            f"Train={len(X_train)}, "
            f"Test={len(X_test)}"
        )

        # ----------------------------------------------------
        # Standardization
        # ----------------------------------------------------

        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(
            X_train
        )

        X_test_scaled = scaler.transform(
            X_test
        )

        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

        model = base_model

        if model_name == "Random Forest":

            model.fit(
                X_train,
                y_train
            )

            y_pred = model.predict(
                X_test
            )

            # Feature importance
            feature_importance_accumulator += (
                model.feature_importances_
            )

        else:

            model.fit(
                X_train_scaled,
                y_train
            )

            y_pred = model.predict(
                X_test_scaled
            )

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        accuracy = accuracy_score(
            y_test,
            y_pred
        )

        precision = precision_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        )

        print(
            f"Accuracy : {accuracy:.4f}"
        )

        print(
            f"Precision: {precision:.4f}"
        )

        print(
            f"Recall   : {recall:.4f}"
        )

        print(
            f"Macro F1 : {f1:.4f}"
        )

        fold_results.append({
            "model": model_name,
            "fold": fold + 1,
            "accuracy": accuracy,
            "precision_macro": precision,
            "recall_macro": recall,
            "f1_macro": f1,
            "train_samples": len(X_train),
            "test_samples": len(X_test)
        })

        y_true_all.extend(y_test)
        y_pred_all.extend(y_pred)

    # --------------------------------------------------------
    # Store results
    # --------------------------------------------------------

    all_results.extend(
        fold_results
    )

    all_predictions[model_name] = (
        np.array(y_true_all),
        np.array(y_pred_all)
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    fold_df = pd.DataFrame(
        fold_results
    )

    print("\n--- Summary ---")

    print(
        f"Accuracy : "
        f"{fold_df['accuracy'].mean():.4f} "
        f"+/- "
        f"{fold_df['accuracy'].std():.4f}"
    )

    print(
        f"Macro F1 : "
        f"{fold_df['f1_macro'].mean():.4f} "
        f"+/- "
        f"{fold_df['f1_macro'].std():.4f}"
    )

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    print("\nClassification Report:")

    print(
        classification_report(
            y_true_all,
            y_pred_all,
            target_names=[
                "LOW",
                "MEDIUM",
                "HIGH"
            ],
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_true_all,
        y_pred_all,
        labels=[0, 1, 2]
    )

    plt.figure(
        figsize=(6, 5)
    )

    plt.imshow(cm)

    plt.title(
        f"{model_name} - Confusion Matrix"
    )

    plt.xlabel(
        "Predicted Label"
    )

    plt.ylabel(
        "True Label"
    )

    plt.xticks(
        [0, 1, 2],
        ["LOW", "MEDIUM", "HIGH"]
    )

    plt.yticks(
        [0, 1, 2],
        ["LOW", "MEDIUM", "HIGH"]
    )

    for i in range(3):
        for j in range(3):

            plt.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center"
            )

    plt.colorbar()

    plt.tight_layout()

    safe_name = (
        model_name
        .lower()
        .replace(" ", "_")
    )

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            f"{safe_name}_confusion_matrix.png"
        ),
        dpi=200
    )

    plt.close()


# ============================================================
# SAVE ALL RESULTS
# ============================================================

results_df = pd.DataFrame(
    all_results
)

results_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "baseline_fold_results.csv"
    ),
    index=False
)


# ============================================================
# SUMMARY TABLE
# ============================================================

summary_df = (
    results_df
    .groupby("model")
    .agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        precision_mean=("precision_macro", "mean"),
        precision_std=("precision_macro", "std"),
        recall_mean=("recall_macro", "mean"),
        recall_std=("recall_macro", "std"),
        f1_mean=("f1_macro", "mean"),
        f1_std=("f1_macro", "std")
    )
    .reset_index()
)

summary_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "baseline_summary.csv"
    ),
    index=False
)


# ============================================================
# RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

rf_importance = (
    feature_importance_accumulator
    / N_SPLITS
)

importance_df = pd.DataFrame({
    "feature": feature_columns,
    "importance": rf_importance
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

importance_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "random_forest_feature_importance.csv"
    ),
    index=False
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n")
print("=" * 70)
print("FINAL BASELINE RESULTS")
print("=" * 70)

print(
    summary_df.to_string(
        index=False
    )
)

print("\nResults saved to:")

print(
    RESULTS_DIR
)

print("\nGenerated files:")

for file in sorted(
    os.listdir(RESULTS_DIR)
):
    print(
        " -",
        file
    )

print("\nBaseline experiment completed.")