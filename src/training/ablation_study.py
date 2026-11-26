import os
import random

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from sklearn.utils.class_weight import compute_class_weight

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# CONFIG
# ============================================================

SEQUENCE_PATH = "data/processed/P01_temporal_sequences.npz"
DATASET_PATH = "data/processed/P01_final_dataset.csv"

RESULTS_DIR = "results/ablation"

RANDOM_STATE = 42

EPOCHS = 80
BATCH_SIZE = 8

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("MULTIMODAL ABLATION STUDY")
print("=" * 70)

data = np.load(SEQUENCE_PATH)

X = data["X"].astype(np.float32)
y = data["y"].astype(np.int32)

df = pd.read_csv(DATASET_PATH)

NON_FEATURE_COLUMNS = [
    "participant_id",
    "session_id",
    "condition",
    "window_start",
    "window_end",
    "label"
]

feature_columns = [
    c for c in df.columns
    if c not in NON_FEATURE_COLUMNS
]


# ============================================================
# IDENTIFY MODALITIES
# ============================================================

VISUAL_KEYWORDS = [
    "left_ear",
    "right_ear",
    "avg_ear",
    "nose_",
    "face_",
    "head_movement",
    "blink_frame_ratio"
]

visual_features = []

behaviour_features = []

for feature in feature_columns:

    if any(
        feature.startswith(keyword)
        for keyword in VISUAL_KEYWORDS
    ):
        visual_features.append(feature)

    else:
        behaviour_features.append(feature)


visual_indices = [
    feature_columns.index(f)
    for f in visual_features
]

behaviour_indices = [
    feature_columns.index(f)
    for f in behaviour_features
]


X_visual = X[:, :, visual_indices]
X_behaviour = X[:, :, behaviour_indices]


print("\nData shapes:")
print("All       :", X.shape)
print("Visual    :", X_visual.shape)
print("Behaviour :", X_behaviour.shape)


# ============================================================
# SAME SPLIT AS ORIGINAL CNN-GRU
# ============================================================

train_indices = []
val_indices = []
test_indices = []

for label in [0, 1, 2]:

    indices = np.where(y == label)[0]

    n = len(indices)

    train_end = int(n * 0.65)
    val_end = int(n * 0.80)

    train_indices.extend(
        indices[:train_end]
    )

    val_indices.extend(
        indices[train_end:val_end]
    )

    test_indices.extend(
        indices[val_end:]
    )


train_indices = np.array(train_indices)
val_indices = np.array(val_indices)
test_indices = np.array(test_indices)


print("\nSplit:")
print("Train:", len(train_indices))
print("Validation:", len(val_indices))
print("Test:", len(test_indices))


# ============================================================
# SPLIT DATA
# ============================================================

Xv_train = X_visual[train_indices]
Xv_val = X_visual[val_indices]
Xv_test = X_visual[test_indices]

Xb_train = X_behaviour[train_indices]
Xb_val = X_behaviour[val_indices]
Xb_test = X_behaviour[test_indices]

y_train = y[train_indices]
y_val = y[val_indices]
y_test = y[test_indices]


# ============================================================
# CLASS WEIGHTS
# ============================================================

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(c): float(w)
    for c, w in zip(classes, weights)
}


# ============================================================
# MODEL BUILDERS
# ============================================================

def build_single_branch_model(
    input_shape,
    model_name
):

    inputs = tf.keras.Input(
        shape=input_shape,
        name="input"
    )

    x = tf.keras.layers.Conv1D(
        64,
        kernel_size=2,
        padding="same",
        activation="relu"
    )(inputs)

    x = tf.keras.layers.BatchNormalization()(x)

    x = tf.keras.layers.Dropout(
        0.20
    )(x)

    x = tf.keras.layers.GRU(
        64,
        return_sequences=False
    )(x)

    x = tf.keras.layers.Dense(
        32,
        activation="relu"
    )(x)

    x = tf.keras.layers.Dropout(
        0.30
    )(x)

    outputs = tf.keras.layers.Dense(
        3,
        activation="softmax"
    )(x)

    model = tf.keras.Model(
        inputs,
        outputs,
        name=model_name
    )

    return model


def build_multimodal_model(
    visual_shape,
    behaviour_shape
):

    visual_input = tf.keras.Input(
        shape=visual_shape,
        name="visual_input"
    )

    behaviour_input = tf.keras.Input(
        shape=behaviour_shape,
        name="behaviour_input"
    )

    # -----------------------------
    # Visual branch
    # -----------------------------

    vx = tf.keras.layers.Conv1D(
        64,
        2,
        padding="same",
        activation="relu"
    )(visual_input)

    vx = tf.keras.layers.BatchNormalization()(vx)

    vx = tf.keras.layers.Dropout(
        0.20
    )(vx)

    vx = tf.keras.layers.GRU(
        64,
        return_sequences=False
    )(vx)

    vx = tf.keras.layers.Dense(
        32,
        activation="relu"
    )(vx)

    # -----------------------------
    # Behaviour branch
    # -----------------------------

    bx = tf.keras.layers.Conv1D(
        64,
        2,
        padding="same",
        activation="relu"
    )(behaviour_input)

    bx = tf.keras.layers.BatchNormalization()(bx)

    bx = tf.keras.layers.Dropout(
        0.20
    )(bx)

    bx = tf.keras.layers.GRU(
        64,
        return_sequences=False
    )(bx)

    bx = tf.keras.layers.Dense(
        32,
        activation="relu"
    )(bx)

    # -----------------------------
    # Fusion
    # -----------------------------

    fusion = tf.keras.layers.Concatenate()([
        vx,
        bx
    ])

    fusion = tf.keras.layers.Dense(
        64,
        activation="relu"
    )(fusion)

    fusion = tf.keras.layers.BatchNormalization()(fusion)

    fusion = tf.keras.layers.Dropout(
        0.30
    )(fusion)

    fusion = tf.keras.layers.Dense(
        32,
        activation="relu"
    )(fusion)

    outputs = tf.keras.layers.Dense(
        3,
        activation="softmax"
    )(fusion)

    model = tf.keras.Model(
        inputs=[
            visual_input,
            behaviour_input
        ],
        outputs=outputs,
        name="Multimodal_CNN_GRU"
    )

    return model


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_model(
    name,
    model,
    train_inputs,
    val_inputs,
    test_inputs
):

    print("\n")
    print("=" * 70)
    print(name)
    print("=" * 70)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model_path = os.path.join(
        RESULTS_DIR,
        name.lower().replace(" ", "_") + ".keras"
    )

    callbacks = [

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6
        ),

        tf.keras.callbacks.ModelCheckpoint(
            model_path,
            monitor="val_loss",
            save_best_only=True
        )
    ]

    history = model.fit(
        train_inputs,
        y_train,
        validation_data=(
            val_inputs,
            y_val
        ),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )

    model = tf.keras.models.load_model(
        model_path
    )

    probabilities = model.predict(
        test_inputs,
        verbose=0
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1, 2]
    )

    print("\nResults:")
    print(
        f"Accuracy       : {accuracy:.4f}"
    )
    print(
        f"Macro Precision: {precision:.4f}"
    )
    print(
        f"Macro Recall   : {recall:.4f}"
    )
    print(
        f"Macro F1       : {f1:.4f}"
    )

    print("\nConfusion Matrix:")
    print(cm)

    # Save confusion matrix
    plt.figure(figsize=(6, 5))

    plt.imshow(cm)

    plt.title(
        f"{name} - Confusion Matrix"
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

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

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            name.lower().replace(" ", "_")
            + "_confusion_matrix.png"
        ),
        dpi=200
    )

    plt.close()

    return {
        "model": name,
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1
    }


# ============================================================
# RUN EXPERIMENTS
# ============================================================

results = []


# ------------------------------------------------------------
# 1. VISUAL ONLY
# ------------------------------------------------------------

visual_model = build_single_branch_model(
    Xv_train.shape[1:],
    "Visual_Only_CNN_GRU"
)

visual_result = train_model(
    "Visual Only CNN-GRU",
    visual_model,
    Xv_train,
    Xv_val,
    Xv_test
)

results.append(
    visual_result
)


# ------------------------------------------------------------
# 2. BEHAVIOUR ONLY
# ------------------------------------------------------------

behaviour_model = build_single_branch_model(
    Xb_train.shape[1:],
    "Behaviour_Only_CNN_GRU"
)

behaviour_result = train_model(
    "Behaviour Only CNN-GRU",
    behaviour_model,
    Xb_train,
    Xb_val,
    Xb_test
)

results.append(
    behaviour_result
)


# ------------------------------------------------------------
# 3. MULTIMODAL
# ------------------------------------------------------------

multimodal_model = build_multimodal_model(
    Xv_train.shape[1:],
    Xb_train.shape[1:]
)

multimodal_result = train_model(
    "Multimodal CNN-GRU",
    multimodal_model,
    [
        Xv_train,
        Xb_train
    ],
    [
        Xv_val,
        Xb_val
    ],
    [
        Xv_test,
        Xb_test
    ]
)

results.append(
    multimodal_result
)


# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(
    results
)

results_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "ablation_results.csv"
    ),
    index=False
)


# ============================================================
# COMPARISON GRAPH
# ============================================================

plt.figure(figsize=(9, 5))

x = np.arange(
    len(results_df)
)

width = 0.35

plt.bar(
    x - width / 2,
    results_df["accuracy"],
    width,
    label="Accuracy"
)

plt.bar(
    x + width / 2,
    results_df["f1_macro"],
    width,
    label="Macro F1"
)

plt.xticks(
    x,
    [
        "Visual Only",
        "Behaviour Only",
        "Multimodal"
    ]
)

plt.ylim(
    0,
    1
)

plt.ylabel(
    "Score"
)

plt.title(
    "Ablation Study: Modality Comparison"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "ablation_comparison.png"
    ),
    dpi=200
)

plt.close()


# ============================================================
# FINAL
# ============================================================

print("\n")
print("=" * 70)
print("ABLATION STUDY COMPLETED")
print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)

print("\nResults saved to:")

print(RESULTS_DIR)

print("\nGenerated files:")

for file in sorted(
    os.listdir(RESULTS_DIR)
):
    print(" -", file)