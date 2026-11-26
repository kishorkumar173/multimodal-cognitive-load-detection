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
    confusion_matrix,
    classification_report
)

from sklearn.utils.class_weight import compute_class_weight

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

SEQUENCE_PATH = "data/processed/P01_temporal_sequences.npz"
DATASET_PATH = "data/processed/P01_final_dataset.csv"

MODEL_DIR = "models/deep_learning"
RESULTS_DIR = "results/attention_fusion"

RANDOM_STATE = 42

EPOCHS = 80
BATCH_SIZE = 8
LEARNING_RATE = 0.001

os.makedirs(MODEL_DIR, exist_ok=True)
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
print("ATTENTION-BASED MULTIMODAL CNN-GRU")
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

print("\nDataset:")
print("Total features :", len(feature_columns))
print("Visual features:", len(visual_features))
print("Behaviour      :", len(behaviour_features))

print("\nShapes:")
print("Visual    :", X_visual.shape)
print("Behaviour :", X_behaviour.shape)


# ============================================================
# SAME SPLIT USED IN ABLATION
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


Xv_train = X_visual[train_indices]
Xv_val = X_visual[val_indices]
Xv_test = X_visual[test_indices]

Xb_train = X_behaviour[train_indices]
Xb_val = X_behaviour[val_indices]
Xb_test = X_behaviour[test_indices]

y_train = y[train_indices]
y_val = y[val_indices]
y_test = y[test_indices]


print("\nSplit:")
print("Train:", len(train_indices))
print("Validation:", len(val_indices))
print("Test:", len(test_indices))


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
# ATTENTION FUSION LAYER
# ============================================================

class ModalityAttention(tf.keras.layers.Layer):

    def __init__(
        self,
        units=32,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.score_layer = tf.keras.layers.Dense(
            units,
            activation="tanh"
        )

        self.attention_layer = tf.keras.layers.Dense(
            1,
            activation=None
        )

    def call(self, inputs):

        # inputs:
        # [visual_embedding, behaviour_embedding]

        stacked = tf.stack(
            inputs,
            axis=1
        )

        # Shape:
        # batch × 2 modalities × embedding_dim

        scores = self.score_layer(
            stacked
        )

        scores = self.attention_layer(
            scores
        )

        scores = tf.squeeze(
            scores,
            axis=-1
        )

        attention_weights = tf.nn.softmax(
            scores,
            axis=1
        )

        weighted = (
            stacked
            * tf.expand_dims(
                attention_weights,
                axis=-1
            )
        )

        fused = tf.reduce_sum(
            weighted,
            axis=1
        )

        return fused, attention_weights


# ============================================================
# MODEL
# ============================================================

visual_input = tf.keras.Input(
    shape=Xv_train.shape[1:],
    name="visual_input"
)

behaviour_input = tf.keras.Input(
    shape=Xb_train.shape[1:],
    name="behaviour_input"
)


# ============================================================
# VISUAL BRANCH
# ============================================================

visual_x = tf.keras.layers.Conv1D(
    filters=64,
    kernel_size=2,
    padding="same",
    activation="relu"
)(visual_input)

visual_x = tf.keras.layers.BatchNormalization()(
    visual_x
)

visual_x = tf.keras.layers.Dropout(
    0.20
)(visual_x)

visual_x = tf.keras.layers.GRU(
    64,
    return_sequences=False
)(visual_x)

visual_x = tf.keras.layers.Dense(
    32,
    activation="relu",
    name="visual_embedding"
)(visual_x)


# ============================================================
# BEHAVIOUR BRANCH
# ============================================================

behaviour_x = tf.keras.layers.Conv1D(
    filters=64,
    kernel_size=2,
    padding="same",
    activation="relu"
)(behaviour_input)

behaviour_x = tf.keras.layers.BatchNormalization()(
    behaviour_x
)

behaviour_x = tf.keras.layers.Dropout(
    0.20
)(behaviour_x)

behaviour_x = tf.keras.layers.GRU(
    64,
    return_sequences=False
)(behaviour_x)

behaviour_x = tf.keras.layers.Dense(
    32,
    activation="relu",
    name="behaviour_embedding"
)(behaviour_x)


# ============================================================
# ATTENTION FUSION
# ============================================================

attention_layer = ModalityAttention(
    units=32,
    name="modality_attention"
)

fused, attention_weights = attention_layer([
    visual_x,
    behaviour_x
])


# ============================================================
# CLASSIFICATION HEAD
# ============================================================

x = tf.keras.layers.Dense(
    64,
    activation="relu"
)(fused)

x = tf.keras.layers.BatchNormalization()(x)

x = tf.keras.layers.Dropout(
    0.30
)(x)

x = tf.keras.layers.Dense(
    32,
    activation="relu"
)(x)

x = tf.keras.layers.Dropout(
    0.20
)(x)

output = tf.keras.layers.Dense(
    3,
    activation="softmax",
    name="cognitive_load"
)(x)


# ============================================================
# MODEL
# ============================================================

model = tf.keras.Model(
    inputs=[
        visual_input,
        behaviour_input
    ],
    outputs=output,
    name="Attention_Multimodal_CNN_GRU"
)


# ============================================================
# COMPILE
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ============================================================
# SUMMARY
# ============================================================

print("\n")
model.summary()


# ============================================================
# CALLBACKS
# ============================================================

model_path = os.path.join(
    MODEL_DIR,
    "attention_multimodal_cnn_gru.keras"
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


# ============================================================
# TRAIN
# ============================================================

print("\n")
print("=" * 70)
print("TRAINING ATTENTION MODEL")
print("=" * 70)

history = model.fit(

    [
        Xv_train,
        Xb_train
    ],

    y_train,

    validation_data=(
        [
            Xv_val,
            Xb_val
        ],
        y_val
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    class_weight=class_weights,

    callbacks=callbacks,

    verbose=1
)


# ============================================================
# LOAD BEST MODEL
# ============================================================

model = tf.keras.models.load_model(
    model_path,
    custom_objects={
        "ModalityAttention": ModalityAttention
    }
)


# ============================================================
# TEST
# ============================================================

probabilities = model.predict(
    [
        Xv_test,
        Xb_test
    ],
    verbose=0
)

predictions = np.argmax(
    probabilities,
    axis=1
)


# ============================================================
# METRICS
# ============================================================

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


print("\n")
print("=" * 70)
print("ATTENTION MODEL TEST RESULTS")
print("=" * 70)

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


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1, 2],
        target_names=[
            "LOW",
            "MEDIUM",
            "HIGH"
        ],
        zero_division=0
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1, 2]
)

print("\nConfusion Matrix:")
print(cm)


plt.figure(
    figsize=(6, 5)
)

plt.imshow(cm)

plt.title(
    "Attention Multimodal CNN-GRU"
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

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "attention_confusion_matrix.png"
    ),
    dpi=200
)

plt.close()


# ============================================================
# TRAINING CURVES
# ============================================================

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.title(
    "Attention Model Accuracy"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "attention_accuracy_curve.png"
    ),
    dpi=200
)

plt.close()


plt.figure(
    figsize=(8, 5)
)

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title(
    "Attention Model Loss"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "attention_loss_curve.png"
    ),
    dpi=200
)

plt.close()


# ============================================================
# SAVE METRICS
# ============================================================

metrics_df = pd.DataFrame({
    "model": [
        "Attention Multimodal CNN-GRU"
    ],
    "accuracy": [
        accuracy
    ],
    "precision_macro": [
        precision
    ],
    "recall_macro": [
        recall
    ],
    "f1_macro": [
        f1
    ]
})

metrics_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "attention_metrics.csv"
    ),
    index=False
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame({
    "true_label": y_test,
    "predicted_label": predictions,
    "prob_low": probabilities[:, 0],
    "prob_medium": probabilities[:, 1],
    "prob_high": probabilities[:, 2]
})

prediction_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "attention_predictions.csv"
    ),
    index=False
)


# ============================================================
# EXTRACT ATTENTION WEIGHTS
# ============================================================

attention_model = tf.keras.Model(
    inputs=model.inputs,
    outputs=[
        model.get_layer(
            "modality_attention"
        ).output[1]
    ]
)

attention_values = attention_model.predict(
    [
        Xv_test,
        Xb_test
    ],
    verbose=0
)

attention_df = pd.DataFrame({
    "visual_attention": attention_values[:, 0],
    "behaviour_attention": attention_values[:, 1],
    "true_label": y_test,
    "predicted_label": predictions
})

attention_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "modality_attention_weights.csv"
    ),
    index=False
)


# ============================================================
# FINAL
# ============================================================

print("\n")
print("=" * 70)
print("ATTENTION FUSION COMPLETED")
print("=" * 70)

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

print("\nModel saved:")
print(model_path)

print("\nResults saved:")
print(RESULTS_DIR)

print("\nGenerated files:")

for file in sorted(
    os.listdir(RESULTS_DIR)
):
    print(" -", file)