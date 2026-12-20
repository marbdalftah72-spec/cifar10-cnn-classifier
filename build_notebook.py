#!/usr/bin/env python3
"""Build CIFAR10_CNN_Project.ipynb from the assignment PDF spec (9 code cells)."""
import json
from pathlib import Path

OUT = Path(__file__).parent / "CIFAR10_CNN_Project.ipynb"

CELLS = []

def md(text):
    CELLS.append(("markdown", text))

def code(text):
    CELLS.append(("code", text))

md("""# CNN Image Classification Using CIFAR-10 Dataset
**Neural Network 26-27 — Practical Assignment** | TensorFlow / Keras | Google Colab (T4 GPU)

A 3-block VGG-style CNN trained on CIFAR-10 with a stratified 90/10 train/validation split
(45,000 train / 5,000 validation); the 10,000-image test set stays untouched until final evaluation.""")

# ---------------------------------------------------------------- Cell 1
code('''import json
import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

# Reproducibility
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
keras.utils.set_random_seed(SEED)

# GPU memory growth configuration
gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)

print(f"TensorFlow Version : {tf.__version__}")
print(f"Active Device      : {'GPU (' + str(len(gpus)) + ' detected)' if gpus else 'CPU'}")
print(f"Outputs Directory  : {OUTPUT_DIR.resolve()}")''')

# ---------------------------------------------------------------- Cell 2
code('''def stratified_train_val_split(x, y, val_ratio=0.10, seed=42):
    """Stratified split that preserves class proportions in train and validation sets."""
    rng = np.random.default_rng(seed)
    y_flat = y.reshape(-1)
    train_idx_list, val_idx_list = [], []
    for cls in np.unique(y_flat):
        cls_idx = np.where(y_flat == cls)[0]
        rng.shuffle(cls_idx)
        n_val = max(1, int(round(len(cls_idx) * val_ratio)))
        val_idx_list.append(cls_idx[:n_val])
        train_idx_list.append(cls_idx[n_val:])
    train_idx = np.concatenate(train_idx_list)
    val_idx = np.concatenate(val_idx_list)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx]


# Load CIFAR-10 Dataset (downloads automatically via Keras)
(x_train_full, y_train_full), (x_test, y_test) = keras.datasets.cifar10.load_data()

# Normalize pixel values to [0.0, 1.0]
x_train_full = x_train_full.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Stratified 90/10 train/validation split
x_train, y_train, x_val, y_val = stratified_train_val_split(
    x_train_full, y_train_full, val_ratio=0.10, seed=SEED
)
y_train = y_train.reshape(-1).astype("int64")
y_val = y_val.reshape(-1).astype("int64")
y_test = y_test.reshape(-1).astype("int64")

NUM_CLASSES = len(CIFAR10_CLASSES)

# One-hot encode labels (enables label smoothing in CategoricalCrossentropy)
y_train_cat = keras.utils.to_categorical(y_train, NUM_CLASSES)
y_val_cat = keras.utils.to_categorical(y_val, NUM_CLASSES)
y_test_cat = keras.utils.to_categorical(y_test, NUM_CLASSES)

print(f"Training Set   : {x_train.shape}  Labels: {y_train_cat.shape}")
print(f"Validation Set : {x_val.shape}  Labels: {y_val_cat.shape}")
print(f"Test Set       : {x_test.shape}  Labels: {y_test_cat.shape}")
print(f"Pixel Range    : [{x_train.min():.1f}, {x_train.max():.1f}]")''')

# ---------------------------------------------------------------- Cell 3
code('''# Exploratory Data Inspection — Representative Sample Grid
fig, axes = plt.subplots(2, 5, figsize=(11.5, 4.8), dpi=150)
fig.suptitle("CIFAR-10 Dataset — Representative Samples Across All 10 Classes",
             fontsize=13, fontweight="bold")
for ax, cls_id in zip(axes.flat, range(10)):
    sample_idx = int(np.where(y_train == cls_id)[0][0])
    ax.imshow(x_train[sample_idx])
    ax.axis("off")
    ax.set_title(f"{cls_id}: {CIFAR10_CLASSES[cls_id].title()}",
                 fontsize=10.5, fontweight="semibold")
plt.tight_layout()
plt.show()''')

# ---------------------------------------------------------------- Cell 4
code('''# 3-Block VGG-Style CNN Architecture & Compilation
def build_cifar10_cnn(input_shape=(32, 32, 3), num_classes=10, weight_decay=1e-4,
                      learning_rate=1e-3, label_smoothing=0.05):
    reg = regularizers.l2(weight_decay)

    # GPU-accelerated data augmentation (active only during model.fit)
    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomTranslation(0.10, 0.10, fill_mode="reflect"),
            layers.RandomRotation(0.05, fill_mode="reflect"),
            layers.RandomZoom(0.10, 0.10, fill_mode="reflect"),
        ],
        name="data_augmentation",
    )

    inputs = keras.Input(shape=input_shape, name="cifar10_input")
    x = data_augmentation(inputs)

    for block_idx, (filters, dropout_rate) in enumerate(
        zip((64, 128, 256), (0.20, 0.30, 0.40)), start=1
    ):
        prefix = f"block{block_idx}"
        for idx in (1, 2):
            x = layers.Conv2D(
                filters=filters, kernel_size=(3, 3), padding="same",
                use_bias=False, kernel_initializer="he_normal",
                kernel_regularizer=reg, name=f"{prefix}_conv{idx}",
            )(x)
            x = layers.BatchNormalization(name=f"{prefix}_bn{idx}")(x)
            x = layers.Activation("relu", name=f"{prefix}_relu{idx}")(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), name=f"{prefix}_pool")(x)
        x = layers.Dropout(dropout_rate, name=f"{prefix}_dropout")(x)

    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(256, kernel_initializer="he_normal",
                     kernel_regularizer=reg, name="fc_dense")(x)
    x = layers.BatchNormalization(name="fc_bn")(x)
    x = layers.Activation("relu", name="fc_relu")(x)
    x = layers.Dropout(0.50, name="fc_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="CIFAR10_DeepCNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=[
            keras.metrics.CategoricalAccuracy(name="accuracy"),
            keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_accuracy"),
        ],
    )
    return model


model = build_cifar10_cnn()
model.summary()''')

# ---------------------------------------------------------------- Cell 5
code('''# Callbacks (Checkpoint, ReduceLROnPlateau, EarlyStopping) & Training
EPOCHS = 50
BATCH_SIZE = 64
CHECKPOINT_PATH = OUTPUT_DIR / "best_cifar10_cnn.keras"

callbacks = [
    keras.callbacks.ModelCheckpoint(
        filepath=str(CHECKPOINT_PATH), monitor="val_accuracy",
        save_best_only=True, mode="max", verbose=1,
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1,
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_accuracy", mode="max", patience=10,
        restore_best_weights=True, verbose=1,
    ),
]

history = model.fit(
    x_train, y_train_cat,
    validation_data=(x_val, y_val_cat),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1,
)''')

# ---------------------------------------------------------------- Cell 6
code('''# Required Graph 1 — Training Accuracy vs. Validation Accuracy (300 DPI)
plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#cbd5e1",
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.5,
    "axes.labelweight": "semibold",
})

train_acc = np.asarray(history.history["accuracy"], dtype=float)
val_acc = np.asarray(history.history["val_accuracy"], dtype=float)
epochs_range = np.arange(1, len(train_acc) + 1)

best_acc_idx = int(np.argmax(val_acc))
best_acc_epoch = int(epochs_range[best_acc_idx])
best_val_acc = float(val_acc[best_acc_idx])

fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=300)
ax.plot(epochs_range, train_acc * 100, color="#1d4ed8", linewidth=2.3, label="Training Accuracy")
ax.plot(epochs_range, val_acc * 100, color="#ea580c", linewidth=2.3, label="Validation Accuracy")
ax.axvline(best_acc_epoch, color="#64748b", linestyle=":", linewidth=1.3, alpha=0.85)
ax.scatter([best_acc_epoch], [best_val_acc * 100], color="#ea580c", s=65, zorder=5)

x_off = -12 if best_acc_epoch > len(epochs_range) * 0.65 else 12
ha_align = "right" if best_acc_epoch > len(epochs_range) * 0.65 else "left"
ax.annotate(
    f"Best Val Acc: {best_val_acc * 100:.2f}%\\n(Epoch {best_acc_epoch})",
    xy=(best_acc_epoch, best_val_acc * 100),
    xytext=(x_off, -48), textcoords="offset points",
    ha=ha_align, fontsize=9.5, fontweight="bold", color="#9a3412",
    bbox=dict(boxstyle="round,pad=0.35", fc="#fff7ed", ec="#fdba74", lw=1.0),
    arrowprops=dict(arrowstyle="->", color="#ea580c", lw=1.2),
)

ax.set_title("Training Accuracy vs. Validation Accuracy (CIFAR-10 CNN)", pad=12)
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy (%)")
ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
ax.set_xlim(1, max(2, len(epochs_range)))
ax.set_ylim(max(0, min(train_acc.min(), val_acc.min()) * 100 - 5), 100.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "training_vs_validation_accuracy.png", dpi=300, bbox_inches="tight")
plt.show()''')

# ---------------------------------------------------------------- Cell 7
code('''# Required Graph 2 — Training Loss vs. Validation Loss (300 DPI)
train_loss = np.asarray(history.history["loss"], dtype=float)
val_loss = np.asarray(history.history["val_loss"], dtype=float)

best_loss_idx = int(np.argmin(val_loss))
best_loss_epoch = int(epochs_range[best_loss_idx])
lowest_val_loss = float(val_loss[best_loss_idx])

fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=300)
ax.plot(epochs_range, train_loss, color="#1d4ed8", linewidth=2.3, label="Training Loss")
ax.plot(epochs_range, val_loss, color="#dc2626", linewidth=2.3, label="Validation Loss")
ax.axvline(best_loss_epoch, color="#64748b", linestyle=":", linewidth=1.3, alpha=0.85)
ax.scatter([best_loss_epoch], [lowest_val_loss], color="#dc2626", s=65, zorder=5)

x_off = -12 if best_loss_epoch > len(epochs_range) * 0.65 else 12
ha_align = "right" if best_loss_epoch > len(epochs_range) * 0.65 else "left"
ax.annotate(
    f"Lowest Val Loss: {lowest_val_loss:.4f}\\n(Epoch {best_loss_epoch})",
    xy=(best_loss_epoch, lowest_val_loss),
    xytext=(x_off, 28), textcoords="offset points",
    ha=ha_align, fontsize=9.5, fontweight="bold", color="#991b1b",
    bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#fca5a5", lw=1.0),
    arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2),
)

ax.set_title("Training Loss vs. Validation Loss (CIFAR-10 CNN)", pad=12)
ax.set_xlabel("Epoch")
ax.set_ylabel("Categorical Cross-Entropy Loss")
ax.set_xlim(1, max(2, len(epochs_range)))
ax.set_ylim(0, max(train_loss.max(), val_loss.max()) * 1.08)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "training_vs_validation_loss.png", dpi=300, bbox_inches="tight")
plt.show()''')

# ---------------------------------------------------------------- Cell 8
code('''# Final Evaluation on Untouched CIFAR-10 Test Dataset & JSON Export
test_loss, test_acc, test_top3_acc = model.evaluate(x_test, y_test_cat, verbose=0)

y_probs = model.predict(x_test, batch_size=128, verbose=1)
y_pred = np.argmax(y_probs, axis=1)

# Confusion Matrix
cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
for t, p in zip(y_test, y_pred):
    cm[t, p] += 1

print("\\n" + "=" * 66)
print("FINAL TEST RESULTS")
print("=" * 66)
print(f"FINAL TEST LOSS             : {test_loss:.4f}")
print(f"FINAL TEST ACCURACY (Top-1) : {test_acc * 100:.2f}%")
print(f"FINAL TEST ACCURACY (Top-3) : {test_top3_acc * 100:.2f}%")

# Per-Class Precision / Recall / F1-Score
per_class_metrics = {}
print("\\n" + "-" * 58)
print(f"{'Class':<14}{'Precision':>10}{'Recall':>10}{'F1-Score':>10}{'Support':>10}")
print("-" * 58)
for idx, name in enumerate(CIFAR10_CLASSES):
    tp = int(cm[idx, idx])
    fp = int(cm[:, idx].sum() - tp)
    fn = int(cm[idx, :].sum() - tp)
    support = int(cm[idx, :].sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    per_class_metrics[name] = {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "support": support,
    }
    print(f"{name:<14}{prec:>10.4f}{rec:>10.4f}{f1:>10.4f}{support:>10d}")
print("-" * 58)
macro_f1 = float(np.mean([m["f1_score"] for m in per_class_metrics.values()]))
print(f"{'Macro Average':<14}{'':>10}{'':>10}{macro_f1:>10.4f}{len(y_test):>10d}")

summary = {
    "test_loss": round(float(test_loss), 4),
    "test_accuracy_top1": round(float(test_acc), 4),
    "test_accuracy_top3": round(float(test_top3_acc), 4),
    "macro_f1_score": round(macro_f1, 4),
    "epochs_trained": int(len(history.history["accuracy"])),
    "best_validation_accuracy": round(best_val_acc, 4),
    "best_validation_epoch": best_acc_epoch,
    "lowest_validation_loss": round(lowest_val_loss, 4),
    "per_class_metrics": per_class_metrics,
    "confusion_matrix": cm.tolist(),
}
with open(OUTPUT_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print(f"\\nSaved: {OUTPUT_DIR / 'evaluation_summary.json'}")
print(f"Saved: {CHECKPOINT_PATH}")''')

# ---------------------------------------------------------------- Cell 9
code('''# Diagnostic Error Analysis — Confusion Matrix & Sample Predictions
# 9A. Normalized 10x10 Confusion Matrix
cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0

fig, ax = plt.subplots(figsize=(9.5, 8.2), dpi=300)
im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Row-Normalized Accuracy (%)", fontsize=10)

ticks = np.arange(NUM_CLASSES)
ax.set_xticks(ticks)
ax.set_yticks(ticks)
ax.set_xticklabels(CIFAR10_CLASSES, rotation=35, ha="right", fontsize=10)
ax.set_yticklabels(CIFAR10_CLASSES, fontsize=10)
ax.grid(False)

for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        text_color = "#ffffff" if cm_norm[i, j] > 55 else "#0f172a"
        ax.text(j, i, f"{cm[i, j]}\\n({cm_norm[i, j]:.1f}%)",
                ha="center", va="center", fontsize=7.8, color=text_color)

ax.set_xlabel("Predicted Label", fontsize=10.5)
ax.set_ylabel("True Label", fontsize=10.5)
ax.set_title("CIFAR-10 Confusion Matrix — True vs. Predicted",
             fontsize=13.5, fontweight="bold", pad=14)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()

# 9B. Sample Predictions Grid — Top Row: Correct, Bottom Row: Misclassified
confidences = np.max(y_probs, axis=1) * 100.0
correct_idx = np.where(y_pred == y_test)[0][:5]
wrong_idx = np.where(y_pred != y_test)[0][:5]
selected = list(correct_idx) + list(wrong_idx)

fig, axes = plt.subplots(2, 5, figsize=(12.5, 5.6), dpi=300)
fig.suptitle("CIFAR-10 Test Predictions — Top Row: Correct | Bottom Row: Misclassified",
             fontsize=13, fontweight="bold", y=1.02)

for ax, idx in zip(axes.flat, selected):
    ax.imshow(np.clip(x_test[idx], 0.0, 1.0))
    ax.axis("off")
    is_correct = y_pred[idx] == y_test[idx]
    color = "#15803d" if is_correct else "#b91c1c"
    ax.set_title(
        f"Pred: {CIFAR10_CLASSES[y_pred[idx]]} ({confidences[idx]:.1f}%)\\n"
        f"True: {CIFAR10_CLASSES[y_test[idx]]}",
        color=color, fontsize=9.2, fontweight="semibold", pad=5,
    )

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "sample_predictions.png", dpi=300, bbox_inches="tight")
plt.show()''')

# ---------------------------------------------------------------- assemble
nb_cells = []
for kind, text in CELLS:
    lines = [line + "\n" for line in text.split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    if kind == "markdown":
        nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": lines})
    else:
        nb_cells.append({
            "cell_type": "code", "execution_count": None,
            "metadata": {}, "outputs": [], "source": lines,
        })

nb = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "accelerator": "GPU",
        "colab": {"provenance": []},
    },
    "cells": nb_cells,
}

OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")

# syntax-check every code cell
n_code = 0
for kind, text in CELLS:
    if kind == "code":
        n_code += 1
        compile(text, f"<cell {n_code}>", "exec")
print(f"Notebook written: {OUT} ({OUT.stat().st_size} bytes), {len(nb_cells)} cells, {n_code} code cells — all compile OK")
