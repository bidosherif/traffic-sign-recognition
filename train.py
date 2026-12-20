"""
train.py  |  PERSON B - model side  (the robustness_test section is explained by PERSON A)
Robust Traffic Sign Recognition (GTSRB) - ECE4602 Neural Networks

1. Trains a BASELINE CNN on the normal training images.
2. Tests it on clean images and on noisy, blurred, darker and brighter ones (3 levels each).
3. Trains the SAME CNN again with augmentation and repeats exactly the same tests.
4. Prints and saves the before/after table, the bar chart, the training curves and both models.

Run:  python train.py     (after preprocess.py)
"""
import csv
from typing import Iterator

import cv2
import matplotlib
matplotlib.use("Agg")       # draw to files, so no display is needed
import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

from preprocess import BASE_DIR, DATA_FILE, IMG_SIZE, NUM_CLASSES, SEED, corrupt

# ============================ CONFIG ============================
EPOCHS = 30                 # maximum; early stopping usually ends sooner
BATCH_SIZE = 64             # L3: mini-batches = many updates per epoch, noise helps leave poor minima
LEARNING_RATE = 1e-3        # L3: too big diverges, too small is slow. 0.001 is Adam's usual value
PATIENCE = 6                # L3/L4: MATLAB's max_fail = 6
DROPOUT = 0.5               # L11: dropout in the FC layer
MAX_ROTATION = 15           # degrees
MAX_ZOOM = 1.15             # crop: keep at least 1/1.15 of the image
MAX_SHIFT = 2               # pixels
MAX_SEVERITY = 3            # augmentation covers the same range as the tests

BASELINE_MODEL = BASE_DIR / "model_baseline.keras"
AUGMENTED_MODEL = BASE_DIR / "model_augmented.keras"
RESULTS_CSV = BASE_DIR / "results.csv"
CHART_PNG = BASE_DIR / "results_before_after.png"
CURVES_PNG = BASE_DIR / "training_curves.png"

# PERSON A - robustness tests. Name in the table: (corruption, sign of the severity).
# A negative brightness severity means darker.
TESTS = {"Noise": ("noise", 1), "Blur": ("blur", 1), "Darker": ("brightness", -1), "Brighter": ("brightness", 1)}
LEVELS = (1, 2, 3)
# ================================================================

Data = dict[str, np.ndarray]


# ----------------------------- Model -----------------------------
def build_model() -> keras.Model:
    """L11 pattern: [Conv -> ReLU -> Pool] x 3 -> Flatten -> FC -> Softmax."""
    model = keras.Sequential([layers.Input((IMG_SIZE, IMG_SIZE, 3))])
    for filters in (32, 64, 128):                           # L11: maps get smaller but deeper
        model.add(layers.Conv2D(filters, 3, padding="same"))  # L11: 3x3 filters (VGG), P = 1 keeps the size
        model.add(layers.BatchNormalization())              # L11: keeps layer inputs scaled, so training is stable
        model.add(layers.Activation("relu"))                # L3/L11: max(0, n), no vanishing gradient for n > 0
        model.add(layers.MaxPooling2D(2))                   # L11: halves the size, tolerates small shifts
    model.add(layers.Flatten())                             # L11: 3x3x128 block -> vector of 1152
    model.add(layers.Dense(128, activation="relu"))         # L3/L11: FC layer combines the features
    model.add(layers.Dropout(DROPOUT))                      # L11: against overfitting; FC has the most weights
    model.add(layers.Dense(NUM_CLASSES, activation="softmax"))  # L3: 43 class probabilities
    model.compile(optimizer=keras.optimizers.Adam(LEARNING_RATE),  # L11 Adam = momentum + adaptive rate (L3)
                  loss="categorical_crossentropy",          # L3/L11: classification loss for one-hot targets
                  metrics=["accuracy"])                     # L4: correct / total
    return model


# -------------------------- Augmentation --------------------------
def augment(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random new version of a training image; the class stays the same.

    L11 lists flips, crops and rotations. Flips are NOT used: a mirrored 'keep right' is 'keep left'.
    """
    centre = ((IMG_SIZE - 1) / 2,) * 2
    matrix = cv2.getRotationMatrix2D(centre, rng.uniform(-MAX_ROTATION, MAX_ROTATION), rng.uniform(1, MAX_ZOOM))
    matrix[:, 2] += rng.uniform(-MAX_SHIFT, MAX_SHIFT, 2)
    image = cv2.warpAffine(image, matrix, (IMG_SIZE, IMG_SIZE), borderMode=cv2.BORDER_REPLICATE)

    kind = rng.choice(["none", "noise", "blur", "brightness"])   # 1 in 4 stays clean, to protect clean accuracy
    if kind == "none":
        return image
    low = -MAX_SEVERITY if kind == "brightness" else 0           # brightness goes both ways
    return corrupt(image, kind, rng.uniform(low, MAX_SEVERITY), rng)


def augmented_batches(x: np.ndarray, y: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Endless mini-batches, augmented differently every epoch, so the CNN never sees the same image twice."""
    rng = np.random.default_rng(SEED)
    while True:
        order = rng.permutation(len(x))                          # L2: shuffle the training data each epoch
        for start in range(0, len(x), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            yield np.stack([augment(image, rng) for image in x[batch]]), y[batch]


# ---------------------------- Training ----------------------------
def train(data: Data, use_augmentation: bool) -> tuple[keras.Model, dict[str, list[float]]]:
    """Train one model. The same seed gives both models the same initial weights: a fair comparison."""
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)                            # L4: repeatable runs
    model = build_model()
    stop = keras.callbacks.EarlyStopping("val_loss", patience=PATIENCE, restore_best_weights=True)   # L3
    x, y = data["x_train"], data["y_train"]
    common = dict(epochs=EPOCHS, validation_data=(data["x_val"], data["y_val"]), callbacks=[stop], verbose=2)
    if use_augmentation:
        steps = int(np.ceil(len(x) / BATCH_SIZE))
        history = model.fit(augmented_batches(x, y), steps_per_epoch=steps, shuffle=False, **common)
    else:
        history = model.fit(x, y, batch_size=BATCH_SIZE, shuffle=True, **common)
    return model, history.history


# ---------------- Evaluation  (PERSON A: robustness_test) ----------------
def accuracy(model: keras.Model, x: np.ndarray, y: np.ndarray) -> float:
    """L4: the largest output wins (vec2ind); accuracy = correct / total, in percent."""
    predicted = model.predict(x, batch_size=512, verbose=0).argmax(axis=1)
    return 100 * float(np.mean(predicted == y.argmax(axis=1)))


def robustness_test(model: keras.Model, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Accuracy on clean and corrupted test images. The fixed seed gives both models identical images."""
    rng = np.random.default_rng(SEED)
    results = {"Clean": accuracy(model, x, y)}
    for name, (kind, sign) in TESTS.items():
        for level in LEVELS:
            damaged = np.stack([corrupt(image, kind, sign * level, rng) for image in x])
            results[f"{name} {level}"] = accuracy(model, damaged, y)
    results["Mean corrupted"] = float(np.mean(list(results.values())[1:]))
    return results


# ---------------------------- Reporting ----------------------------
def report_table(before: dict[str, float], after: dict[str, float]) -> None:
    """Print the before/after table and save it as results.csv."""
    print(f"\n{'Test set':<16}{'Baseline %':>12}{'Augmented %':>13}{'Change':>9}")
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Test set", "Baseline %", "Augmented %", "Change"])
        for name in before:
            change = after[name] - before[name]
            print(f"{name:<16}{before[name]:>12.2f}{after[name]:>13.2f}{change:>+9.2f}")
            writer.writerow([name, f"{before[name]:.2f}", f"{after[name]:.2f}", f"{change:+.2f}"])


def plot_comparison(before: dict[str, float], after: dict[str, float]) -> None:
    """Before/after bar chart, one group of bars per test set."""
    names = [n for n in before if n != "Mean corrupted"]
    x = np.array([i + 0.6 * ((i + 2) // 3) for i in range(len(names))])     # extra gap between corruption types
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.bar(x - 0.2, [before[n] for n in names], 0.37, label="Baseline", color="#257de0", zorder=2)
    ax.bar(x + 0.2, [after[n] for n in names], 0.37, label="Augmented", color="#f47230", zorder=2)
    ax.set_xticks(x, [n.replace(" ", "\n") for n in names], fontsize=9)
    ax.set(ylim=(0, 100), ylabel="Test accuracy (%)")
    ax.set_title("Accuracy before and after augmentation (severity 1 to 3)", loc="left", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False, borderaxespad=0.2)
    ax.grid(axis="y", color="#e4e4e4", zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    fig.savefig(CHART_PNG, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_curves(histories: dict[str, dict[str, list[float]]]) -> None:
    """L4 performance plot: training and validation loss per epoch, with the best epoch marked."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (title, h) in zip(axes, histories.items()):
        epochs = np.arange(1, len(h["loss"]) + 1)
        best = int(np.argmin(h["val_loss"]))
        ax.plot(epochs, h["loss"], label="Training", color="#257de0", lw=2)
        ax.plot(epochs, h["val_loss"], label="Validation", color="#f47230", lw=2)
        ax.plot(best + 1, h["val_loss"][best], "o", ms=9, mfc="none", mec="#333333", label="Best epoch")
        ax.set(title=title, xlabel="Epoch")
        ax.grid(color="#e4e4e4")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Cross-entropy loss")
    axes[1].legend(frameon=False)
    fig.savefig(CURVES_PNG, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ------------------------------ Main ------------------------------
def main() -> None:
    if not DATA_FILE.exists():
        raise SystemExit(f"{DATA_FILE.name} not found. Run preprocess.py first.")
    with np.load(DATA_FILE) as file:
        data = {key: file[key] for key in file.files}
    test = data["x_test"], data["y_test"]

    print("\n=== (a, b) Baseline: train, then test on clean and corrupted images ===")
    build_model().summary()
    baseline, baseline_history = train(data, use_augmentation=False)
    baseline.save(BASELINE_MODEL)
    before = robustness_test(baseline, *test)
    print(f"Baseline accuracy on the clean test set: {before['Clean']:.2f}%")

    print("\n=== (c, d) Augmented: retrain, then repeat the same tests ===")
    augmented, augmented_history = train(data, use_augmentation=True)
    augmented.save(AUGMENTED_MODEL)
    after = robustness_test(augmented, *test)

    report_table(before, after)
    plot_comparison(before, after)
    plot_curves({"Baseline": baseline_history, "Augmented": augmented_history})
    print(f"\nSaved both models, {RESULTS_CSV.name}, {CHART_PNG.name} and {CURVES_PNG.name}. Next: python app.py")


if __name__ == "__main__":
    main()
