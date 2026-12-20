"""
preprocess.py  |  PERSON A - data side
Robust Traffic Sign Recognition (GTSRB) - ECE4602 Neural Networks

1. Loads GTSRB, crops each image to its ROI and resizes it to 28x28.
2. Scales pixels to [-1, 1] and one-hot encodes the 43 classes.
3. Makes a stratified train / validation / test split and saves one .npz file.

It also defines corrupt(): the noise, blur and brightness changes shared by train.py and app.py.

Run:  python preprocess.py
"""
import csv
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# ============================ CONFIG ============================
DATASET_DIR = r"C:\Users\abdul\OneDrive\Desktop\Neural Project\Data"   # <-- the ONLY line you must change
# Accepted layouts (detected automatically):
#   A) Kaggle:            DATASET_DIR/Train.csv, Test.csv, Train/0..42/*.png, Test/*.png
#   B) Folder per class:  DATASET_DIR/0..42/*.png   (00000..00042 and .ppm also work;
#                         ROI is read from GT-xxxxx.csv inside each folder if it exists)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "gtsrb_28x28.npz"
IMG_SIZE = 28
NUM_CLASSES = 43
VAL_FRACTION = 0.15     # L3/L4: 70/15/15 split
TEST_FRACTION = 0.15    # only used for layout B; layout A has an official test set
SEED = 42               # L4: fix the seed so the experiment is repeatable

# Change per severity step (levels 1, 2, 3). Images are in [-1, 1].
NOISE_STEP = 0.15       # std of the Gaussian noise
BLUR_STEP = 0.6         # sigma of the Gaussian filter, in pixels
BRIGHT_STEP = 1.5       # light is multiplied by 1.5 ** severity (negative = darker)
# ================================================================

IMAGE_TYPES = {".png", ".ppm", ".jpg", ".jpeg", ".bmp"}
Sample = tuple[Path, tuple[int, ...] | None, int, str]    # path, ROI, class, track


# ---------------------------- Loading ----------------------------
def track_id(path: Path, label: int) -> str:
    """GTSRB films each real sign as a 'track' of about 30 frames: 00020_00004_00002 = class_track_frame."""
    is_gtsrb_name = re.fullmatch(r"(\d{5}_)?\d{5}_\d{5}", path.stem)
    return f"{label}/{path.stem[:-6] if is_gtsrb_name else path.stem}"


def samples_from_csv(csv_path: Path) -> list[Sample]:
    """Read a GTSRB annotation file (Kaggle uses ',' and the original release uses ';')."""
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        delimiter = ";" if ";" in f.readline() else ","
        f.seek(0)
        samples = []
        for row in csv.DictReader(f, delimiter=delimiter):
            path = csv_path.parent / (row.get("Path") or row["Filename"])
            label = int(row["ClassId"])
            has_roi = bool(row.get("Roi.X1"))
            roi = tuple(int(row[f"Roi.{k}"]) for k in ("X1", "Y1", "X2", "Y2")) if has_roi else None
            samples.append((path, roi, label, track_id(path, label)))
    return samples


def samples_from_folders(root: Path) -> list[Sample]:
    """Read a folder-per-class dataset; the folder name is the class number."""
    samples = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdigit()):
        label = int(folder.name)
        annotations = next(folder.glob("GT-*.csv"), None)
        if annotations:
            samples += samples_from_csv(annotations)
        else:
            samples += [(p, None, label, track_id(p, label)) for p in sorted(folder.iterdir())
                        if p.suffix.lower() in IMAGE_TYPES]
    return samples


def find_samples(root: Path) -> tuple[list[Sample], list[Sample]]:
    """Return (training pool, official test set). The test list is empty for layout B."""
    if not root.is_dir():
        raise SystemExit(f"Dataset folder not found: {root}\nSet DATASET_DIR at the top of preprocess.py.")
    candidates = [root] + sorted(p for p in root.iterdir() if p.is_dir())   # also look one level down
    for base in candidates:
        if (base / "Train.csv").exists() and (base / "Test.csv").exists():
            return samples_from_csv(base / "Train.csv"), samples_from_csv(base / "Test.csv")
    for base in candidates:
        samples = samples_from_folders(base)
        if samples:
            return samples, []
    raise SystemExit(f"No GTSRB images found in {root}. See the accepted layouts in the CONFIG block.")


# ------------------------- Preprocessing -------------------------
def to_network_input(image: Image.Image, roi: tuple[int, ...] | None = None) -> np.ndarray:
    """Crop to the ROI, resize to 28x28x3 and scale to [-1, 1]."""
    image = image.convert("RGB")                 # keep colour: red/blue carries meaning on signs
    if roi:
        image = image.crop(roi)                  # the ROI removes background the CNN does not need
    image = image.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    # L4 mapminmax: y = 2(x - min)/(max - min) - 1 with min = 0, max = 255.
    # L3: scaled inputs make gradient descent faster and more stable.
    return np.asarray(image, dtype=np.float32) / 127.5 - 1.0


def load_arrays(samples: list[Sample]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load every readable image. Returns images, class numbers and track ids."""
    images, labels, tracks = [], [], []
    for i, (path, roi, label, track) in enumerate(samples, 1):
        try:
            with Image.open(path) as image:
                images.append(to_network_input(image, roi))
        except OSError:                          # missing or damaged file
            continue
        labels.append(label)
        tracks.append(track)
        if i % 5000 == 0:
            print(f"  {i}/{len(samples)} images")
    if not images:
        raise SystemExit("None of the listed images could be opened. Check DATASET_DIR.")
    if len(images) < len(samples):
        print(f"  Warning: skipped {len(samples) - len(images)} unreadable images")
    return np.stack(images), np.array(labels), np.array(tracks)


def one_hot(labels: np.ndarray) -> np.ndarray:
    """L4 ind2vec: class k becomes a vector of 43 values with a single 1."""
    return np.eye(NUM_CLASSES, dtype=np.float32)[labels]


def holdout_mask(labels: np.ndarray, tracks: np.ndarray, fraction: float, rng: np.random.Generator) -> np.ndarray:
    """Stratified split: hold out the same fraction of EVERY class, so rare signs are in every set.

    Whole tracks are moved together. Frames of one track are almost identical, so splitting them
    randomly would put near-copies of training images in validation/test and fake a high accuracy.
    """
    held_out = []
    for c in np.unique(labels):
        ids = rng.permutation(np.unique(tracks[labels == c]))
        held_out.extend(ids[:min(len(ids) - 1, max(1, round(fraction * len(ids))))])
    return np.isin(tracks, held_out)


# ------------------- Corruptions (robustness tests) -------------------
def corrupt(image: np.ndarray, kind: str, severity: float, rng: np.random.Generator) -> np.ndarray:
    """Damage one [-1, 1] image. kind: noise | blur | brightness. Brightness also accepts negatives."""
    if kind == "noise":            # like a cheap sensor at night: x + N(0, sigma^2) on every pixel
        image = image + rng.normal(0.0, NOISE_STEP * abs(severity), image.shape)
    elif kind == "blur":           # like motion or bad focus: convolution (L11) with a fixed Gaussian filter
        if severity:
            image = cv2.GaussianBlur(image, (0, 0), BLUR_STEP * abs(severity))
    elif kind == "brightness":     # like shadow or glare: multiply the light, where black = -1
        image = (image + 1.0) * BRIGHT_STEP ** severity - 1.0
    else:
        raise ValueError(f"Unknown corruption: {kind}")
    return np.clip(image, -1.0, 1.0).astype(np.float32)    # stay inside the valid pixel range


# ------------------------------ Main ------------------------------
def main() -> None:
    rng = np.random.default_rng(SEED)
    pool, official_test = find_samples(Path(DATASET_DIR))
    print(f"Loading {len(pool) + len(official_test)} images ...")
    x, y, tracks = load_arrays(pool)

    if official_test:              # layout A: GTSRB already provides a separate test set
        x_test, y_test, _ = load_arrays(official_test)
        val_fraction = VAL_FRACTION
    else:                          # layout B: take the test set out of the pool first
        test = holdout_mask(y, tracks, TEST_FRACTION, rng)
        x_test, y_test = x[test], y[test]
        x, y, tracks = x[~test], y[~test], tracks[~test]
        val_fraction = VAL_FRACTION / (1 - TEST_FRACTION)      # 15% of the whole, not of the rest
    val = holdout_mask(y, tracks, val_fraction, rng)

    np.savez_compressed(DATA_FILE,
                        x_train=x[~val], y_train=one_hot(y[~val]),
                        x_val=x[val], y_val=one_hot(y[val]),
                        x_test=x_test, y_test=one_hot(y_test))
    for name, labels in (("train", y[~val]), ("validation", y[val]), ("test", y_test)):
        print(f"  {name:<11}{len(labels):>6} images, {len(np.unique(labels))} classes")
    print(f"Saved {DATA_FILE.name}. Next: python train.py")


if __name__ == "__main__":
    main()
