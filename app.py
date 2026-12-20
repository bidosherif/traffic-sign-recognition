"""
app.py  |  PERSON A - live demo (GUI)
Robust Traffic Sign Recognition (GTSRB) - ECE4602 Neural Networks

Load a sign (or a random test image), damage it with noise, blur or brightness, and compare the
baseline and the augmented CNN side by side.

Install:  pip install tensorflow opencv-python pillow matplotlib customtkinter
Run:      python app.py     (after preprocess.py and train.py)
"""
from tkinter import filedialog, messagebox

import customtkinter as ctk
import numpy as np
from PIL import Image
from tensorflow import keras

from preprocess import DATA_FILE, NUM_CLASSES, SEED, corrupt, to_network_input
from train import AUGMENTED_MODEL, BASELINE_MODEL

# ============================ CONFIG ============================
BG, CARD, TRACK = "#12141a", "#1c1f28", "#2b2f3b"
TEXT, MUTED = "#f2f3f5", "#9aa0ad"
BLUE, ORANGE, GREEN, RED = "#338ced", "#e76624", "#3ecf6b", "#ff6b6b"
PREVIEW = 210               # size of the two image previews, in pixels
TOP_K = 3
CORRUPTIONS = {"Noise": "noise", "Blur": "blur", "Brightness": "brightness"}

CLASS_NAMES = [
    "Speed limit 20 km/h", "Speed limit 30 km/h", "Speed limit 50 km/h", "Speed limit 60 km/h",
    "Speed limit 70 km/h", "Speed limit 80 km/h", "End of speed limit 80 km/h", "Speed limit 100 km/h",
    "Speed limit 120 km/h", "No passing", "No passing for trucks over 3.5 t", "Right of way at next crossing",
    "Priority road", "Yield", "Stop", "No vehicles", "No trucks over 3.5 t", "No entry", "General caution",
    "Dangerous curve left", "Dangerous curve right", "Double curve", "Bumpy road", "Slippery road",
    "Road narrows on the right", "Road work", "Traffic signals", "Pedestrians", "Children crossing",
    "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing", "End of all limits",
    "Turn right ahead", "Turn left ahead", "Ahead only", "Go straight or right", "Go straight or left",
    "Keep right", "Keep left", "Roundabout mandatory", "End of no passing", "End of no passing for trucks",
]
assert len(CLASS_NAMES) == NUM_CLASSES
# ================================================================


def load_resources() -> tuple[dict, np.ndarray, np.ndarray]:
    """Load both models and the test set; stop with a clear message if a file is missing."""
    missing = [p.name for p in (DATA_FILE, BASELINE_MODEL, AUGMENTED_MODEL) if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing: " + ", ".join(missing) + "\n\nRun preprocess.py, then train.py.")
    models = {"Baseline": keras.models.load_model(BASELINE_MODEL),
              "Augmented": keras.models.load_model(AUGMENTED_MODEL)}
    with np.load(DATA_FILE) as data:
        return models, data["x_test"], data["y_test"].argmax(axis=1)


def to_photo(image: Image.Image, resample: Image.Resampling) -> ctk.CTkImage:
    """Scale an image to fit the preview square without changing its proportions."""
    scale = PREVIEW / max(image.size)
    size = tuple(max(1, round(s * scale)) for s in image.size)
    return ctk.CTkImage(image.resize(size, resample), size=size)


class ResultCard(ctk.CTkFrame):
    """One model's prediction: class name, confidence and top-3 bars."""

    def __init__(self, parent, title: str, subtitle: str, color: str):
        super().__init__(parent, fg_color=CARD, corner_radius=16)
        self.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(self, text=title, text_color=color, font=("", 18, "bold")).grid(
            row=0, column=0, sticky="w", padx=20, pady=(16, 0))
        ctk.CTkLabel(self, text=subtitle, text_color=MUTED, font=("", 12)).grid(
            row=1, column=0, sticky="w", padx=20)
        self.name = ctk.CTkLabel(self, text="", text_color=TEXT, font=("", 21, "bold"), anchor="w")
        self.name.grid(row=2, column=0, columnspan=2, sticky="w", padx=20, pady=(10, 0))
        self.status = ctk.CTkLabel(self, text="", font=("", 13), anchor="w")
        self.status.grid(row=3, column=0, columnspan=2, sticky="w", padx=20, pady=(0, 6))
        self.rows = []
        for i in range(TOP_K):
            label = ctk.CTkLabel(self, text="", text_color=TEXT, font=("", 13), anchor="w")
            value = ctk.CTkLabel(self, text="", text_color=MUTED, font=("", 13))
            bar = ctk.CTkProgressBar(self, progress_color=color, fg_color=TRACK, height=10)
            label.grid(row=4 + 2 * i, column=0, sticky="w", padx=20)
            value.grid(row=4 + 2 * i, column=1, sticky="e", padx=20)
            bar.grid(row=5 + 2 * i, column=0, columnspan=2, sticky="ew", padx=20, pady=(0, 8 if i < TOP_K - 1 else 18))
            self.rows.append((label, value, bar))

    def show(self, probabilities: np.ndarray, true_class: int | None) -> None:
        top = probabilities.argsort()[::-1][:TOP_K]
        self.name.configure(text=CLASS_NAMES[top[0]])
        status, color = f"{probabilities[top[0]]:.1%} confidence", MUTED
        if true_class is not None:
            correct = top[0] == true_class
            status, color = f"{'✓ Correct' if correct else '✗ Wrong'}  ·  {status}", GREEN if correct else RED
        self.status.configure(text=status, text_color=color)
        for (label, value, bar), c in zip(self.rows, top):
            label.configure(text=CLASS_NAMES[c])
            value.configure(text=f"{probabilities[c]:.1%}")
            bar.set(float(probabilities[c]))


class App(ctk.CTk):
    def __init__(self, models: dict, x_test: np.ndarray, y_test: np.ndarray):
        super().__init__(fg_color=BG)
        self.models, self.x_test, self.y_test = models, x_test, y_test
        self.rng = np.random.default_rng()          # unseeded: the demo picks different images each time
        self.clean: np.ndarray | None = None        # current image as 28x28x3 in [-1, 1]
        self.true_class: int | None = None          # only known for test-set images
        self.title("Robust Traffic Sign Recognition")
        self.geometry("1060x670")
        self.minsize(980, 670)
        self._build()
        self.load_random()

    # ------------------------- Layout -------------------------
    def _build(self) -> None:
        self.grid_columnconfigure((0, 1), weight=1, uniform="half")
        self.grid_rowconfigure(2, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=24, pady=(18, 10))
        ctk.CTkLabel(header, text="Robust Traffic Sign Recognition", text_color=TEXT,
                     font=("", 25, "bold")).pack(side="left")
        ctk.CTkButton(header, text="Random test image", command=self.load_random, height=36,
                      fg_color=TRACK, hover_color="#3a4050").pack(side="right")
        ctk.CTkButton(header, text="Load image", command=self.load_file, height=36,
                      fg_color="#1b64be", hover_color="#2370cd").pack(side="right", padx=10)

        top = ctk.CTkFrame(self, fg_color=CARD, corner_radius=16)
        top.grid(row=1, column=0, columnspan=2, sticky="ew", padx=24)
        top.grid_columnconfigure(2, weight=1)
        self.original_view = self._preview(top, 0, "Original")
        self.network_view = self._preview(top, 1, "What the CNN sees (28×28)")

        controls = ctk.CTkFrame(top, fg_color="transparent")
        controls.grid(row=0, column=2, rowspan=2, sticky="ew", padx=(14, 24))
        self.source = ctk.CTkLabel(controls, text="", text_color=TEXT, font=("", 15, "bold"), anchor="w",
                                   justify="left", wraplength=330)
        self.source.pack(fill="x", pady=(0, 22))
        ctk.CTkLabel(controls, text="Corruption", text_color=MUTED, anchor="w").pack(fill="x")
        self.kind = ctk.CTkSegmentedButton(controls, values=list(CORRUPTIONS), command=self.change_kind,
                                           height=36, selected_color="#1b64be", fg_color=TRACK,
                                           unselected_color=TRACK, text_color=TEXT)
        self.kind.set("Noise")
        self.kind.pack(fill="x", pady=(4, 20))
        self.severity_text = ctk.CTkLabel(controls, text="", text_color=MUTED, anchor="w")
        self.severity_text.pack(fill="x")
        self.slider = ctk.CTkSlider(controls, from_=0, to=3, number_of_steps=30, fg_color=TRACK,
                                    progress_color=BLUE, command=lambda _: self.refresh())
        self.slider.set(0)
        self.slider.pack(fill="x", pady=(6, 14))
        ctk.CTkButton(controls, text="Reset", command=self.reset, height=32, width=90,
                      fg_color=TRACK, hover_color="#3a4050").pack(anchor="w")

        self.cards = {"Baseline": ResultCard(self, "Baseline", "Trained on normal images only", BLUE),
                      "Augmented": ResultCard(self, "Augmented", "Trained with noise, blur, brightness, "
                                                                 "rotation and crops", ORANGE)}
        for column, card in enumerate(self.cards.values()):
            card.grid(row=2, column=column, sticky="new", pady=16, padx=(24, 8) if column == 0 else (8, 24))

    @staticmethod
    def _preview(parent, column: int, title: str) -> ctk.CTkLabel:
        ctk.CTkLabel(parent, text=title, text_color=MUTED).grid(row=0, column=column, pady=(12, 4))
        view = ctk.CTkLabel(parent, text="", width=PREVIEW, height=PREVIEW)
        view.grid(row=1, column=column, padx=(20, 4), pady=(0, 18))
        return view

    # ------------------------- Actions ------------------------
    def load_random(self) -> None:
        i = int(self.rng.integers(len(self.x_test)))
        self.true_class = int(self.y_test[i])
        self.set_image(self.x_test[i], self.to_picture(self.x_test[i]),
                       f"True class: {CLASS_NAMES[self.true_class]}", Image.Resampling.NEAREST)

    def load_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose a traffic sign image (cropped close to the sign)",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.ppm *.bmp *.webp"), ("All files", "*.*")])
        if not path:                                # the user pressed Cancel
            return
        try:
            with Image.open(path) as file:
                picture = file.convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            messagebox.showerror("Cannot open image", "This file is not a readable image. Please choose another one.")
            return
        self.true_class = None
        self.set_image(to_network_input(picture), picture, "Loaded image", Image.Resampling.LANCZOS)

    def set_image(self, clean: np.ndarray, picture: Image.Image, text: str, resample: Image.Resampling) -> None:
        self.clean = clean
        self.original_photo = to_photo(picture, resample)
        self.original_view.configure(image=self.original_photo)
        self.source.configure(text=text)
        self.refresh()

    def change_kind(self, kind: str) -> None:
        """Brightness goes both ways (darker/brighter), so its slider starts in the middle."""
        low = -3 if kind == "Brightness" else 0
        self.slider.configure(from_=low, number_of_steps=(3 - low) * 10)
        self.reset()

    def reset(self) -> None:
        self.slider.set(0)
        self.refresh()

    def refresh(self) -> None:
        """Apply the corruption, show the result and run both models."""
        kind, severity = self.kind.get(), round(self.slider.get(), 1)
        direction = "" if kind != "Brightness" or not severity else (" (darker)" if severity < 0 else " (brighter)")
        self.severity_text.configure(text=f"Severity: {abs(severity):.1f} / 3{direction}")
        # Same seed every time: the noise pattern stays still and only gets stronger with the slider
        damaged = corrupt(self.clean, CORRUPTIONS[kind], severity, np.random.default_rng(SEED))
        self.network_photo = to_photo(self.to_picture(damaged), Image.Resampling.NEAREST)
        self.network_view.configure(image=self.network_photo)
        for name, model in self.models.items():
            probabilities = np.asarray(model(damaged[None], training=False))[0]    # dropout is off when testing
            self.cards[name].show(probabilities, self.true_class)

    @staticmethod
    def to_picture(image: np.ndarray) -> Image.Image:
        """[-1, 1] array -> normal 0-255 picture (the inverse of the scaling in preprocess.py)."""
        return Image.fromarray(((image + 1) * 127.5).round().astype(np.uint8))


def main() -> None:
    ctk.set_appearance_mode("dark")
    print("Loading models ...")
    try:
        resources = load_resources()
    except Exception as error:      # missing or damaged files: explain instead of crashing
        root = ctk.CTk()
        root.withdraw()
        messagebox.showerror("Cannot start the demo", str(error))
        root.destroy()
        return
    App(*resources).mainloop()


if __name__ == "__main__":
    main()
