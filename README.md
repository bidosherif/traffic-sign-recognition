# Robust Traffic Sign Recognition

A deep learning project that uses Convolutional Neural Networks (CNNs) to recognize traffic signs and investigates how data augmentation improves model robustness under challenging image conditions.

## Project Overview

This project implements and compares two CNN models trained on the **German Traffic Sign Recognition Benchmark (GTSRB)** dataset.

- **Baseline Model:** Trained using the original training images.
- **Augmented Model:** Trained using data augmentation to improve generalization and robustness against image distortions.

The models are evaluated on clean images and corrupted images with different levels of noise, blur, brightness, and darkness.

## Key Results

The augmented model achieved better performance on corrupted images while maintaining almost the same accuracy on clean images.

| Evaluation      | Baseline | Augmented | Improvement |
|-----------------|----------|-----------|-------------|
|    Clean        |  98.08%  |  97.97%   |   -0.11 pp  |
|Mean Corrupted   |  86.43%  |  91.30%   |  +4.87 pp   |
|Noise Level 3    |  54.48%  |  76.40%   |  +21.92 pp  |
|Blur Level 3     |  85.78%  |  90.45%   |  +4.67 pp   |
|Darker Level 3   |  90.43%  |  94.50%   |  +4.07 pp   |
|Brighter Level 3 |  77.17%  |  80.39%   |  +3.21 pp   |

**Main finding:** Data augmentation improved average accuracy across corrupted test conditions by 4.87 percentage points, with the strongest improvement under severe noise.

## Dataset

The project uses the German Traffic Sign Recognition Benchmark (GTSRB).

- 43 traffic sign classes.
- 51,839 images processed.
- Training: 33,359 images.
- Validation: 5,850 images.
- Testing: 12,630 images.

The preprocessing pipeline prepares the images for CNN training by cropping, resizing, normalizing, and encoding class labels.

The dataset is not included in this repository. Download it separately and configure its location in `preprocess.py`.

## Project Structure

```text
robust-traffic-sign-recognition/
│
├── app.py
├── train.py
├── preprocess.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── results/
│   └── results.csv
│
└── screenshots/
    └── gui.png
```

## Technologies

- Python
- TensorFlow / Keras
- NumPy
- OpenCV
- Matplotlib
- CustomTkinter

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/bidosherif/traffic-sign-recognition.git
cd robust-traffic-sign-recognition
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the dataset

Download the GTSRB dataset and configure the dataset directory in `preprocess.py`.

### 4. Preprocess the images

```bash
python preprocess.py
```

### 5. Train the models

```bash
python train.py
```

This generates the trained baseline and augmented models.

### 6. Launch the application

```bash
python app.py
```

The application uses the saved models to recognize traffic signs.

## Project Objectives

- Implement CNN-based traffic sign classification.
- Compare baseline and augmented training approaches.
- Investigate model robustness under different image corruptions.
- Evaluate the effect of data augmentation on real-world image variations.
- Build an interactive application for traffic sign recognition.

## Author

Computer Engineering Student

---

*This project was developed as part of a Neural Networks course.*