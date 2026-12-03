# Acoustic Guardian – FSC22 Dataset Analysis & Feature Extraction

An exploratory data analysis and acoustic feature extraction pipeline built using the **FSC22 (Forest Sound Classification) Dataset**. This repository investigates the temporal and spectral characteristics of forest sounds and develops machine-learning-ready representations for an energy-efficient, multi-stage forest acoustic monitoring system.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
   - [Dataset Structure](#dataset-structure)
   - [Target Sound Classes](#target-sound-classes)
3. [Acoustic Feature Extraction](#acoustic-feature-extraction)
   - [Temporal Features](#1-temporal-features)
   - [Spectral Features](#2-spectral-features)
   - [Classification-Ready Representations](#3-classification-ready-representations)
4. [Analysis & Visualizations](#analysis--visualizations)
   - [Single-File Acoustic Diagnostics](#1-single-file-acoustic-diagnostics)
   - [Global Acoustic Map](#2-global-acoustic-map)
   - [Master Timeline & Variance Analysis](#3-master-timeline--variance-analysis)
   - [Feature Distribution & Clustering](#4-feature-distribution--clustering)
5. [Integration with Acoustic Guardian](#integration-with-acoustic-guardian)
6. [Installation & Dependencies](#installation--dependencies)
7. [Future Scope](#future-scope)

---

## Project Overview

Forest environments contain a wide variety of acoustic signatures. Events such as chainsaw operation, gunshots, wood chopping, and animal vocalizations can indicate potentially harmful or anomalous activities.

The objective of this repository is to analyze these acoustic signatures, identify distinguishing characteristics across sound categories, and extract features that can support automated forest monitoring.

The analysis uses **Python and Librosa** to process `.wav` audio files, examine their temporal and frequency-domain properties, and generate visualizations for comparative analysis.

The extracted features contribute to a two-stage acoustic monitoring architecture:

- **Stage 1 – Lightweight Acoustic Monitoring:** Uses computationally efficient features such as MFCCs, Zero-Crossing Rate (ZCR), and RMS energy for continuous audio monitoring and threat-trigger generation.
- **Stage 2 – Detailed Sound Classification:** Uses high-resolution Log-Mel Spectrograms as inputs to a deep-learning classification model for more detailed sound identification.

---

## Dataset

This project uses the **FSC22 (Forest Sound Classification) Dataset**, containing audio recordings belonging to 27 forest-related sound classes.

The dataset includes environmental sounds, wildlife vocalizations, and human or mechanical activities.

### Dataset Structure

The expected directory structure is:

```text
FSC22/
├── Audio Wise V1.0/
│   ├── 6_xxxx.wav
│   ├── 15_xxxx.wav
│   └── ...
│
└── Metadata/
    └── Metadata V1.0 FSC22.csv
```

Audio files are organized using integer prefixes corresponding to their respective sound categories.

### Target Sound Classes

The following classes are specifically examined in the exploratory analysis:

**A. Environmental & Wildlife Sounds**

| Prefix | Sound Class |
|---|---|
| `6_` | Silence |
| `9_` | Vehicle Engine |
| `14_` | Firework |
| `15_` | Gunshot |
| `17_` | Whistling |
| `18_` | Speaking |
| `19_` | Footsteps |
| `20_` | Clapping |
| `23_` | Bird Chirping |
| `24_` | Wing Flapping |
| `25_` | Lion |
| `26_` | Wolf Howl |

**B. Mechanical & Human Activity Sounds**

| Prefix | Sound Class |
|---|---|
| `10_` | Axe |
| `11_` | Chainsaw |
| `12_` | Generator |
| `13_` | Handsaw |
| `16_` | Wood Chop |

*Note: These are the classes covered in the described exploratory analysis, not an exhaustive listing of all 27 FSC22 classes.*

---

## Acoustic Feature Extraction

The pipeline extracts features that capture different properties of an audio signal, including amplitude variations, frequency distribution, tonal characteristics, and spectral patterns.

### 1. Temporal Features

These features describe how sound intensity and signal characteristics change over time.

| Feature | Description |
|---|---|
| Waveform Amplitude | Represents changes in signal amplitude over time. |
| RMS Energy | Measures the short-term energy of the audio signal, helping identify loud and transient events. |
| Zero-Crossing Rate (ZCR) | Measures how frequently the signal changes sign, helping distinguish tonal and noise-like sounds. |

### 2. Spectral Features

These features characterize the frequency-domain properties of audio signals.

| Feature | Description |
|---|---|
| Spectral Centroid | Measures the center of mass of the frequency spectrum and represents perceived brightness. |
| Fundamental Frequency (F0) | Estimates the fundamental pitch of tonal audio signals. |
| Chromagram (Chroma STFT) | Represents the distribution of energy across 12 pitch classes. |

Pitch estimation is explored using Librosa's YIN and piptrack algorithms.

### 3. Classification-Ready Representations

The following representations are explored for their suitability in the multi-stage classification pipeline.

| Feature | Configuration | Application |
|---|---|---|
| MFCC | 13 coefficients | Compact acoustic representation for lightweight monitoring. |
| Log-Mel Spectrogram | 128 Mel bands | Time-frequency representation for deep-learning classification. |

**MFCCs:** Mel-Frequency Cepstral Coefficients represent the spectral envelope of an audio signal using a compact set of coefficients. They provide a computationally efficient representation for acoustic analysis.

**Log-Mel Spectrograms:** These represent audio energy across logarithmically spaced Mel-frequency bands over time. They preserve detailed time-frequency information and are suitable for CNN-based classification.

---

## Analysis & Visualizations

The repository includes several visualization techniques to understand and compare the acoustic characteristics of different sound classes.

### 1. Single-File Acoustic Diagnostics

Provides a detailed analysis of an individual audio recording through multiple visualizations:

- Audio waveform.
- Linear-frequency spectrogram.
- Fundamental pitch tracking contour.
- RMS energy profile.

These plots help examine the temporal and spectral characteristics of individual sound events.

### 2. Global Acoustic Map

A global visualization representing the average intensity profiles across **375 filtered audio files**.

- Audio files are arranged according to their respective sound categories.
- Horizontal delimiters indicate boundaries between different source categories.
- The visualization provides an overview of intensity variations across the dataset.

### 3. Master Timeline & Variance Analysis

A multi-panel comparative visualization examining three major acoustic parameters:

- Amplitude.
- Spectral Centroid.
- Fundamental Pitch.

The features are compared over a normalized time horizon of 5 seconds.

**Plot interpretation:**

- **Solid lines:** Represent the mean feature trajectory for each sound class.
- **Shaded regions:** Represent standard deviation, indicating the variation within each class.

This comparison helps identify similarities and differences in the temporal evolution of different acoustic events.

### 4. Feature Distribution & Clustering

Feature-based comparisons help investigate the separability of different sound categories.

Examples include:

- ZCR versus Spectral Centroid distributions.
- Frequency and pitch intensity comparisons.
- Class-wise acoustic feature distributions.

These visualizations help identify potentially useful features for distinguishing tonal, harmonic, transient, and noise-dominated sounds.

---

## Integration with Acoustic Guardian

This repository supports the data analysis and feature engineering component of **Acoustic Guardian**, a forest acoustic monitoring system designed to detect potentially harmful activities through environmental audio.

The extracted acoustic representations contribute to the following architecture:

| Component | Approach | Purpose |
|---|---|---|
| Stage 1 | Lightweight acoustic features | Continuous monitoring and potential threat detection |
| Stage 2 | Deep-learning classification using Log-Mel Spectrograms | Detailed classification of detected acoustic events |

The objective of this architecture is to minimize unnecessary computational overhead by reserving more intensive classification for potentially significant acoustic events.

The exploratory analysis provides the foundation for understanding sound characteristics, selecting relevant features, and developing the classification pipeline.

---

## Installation & Dependencies

### Prerequisites

- Python 3.9 or later.
- FSC22 dataset.
- Jupyter Notebook or Google Colab (recommended for exploratory analysis).

### Install Dependencies

Install the required Python libraries:

```bash
pip install librosa matplotlib numpy scipy pandas seaborn
```

### Running the Analysis

1. Clone the repository.
2. Download or mount the FSC22 dataset.
3. Configure the dataset root directory in the notebook.
4. Install the required dependencies.
5. Execute the analysis notebooks to perform feature extraction and generate visualizations.

---

## Future Scope

Potential extensions of this work include:

- Further investigation of discriminative acoustic features for forest threat detection.
- Optimization of lightweight feature extraction for continuous monitoring.
- Development and evaluation of machine-learning-based acoustic classification models.
- Integration of acoustic analysis with real-time monitoring and alert generation.
- Evaluation of computational efficiency for deployment on resource-constrained edge devices.

---

## Technologies Used

- **Programming Language:** Python
- **Audio Processing:** Librosa, SciPy
- **Numerical Computing:** NumPy, Pandas
- **Data Visualization:** Matplotlib, Seaborn
- **Development Environment:** Jupyter Notebook, Google Colab
