# TCN Hip Moment Estimation

Temporal Convolutional Network (TCN) for estimating hip flexion/extension moments
from lower-extremity exoskeleton sensor data.

**Dataset**: Molinaro, D.D., Kang, I., & Young, A.J. — *"Estimating Human Joint
Moments Unifies Exoskeleton Control and Reduces User Effort."*

---

## Overview

This project implements a complete offline research pipeline for predicting
instantaneous left hip moments (Nm/kg) from 14 channels of exoskeleton sensor
data (hip encoders, thigh IMU, pelvis IMU) using a Temporal Convolutional Network.

**Key specifications:**
- 930 ms input window (186 samples at 200 Hz)
- 5 residual blocks with dilations [1, 2, 4, 8, 16]
- 50-channel hidden layers, kernel size 4
- Receptive field: 187 samples (935 ms)
- Leave-One-Subject-Out (LOSO) cross-validation across 20 subjects

## Project Structure

```
project/
├── config/config.yaml           # Central configuration (all hyperparameters)
├── data/
│   ├── raw/                     # Molinaro dataset (place data here)
│   └── processed/               # Preprocessed segments (auto-generated)
├── src/
│   ├── preprocessing/           # Data loading, filtering, NaN handling, windowing
│   ├── model/                   # TCN architecture
│   ├── training/                # Training loop, LOSO, early stopping
│   ├── evaluation/              # Metrics, gait cycle analysis, visualization
│   └── utils/                   # Config loader, seeding, logging
├── scripts/
│   ├── 01_preprocess.py         # Step 1: Preprocess raw data
│   ├── 02_train.py              # Step 2: 20-fold LOSO training
│   ├── 03_evaluate.py           # Step 3: Evaluate and generate figures
│   └── 04_hyperopt.py           # Optional: Hyperparameter search
└── results/                     # Models, predictions, figures, metrics
```

## Quick Start

### 1. Environment Setup

```bash
pip install -r requirements.txt
```

### 2. Prepare Data

Download the Molinaro et al. dataset and place it in `data/raw/` so that the
directory structure looks like:

```
data/raw/
├── AB15/
│   ├── LG_C0p0_S1p0_UC/
│   │   ├── exo.csv
│   │   ├── moment.csv
│   │   └── gp.csv
│   └── ...
├── AB16/
└── ...
```

### 3. Run the Pipeline

```bash
# Step 1: Preprocess (filter, NaN handling, segmentation)
python scripts/01_preprocess.py --config config/config.yaml

# Step 2: Train (20-fold LOSO)
python scripts/02_train.py --config config/config.yaml

# Step 3: Evaluate (metrics + 7 publication figures)
python scripts/03_evaluate.py --config config/config.yaml
```

### Partial Training

To train only specific folds (useful for debugging or parallelization):

```bash
python scripts/02_train.py --config config/config.yaml --folds 0 1 2
python scripts/02_train.py --config config/config.yaml --device cuda:1 --folds 10 11 12
```

### Hyperparameter Optimization (Optional)

```bash
python scripts/04_hyperopt.py --config config/config.yaml --n-trials 50 --folds 0 5 10
```

## Pipeline Details

### Stage 1: Preprocessing (`01_preprocess.py`)

1. **Data loading**: Discovers all LG (level-ground) trials for subjects AB15–AB34.
   Merges `exo.csv`, `moment.csv`, and `gp.csv` on the shared `time` column.

2. **Filtering**: Applies a 4th-order zero-phase Butterworth low-pass filter at 25 Hz
   to raw IMU channels (thigh accel/gyro, pelvis accel/gyro). Encoder signals and
   moments are already pre-filtered in the dataset and are not re-filtered.

3. **NaN handling**: Drops rows where any sensor or moment value is NaN, then segments
   the remaining data into contiguous blocks. Windows are only created within
   contiguous segments to avoid spanning temporal gaps.

4. **Output**: Saves per-subject `.npz` files in `data/processed/`.

### Stage 2: Training (`02_train.py`)

1. **LOSO splits**: For each of 20 folds, one subject is held out for testing,
   2 subjects for validation, and 17 for training.

2. **Normalization**: Z-score normalization computed from training data only.
   Ground truth moments are NOT normalized (kept in Nm/kg).

3. **Windowing**: 186-sample sliding windows with stride 1.

4. **Training**: Adam optimizer, MSE loss, ReduceLROnPlateau scheduler,
   gradient clipping, early stopping (patience=20).

5. **Output**: Best model checkpoint, predictions, and metrics per fold.

### Stage 3: Evaluation (`03_evaluate.py`)

Generates 7 publication-quality figures:

| Figure | Description |
|--------|-------------|
| Fig 1  | Predicted vs. ground truth time series (per-subject) |
| Fig 2  | Scatter plot with identity line, R², Pearson r |
| Fig 3  | Bland-Altman plot with limits of agreement |
| Fig 4  | Error distribution (histogram + violin) |
| Fig 5  | Gait-cycle-averaged moment curves (% gait cycle) |
| Fig 6  | Training curves (loss vs. epoch) across all folds |
| Fig 7  | Cross-subject RMSE and R² bar charts |

### Metrics

- **RMSE** (Nm/kg): Root mean squared error
- **NRMSE** (%): RMSE normalized by the subject's moment range
- **MAE** (Nm/kg): Mean absolute error
- **R²**: Coefficient of determination
- **Pearson r**: Linear correlation coefficient

## Model Architecture

```
Input (14 ch × 186 timesteps)
  → Residual Block (dilation=1) → ReLU
  → Residual Block (dilation=2) → ReLU
  → Residual Block (dilation=4) → ReLU
  → Residual Block (dilation=8) → ReLU
  → Residual Block (dilation=16) → ReLU
  → Features at last timestep
  → FC (50 → 1)
  → Hip Moment (Nm/kg)
```

Each residual block:
- 2 × [CausalConv1D → WeightNorm → ReLU → Dropout]
- 1×1 Conv skip connection (first block only, for channel projection)

## Configuration

All hyperparameters are centralized in `config/config.yaml`. Key settings:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model.channel_size` | 50 | Hidden channels per block |
| `model.kernel_size` | 4 | Convolution kernel size |
| `model.dropout` | 0.1 | Spatial dropout rate |
| `training.learning_rate` | 0.001 | Initial Adam learning rate |
| `training.batch_size` | 64 | Training batch size |
| `training.max_epochs` | 200 | Maximum training epochs |
| `cv.n_val_subjects` | 2 | Validation subjects per fold |

## Reproducibility

All random seeds are controlled via `config.seed` (default: 42). Deterministic
mode is enabled by default (`config.deterministic: true`), which sets:

- `torch.backends.cudnn.deterministic = True`
- `torch.backends.cudnn.benchmark = False`
- `CUBLAS_WORKSPACE_CONFIG = :4096:8`

## Citation

If you use this code, please cite the original dataset:

> Molinaro, D.D., Kang, I., & Young, A.J. "Estimating Human Joint Moments
> Unifies Exoskeleton Control and Reduces User Effort."

## License

This code is provided for research purposes. The dataset is subject to its
own license terms — see the original publication for details.
