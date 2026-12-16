# EEG-Based Stroke Severity Classification using DWT-MSAF-Mamba

Implementation code for the paper "EEG-Based Level of Stroke Classification
Using Multi-Scale Attention Fusion and Mamba" (Fifin Agustiana, Esmeralda
Contessa Djamal, Wina Witanti — Universitas Jenderal Achmad Yani).

## Overview
This repository contains the PyTorch training and evaluation pipeline for
EEG-based three-class stroke severity classification (`NoStroke`, `MinorStroke`,
`ModerateStroke`). It combines:
- **Discrete Wavelet Transform (DWT)**: `db4` level-5 decomposition at 128 Hz
  into Delta, Theta, Mu, and Beta sub-bands.
- **Multi-Scale Attention Fusion (MSAF)**: multi-branch dilated 1D convolutions
  (`dilations = 1, 3, 5`) with channel attention.
- **Mamba Temporal Modeling**: official `mamba-ssm` selective state-space blocks
  (plus a Transformer encoder baseline for comparison).

## Requirements
Install dependencies with:

```bash
pip install -r requirements.txt
```

> **Note:** `train.py` uses the official `mamba-ssm` package (`mamba_ssm.Mamba`),
> which typically requires PyTorch (`>=2.0`) in a CUDA-enabled Linux environment
> or a compatible prebuilt wheel.

## Dataset
This code expects EEG data as 5-second segments (640 samples × 14 channels at 128 Hz) stored as numeric CSV files, organized under `DATASET_STROKE/`:

```text
DATASET_STROKE/
├── NoStroke/
├── MinorStroke/
└── ModerateStroke/
```

The dataset used in this study is not publicly redistributed due to
patient data privacy and ethical approval terms. It is available from
the corresponding author upon reasonable request — see the Data and
Code Availability Statement in the manuscript.

## Usage
Update the `DATA_DIR` variable in `train.py` if needed, then run:

```bash
python train.py
```

The script runs five experiment suites—frequency-band evaluation, optimizer
comparison (`adam`, `adamax`, `nadam`, `rmsprop`), component ablation
(`msaf_only`, `mamba_only`, `msaf_mamba`), Transformer vs. Mamba baseline, and
the final `msaf_mamba` model—and writes checkpoints, training curves, confusion
matrices, CSV/TXT reports, and `split_manifest_used.csv` into `outputs/`
(`models/`, `plots/`, `reports/`, `splits/`).

## Citation
If you use this code, please cite the associated paper (citation
details to be added upon publication).
