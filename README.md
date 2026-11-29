# FedCRAFT

Official implementation of **FedCRAFT** (*Federated Coordinate-Free Relational Alignment via Fused Transport*) for the manuscript:

> **Debiased Coordinate-Free Fused Optimal Transport for Source-Record-Private Feature-Disjoint Federated Transfer**  
> *Manuscript currently under peer review at Expert Systems with Applications (Elsevier).*

## Overview

FedCRAFT enables single-round, source-record-level $(\varepsilon, \delta)$-differentially private knowledge transfer across completely feature-disjoint institutional silos ($d_s \neq d_t$, zero shared coordinates, no raw records, no gradients, and no source model exchange). Its four-stage pipeline integrates:

1. **Stage 1 — Record-Local Exact GDP Release & Heteroscedastic Metric Debiasing** (`fedcraft/dp_release.py`): record-local unit-sphere normalization ($C=1$), exact Gaussian Differential Privacy (GDP) composition over private class counts and spherical sums, analytic heteroscedastic bias subtraction, and Weyl-truncated Euclidean Distance Matrix (EDM) cone projection.
2. **Stage 2 — Target Manifold Diffusion & Coordinate-Free FGW Alignment** (`fedcraft/cf_fgw.py`): target-local cosine-$k$NN manifold diffusion, intrinsic spherical dispersion invariants, active geometric trilateration anchors, and multi-start noise-regularized entropic CF-FGW transport for both square ($C_t = K$) and semi-relaxed rectangular ($C_t \neq K$) regimes.
3. **Stage 3 — Perturbation-Stability Analysis & Operational Selective Gate** (`fedcraft/cf_fgw.py`): closed-form quadratic-swap energy gap evaluation matching the full square CF-FGW objective, rectangular conditional Sinkhorn stability, and a fixed median-scaled empirical operational gate for selective abstention.
4. **Stage 4 — Geometry-Distilled Target Representation Learner** (`fedcraft/target_learner.py`): GPU-accelerated residual LayerNorm encoder with reliability-weighted soft supervision and continuous debiased relational geometry distillation.

## Repository Structure

```text
.
├── fedcraft/
│   ├── __init__.py
│   ├── dp_release.py        # Stage 1: exact GDP release, debiasing, Weyl EDM cone
│   ├── cf_fgw.py            # Stages 2-3: CF-FGW alignment (square/rect) & selective gate
│   ├── target_learner.py    # Stage 4: target clustering & geometry-distilled neural learner
│   ├── baselines.py         # Nine single-round cross-space OT baselines
│   ├── datasets.py          # Feature-disjoint benchmark loaders & synthetic stress test
│   └── metrics.py           # Accuracy, Macro-F1, Macro-AUC, ECE, Brier, AURC, Sel-AUROC
├── run_all_experiments.py   # End-to-end experimental suite
├── generate_figures.py      # Publication figure generation
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

Tested with Python 3.10.9, NumPy 1.23.5, and PyTorch 2.0.1 (CUDA 11.8 on NVIDIA GeForce RTX 4080).

```bash
pip install -r requirements.txt
```

## Dataset Preparation

Raw datasets and cached features are excluded from this repository. Place downloaded datasets under a top-level `data/` directory as follows:

1. **UCI Multiple Features (MFeat)** ($K=10$, $N=2{,}000$)
   - Download from the UCI Machine Learning Repository: <https://archive.ics.uci.edu/dataset/72/multiple+features>
   - Extract the feature files (`mfeat-fac`, `mfeat-fou`, `mfeat-kar`, `mfeat-mor`, `mfeat-pix`, `mfeat-zer`) into:
     ```text
     data/mfeat/
     ```

2. **UCI Human Activity Recognition Using Smartphones (HAR)** ($K=6$, $N=10{,}299$)
   - Download from the UCI Machine Learning Repository: <https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones>
   - Extract the archive so that `features.txt`, `train/`, and `test/` reside in:
     ```text
     data/UCI HAR Dataset/
     ```

3. **Fashion-MNIST** ($K=10$) and **CIFAR-10** ($K=10$)
   - Automatically downloaded via `torchvision.datasets` on first run into `data/fmnist/` and `data/cifar10/`.
   - Frozen ImageNet-1K pretrained ResNet-50 (source) and MobileNetV3-Large (target) features are extracted automatically on first run and cached under `data/cache/`.

## Running Experiments

```bash
# Run the full experimental suite (outputs saved under results/)
python run_all_experiments.py

# Generate all experimental figures from saved results
python generate_figures.py
```

## License & Status

This manuscript is currently under peer review at *Expert Systems with Applications*. Please see [LICENSE](LICENSE) for usage terms during peer review. Upon formal acceptance, the codebase will be released under the MIT License.
