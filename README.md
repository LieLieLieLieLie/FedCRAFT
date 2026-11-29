# FedCRAFT

Official implementation of **FedCRAFT** (*Federated Coordinate-Free Relational Alignment via Fused Transport*) for the manuscript:

> **Debiased Coordinate-Free Fused Optimal Transport for Source-Record-Private Feature-Disjoint Federated Transfer**  
> *Manuscript currently under peer review at Expert Systems with Applications (Elsevier).*

## Overview

FedCRAFT enables single-round, source-record-level $(\varepsilon, \delta)$-differentially private knowledge transfer across completely feature-disjoint institutional silos ($d_s \neq d_t$, zero shared coordinates, no raw records, no gradients, and no source model exchange). Its four-stage pipeline integrates:

1. **Stage 1 — Record-Local Exact GDP Release & Heteroscedastic Metric Debiasing** (`fedcraft/dp_release.py`): record-local unit-sphere normalization ($C=1$), exact Gaussian Differential Privacy (GDP) composition over private class counts and spherical sums, analytic heteroscedastic bias subtraction, and Weyl-truncated Euclidean Distance Matrix (EDM) cone projection.
2. **Stage 2 — Target Manifold Diffusion & Coordinate-Free FGW Alignment** (`fedcraft/cf_fgw.py`): target-local cosine-$k$NN manifold diffusion, intrinsic spherical dispersion invariants, active geometric trilateration anchors, and multi-start noise-regularized entropic CF-FGW transport for both square ($C_t = K$) and semi-relaxed rectangular ($C_t \neq K$) regimes.
3. **Stage 3 — Perturbation-Stability Analysis & Operational Selective Gate** (`fedcraft/cf_fgw.py`): closed-form quadratic-swap energy gap evaluation matching the full square CF-FGW objective, rectangular conditional Sinkhorn stability, a release-computable strict Theorem 3 certificate evaluator (`compute_strict_theorem3_certificate` including spectral-truncation propagation $\Delta_{\mathrm{spec}}^{\mathrm{pub}}$ and exact Fenchel primal–dual Sinkhorn gap), and a fixed median-scaled empirical operational gate (`compute_stability_certificate`) for selective abstention.
4. **Stage 4 — Geometry-Distilled Target Representation Learner** (`fedcraft/target_learner.py`): GPU-accelerated residual LayerNorm encoder with reliability-weighted soft supervision and continuous debiased relational geometry distillation.

## Repository Structure

```text
.
├── fedcraft/
│   ├── __init__.py
│   ├── dp_release.py        # Stage 1: exact GDP release, debiasing, Weyl EDM cone
│   ├── cf_fgw.py            # Stages 2-3: CF-FGW alignment, strict Theorem 3 & operational gate
│   ├── target_learner.py    # Stage 4: target clustering & geometry-distilled neural learner
│   ├── baselines.py         # Nine single-round cross-space OT baselines
│   ├── datasets.py          # Feature-disjoint benchmark loaders & synthetic stress test
│   └── metrics.py           # Accuracy, Macro-F1, Macro-AUC, ECE, Brier, AURC, Sel-AUROC
├── run_all_experiments.py   # Core 10-seed, 5-split, ablation, and sweep suite
├── run_extended_audits.py   # Extended audits: single-medoid, noisy expert, strict Theorem 3, matched-epoch control, timing, Fig. 3 showcase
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
# 1. Core experimental suite (main 10-seed, 5-split, ablations, sweeps, synthetic benchmark)
python run_all_experiments.py

# 2. Extended audits (single-medoid baselines, noisy expert, strict Theorem 3 & rectangular
#    Fenchel primal-dual residual audit, matched-draw 55 vs. 60 epoch control, runtime, Fig. 3 data)
python run_extended_audits.py --all

# Individual extended audit subcommands are also supported, e.g.:
python run_extended_audits.py --strict-and-rect --refresh-fig3 --matched-epoch-control
python run_extended_audits.py --table4-single-medoid --table5-five-splits --table5-rect-medoid
python run_extended_audits.py --table6-gate-bootstrap --table7-noisy-medoid --baseline-sensitivity --timing-benchmark

# 3. Generate all publication figures from saved results
python generate_figures.py
```

## License & Status

This manuscript is currently under peer review at *Expert Systems with Applications*. Please see [LICENSE](LICENSE) for usage terms during peer review. Upon formal acceptance, the codebase will be released under the MIT License.
