"""Real-world genuinely feature-disjoint benchmarks and tunable synthetic near-symmetry stress test.

Benchmarks (ALL strictly feature-disjoint, d_s != d_t, zero shared coordinates, disjoint cohorts):
1. MFeat (UCI Multiple Features, K=10, 6 disjoint descriptor families, includes 15x16 digit images).
2. HAR (UCI Human Activity Recognition, K=6, physically disjoint wearable IMU sensors:
   3-axis Gyroscope d_s=213 -> 3-axis Accelerometer d_t=345, disjoint human subjects).
3. FMNIST-CrossArch (Fashion-MNIST, K=10, disjoint image cohorts: ResNet-50 d_s=2048 -> MobileNetV3-L d_t=960).
4. CIFAR10-CrossArch (CIFAR-10, K=10, disjoint image cohorts: ResNet-50 d_s=2048 -> MobileNetV3-L d_t=960).
5. Synthetic Near-Symmetry Stress Test (tunable symmetry rho_sym in [0, 1], K in {4, 8, 12}, d_s != d_t).
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.models as tv_models
import torchvision.transforms as T
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Subset


DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CACHE_ROOT = os.path.join(DATA_ROOT, "cache")


def load_mfeat(
    source_view: str = "kar",
    target_view: str = "pix",
    split_seed: int = 2026,
    imbalance_ratio: Optional[float] = None,
) -> Dict[str, object]:
    """Load UCI Multiple Features (K=10 digits, N=2000) with disjoint source/target cohorts."""
    mfeat_dir = os.path.join(DATA_ROOT, "mfeat")
    Xs_all = np.loadtxt(os.path.join(mfeat_dir, f"mfeat-{source_view}"), dtype=np.float64)
    Xt_all = np.loadtxt(os.path.join(mfeat_dir, f"mfeat-{target_view}"), dtype=np.float64)
    Xpix_all = np.loadtxt(os.path.join(mfeat_dir, "mfeat-pix"), dtype=np.float64)
    y_all = np.repeat(np.arange(10, dtype=np.int64), 200)

    # Disjoint 50/50 institutional cohort split
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=split_seed)
    src_idx, tgt_idx = next(sss1.split(Xs_all, y_all))

    # Optional controlled source class-prior imbalance (to stress-test heteroscedastic DP debiasing)
    if imbalance_ratio is not None and 0.0 < imbalance_ratio < 1.0:
        rng = np.random.default_rng(split_seed + 99)
        keep_src = []
        ratios = np.geomspace(1.0, imbalance_ratio, 10)
        for k in range(10):
            k_idx = src_idx[y_all[src_idx] == k]
            n_keep = max(18, int(round(len(k_idx) * ratios[k])))
            keep_src.append(rng.choice(k_idx, size=n_keep, replace=False))
        src_idx = np.concatenate(keep_src)

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=split_seed + 1)
    t_tr_rel, t_te_rel = next(sss2.split(Xt_all[tgt_idx], y_all[tgt_idx]))
    t_tr_idx = tgt_idx[t_tr_rel]
    t_te_idx = tgt_idx[t_te_rel]

    return {
        "name": f"MFeat-{source_view}->{target_view}",
        "X_source": Xs_all[src_idx],
        "y_source": y_all[src_idx],
        "X_target_train": Xt_all[t_tr_idx],
        "y_target_train": y_all[t_tr_idx],
        "X_target_test": Xt_all[t_te_idx],
        "y_target_test": y_all[t_te_idx],
        "num_classes": 10,
        "class_names": [str(i) for i in range(10)],
        "test_images": Xpix_all[t_te_idx].reshape(-1, 15, 16),
        "train_images": Xpix_all[t_tr_idx].reshape(-1, 15, 16),
        "d_s": int(Xs_all.shape[1]),
        "d_t": int(Xt_all.shape[1]),
    }


def load_har(split_seed: int = 2026, direction: str = "gyro->acc") -> Dict[str, object]:
    """Load UCI HAR (K=6 activities, N=10299) with physically disjoint IMU sensors & human subjects."""
    har_dir = os.path.join(DATA_ROOT, "UCI HAR Dataset")
    with open(os.path.join(har_dir, "features.txt"), "r", encoding="utf-8") as f:
        feat_names = [line.strip().split()[1] for line in f if line.strip()]

    acc_cols = [i for i, nm in enumerate(feat_names) if ("Acc" in nm) and ("Gyro" not in nm)]
    gyro_cols = [i for i, nm in enumerate(feat_names) if ("Gyro" in nm) and ("Acc" not in nm)]

    X_tr = np.loadtxt(os.path.join(har_dir, "train", "X_train.txt"), dtype=np.float64)
    y_tr = np.loadtxt(os.path.join(har_dir, "train", "y_train.txt"), dtype=np.int64) - 1
    s_tr = np.loadtxt(os.path.join(har_dir, "train", "subject_train.txt"), dtype=np.int64)

    X_te = np.loadtxt(os.path.join(har_dir, "test", "X_test.txt"), dtype=np.float64)
    y_te = np.loadtxt(os.path.join(har_dir, "test", "y_test.txt"), dtype=np.int64) - 1
    s_te = np.loadtxt(os.path.join(har_dir, "test", "subject_test.txt"), dtype=np.int64)

    X_all = np.vstack([X_tr, X_te])
    y_all = np.concatenate([y_tr, y_te])
    s_all = np.concatenate([s_tr, s_te])

    rng = np.random.default_rng(split_seed)
    unique_subjects = np.unique(s_all)
    perm_subj = rng.permutation(unique_subjects)
    src_subj = set(perm_subj[: len(perm_subj) // 2].tolist())
    src_mask = np.array([s in src_subj for s in s_all], dtype=bool)
    tgt_mask = ~src_mask

    if direction == "gyro->acc":
        s_cols, t_cols, label = gyro_cols, acc_cols, "HAR-Gyro->Acc"
    else:
        s_cols, t_cols, label = acc_cols, gyro_cols, "HAR-Acc->Gyro"

    X_source = X_all[src_mask][:, s_cols]
    y_source = y_all[src_mask]
    X_tgt_all = X_all[tgt_mask][:, t_cols]
    y_tgt_all = y_all[tgt_mask]

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=split_seed + 1)
    t_tr_idx, t_te_idx = next(sss.split(X_tgt_all, y_tgt_all))

    return {
        "name": label,
        "X_source": X_source,
        "y_source": y_source,
        "X_target_train": X_tgt_all[t_tr_idx],
        "y_target_train": y_tgt_all[t_tr_idx],
        "X_target_test": X_tgt_all[t_te_idx],
        "y_target_test": y_tgt_all[t_te_idx],
        "num_classes": 6,
        "class_names": ["Walk", "WalkUp", "WalkDown", "Sitting", "Standing", "Laying"],
        "test_images": None,
        "train_images": None,
        "d_s": len(s_cols),
        "d_t": len(t_cols),
    }


def _extract_backbone_features(dataset_name: str, n_per_class: int = 600, device: str = "cuda") -> str:
    os.makedirs(CACHE_ROOT, exist_ok=True)
    cache_path = os.path.join(CACHE_ROOT, f"{dataset_name}_r50_mbv3_n{n_per_class}.npz")
    if os.path.exists(cache_path):
        return cache_path

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    is_cifar = (dataset_name.lower() == "cifar10")

    if is_cifar:
        raw_ds = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=True)
        transform = T.Compose([
            T.Resize((128, 128)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        eval_ds = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False, transform=transform)
        targets = np.array(raw_ds.targets, dtype=np.int64)
        raw_imgs = np.array(raw_ds.data, dtype=np.uint8)
    else:
        raw_ds = torchvision.datasets.FashionMNIST(root=DATA_ROOT, train=True, download=True)
        transform = T.Compose([
            T.Resize((128, 128)),
            T.Grayscale(num_output_channels=3),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        eval_ds = torchvision.datasets.FashionMNIST(root=DATA_ROOT, train=True, download=False, transform=transform)
        targets = raw_ds.targets.numpy().astype(np.int64)
        raw_imgs = raw_ds.data.numpy().astype(np.uint8)

    rng = np.random.default_rng(2026)
    sel_indices = []
    for k in range(10):
        k_idx = np.where(targets == k)[0]
        sel_indices.append(rng.choice(k_idx, size=min(n_per_class, len(k_idx)), replace=False))
    sel_indices = np.concatenate(sel_indices)

    loader = DataLoader(Subset(eval_ds, sel_indices.tolist()), batch_size=128, shuffle=False, num_workers=0)

    r50 = tv_models.resnet50(weights=tv_models.ResNet50_Weights.DEFAULT)
    r50.fc = nn.Identity()
    r50.eval().to(dev)

    mbv3 = tv_models.mobilenet_v3_large(weights=tv_models.MobileNet_V3_Large_Weights.DEFAULT)
    mbv3.classifier = nn.Identity()
    mbv3.eval().to(dev)

    feats_r50, feats_mbv3 = [], []
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(dev, non_blocking=True)
            feats_r50.append(r50(imgs).cpu().numpy().astype(np.float32))
            feats_mbv3.append(mbv3(imgs).cpu().numpy().astype(np.float32))

    np.savez_compressed(
        cache_path,
        X_r50=np.vstack(feats_r50),
        X_mbv3=np.vstack(feats_mbv3),
        y=targets[sel_indices],
        images=raw_imgs[sel_indices],
    )
    return cache_path


def load_vision_crossarch(
    dataset_name: str = "cifar10",
    split_seed: int = 2026,
    n_per_class: int = 600,
    device: str = "cuda",
) -> Dict[str, object]:
    """Load CIFAR10-CrossArch or FMNIST-CrossArch (ResNet-50 d_s=2048 -> MobileNetV3 d_t=960)."""
    cache_path = _extract_backbone_features(dataset_name, n_per_class=n_per_class, device=device)
    data = np.load(cache_path)
    X_r50 = data["X_r50"].astype(np.float64)
    X_mbv3 = data["X_mbv3"].astype(np.float64)
    y_all = data["y"].astype(np.int64)
    imgs_all = data["images"]

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=split_seed)
    src_idx, tgt_idx = next(sss1.split(X_r50, y_all))

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=split_seed + 1)
    t_tr_rel, t_te_rel = next(sss2.split(X_mbv3[tgt_idx], y_all[tgt_idx]))
    t_tr_idx = tgt_idx[t_tr_rel]
    t_te_idx = tgt_idx[t_te_rel]

    if dataset_name.lower() == "cifar10":
        class_names = ["Plane", "Car", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck"]
        label = "CIFAR10-R50->MBv3"
    else:
        class_names = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]
        label = "FMNIST-R50->MBv3"

    return {
        "name": label,
        "X_source": X_r50[src_idx],
        "y_source": y_all[src_idx],
        "X_target_train": X_mbv3[t_tr_idx],
        "y_target_train": y_all[t_tr_idx],
        "X_target_test": X_mbv3[t_te_idx],
        "y_target_test": y_all[t_te_idx],
        "num_classes": 10,
        "class_names": class_names,
        "test_images": imgs_all[t_te_idx],
        "train_images": imgs_all[t_tr_idx],
        "d_s": int(X_r50.shape[1]),
        "d_t": int(X_mbv3.shape[1]),
    }


def generate_synthetic_near_symmetry(
    num_classes: int = 8,
    rho_sym: float = 0.5,
    n_per_class_src: int = 160,
    n_per_class_tgt: int = 160,
    d_s: int = 48,
    d_t: int = 64,
    noise_std: float = 0.18,
    seed: int = 42,
) -> Dict[str, object]:
    """Controlled feature-disjoint benchmark with tunable relational symmetry rho_sym in [0, 1]."""
    rng = np.random.default_rng(seed)
    K = num_classes
    d_lat = max(K + 2, 14)

    # Regular simplex (full S_K permutation symmetry)
    simplex = np.eye(K, d_lat)
    simplex = simplex - simplex.mean(axis=0, keepdims=True)
    simplex = simplex / np.maximum(np.linalg.norm(simplex, axis=1, keepdims=True), 1e-8)

    # Strongly asymmetric hierarchical vertices
    asym = np.zeros((K, d_lat), dtype=np.float64)
    for k in range(K):
        angle = 2.0 * np.pi * ((k / K) ** 1.55)
        radius = 0.55 + 0.90 * (k / max(K - 1, 1))
        asym[k, 0] = radius * np.cos(angle)
        asym[k, 1] = radius * np.sin(angle)
        asym[k, 2] = 0.65 * ((k % 3) - 1.0)
        asym[k, 3 + (k % (d_lat - 3))] = 0.45 + 0.45 * (k / max(K - 1, 1))
    asym = asym - asym.mean(axis=0, keepdims=True)
    asym = asym / np.maximum(np.linalg.norm(asym, axis=1, keepdims=True), 1e-8)

    centers = rho_sym * simplex + (1.0 - rho_sym) * asym
    centers = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)

    spread_asym = noise_std * np.linspace(0.55, 1.55, K)
    spread_sym = np.full(K, noise_std)
    spreads = rho_sym * spread_sym + (1.0 - rho_sym) * spread_asym

    Qs, _ = np.linalg.qr(rng.standard_normal((d_s, d_lat)), mode="reduced")
    Qt, _ = np.linalg.qr(rng.standard_normal((d_t, d_lat)), mode="reduced")

    Xs_list, ys_list = [], []
    Xt_tr_list, yt_tr_list = [], []
    Xt_te_list, yt_te_list = [], []

    for k in range(K):
        z_s = centers[k] + rng.normal(0.0, spreads[k], size=(n_per_class_src, d_lat))
        Xs_list.append(z_s @ Qs.T)
        ys_list.append(np.full(n_per_class_src, k, dtype=np.int64))

        n_tr = int(0.8 * n_per_class_tgt)
        n_te = n_per_class_tgt - n_tr
        z_tr = centers[k] + rng.normal(0.0, spreads[k] * 1.05, size=(n_tr, d_lat))
        z_te = centers[k] + rng.normal(0.0, spreads[k] * 1.05, size=(n_te, d_lat))
        Xt_tr_list.append(np.tanh(1.05 * (z_tr @ Qt.T)))
        yt_tr_list.append(np.full(n_tr, k, dtype=np.int64))
        Xt_te_list.append(np.tanh(1.05 * (z_te @ Qt.T)))
        yt_te_list.append(np.full(n_te, k, dtype=np.int64))

    return {
        "name": f"Synth-K{K}-sym{rho_sym:.2f}",
        "X_source": np.vstack(Xs_list),
        "y_source": np.concatenate(ys_list),
        "X_target_train": np.vstack(Xt_tr_list),
        "y_target_train": np.concatenate(yt_tr_list),
        "X_target_test": np.vstack(Xt_te_list),
        "y_target_test": np.concatenate(yt_te_list),
        "num_classes": K,
        "class_names": [f"C{k}" for k in range(K)],
        "test_images": None,
        "train_images": None,
        "d_s": d_s,
        "d_t": d_t,
    }
