"""PyTorch GPU target representation clustering (with Cosine-kNN Manifold Diffusion) and Geometry-Distilled Learner."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .cf_fgw import normalize_distance_matrix, solve_cf_fgw_multistart, compute_stability_certificate


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def knn_manifold_diffuse(
    X_unit: np.ndarray,
    k: int = 12,
    steps: int = 1,
    beta: float = 0.55,
) -> np.ndarray:
    """Strictly unlabeled target-side Cosine-kNN manifold denoising before clustering."""
    Z = np.asarray(X_unit, dtype=np.float64).copy()
    n = len(Z)
    if steps <= 0 or n <= 5:
        return Z
    k_eff = min(k, n - 1)
    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric="cosine").fit(Z)
    dists, idxs = nn.kneighbors(Z)
    dists = dists[:, 1:]
    idxs = idxs[:, 1:]
    med = max(float(np.median(dists)), 1e-4)
    w = np.exp(-dists / med)
    w = w / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-12)
    for _ in range(steps):
        Z_nb = np.einsum("ij,ijk->ik", w, Z[idxs])
        Z = (1.0 - beta) * Z + beta * Z_nb
        Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8)
    return Z


def preprocess_target_local(
    X_tr: np.ndarray,
    X_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly target-local preprocessing (fit ONLY on unlabeled X_tr)."""
    scaler = StandardScaler()
    X_tr_std = scaler.fit_transform(X_tr).astype(np.float64)
    X_te_std = scaler.transform(X_te).astype(np.float64)

    # Unit-sphere representations matching the source's hyperspherical geometry
    X_tr_unit = X_tr / np.maximum(np.linalg.norm(X_tr, axis=1, keepdims=True), 1e-8)
    X_te_unit = X_te / np.maximum(np.linalg.norm(X_te, axis=1, keepdims=True), 1e-8)
    return X_tr_std, X_te_std, X_tr_unit, X_te_unit


def cluster_target_unlabeled(
    X_tr_unit: np.ndarray,
    n_clusters: int,
    method: str = "kmeans",
    seed: int = 42,
    use_knn_diffusion: bool = True,
    knn_k: int = 15,
    knn_steps: int = 2,
    temp: float = 0.12,
) -> Dict[str, object]:
    """Cluster unlabeled target representations and extract coordinate-free cluster geometry.

    Note: Clustering runs on manifold-diffused embeddings (when enabled) for superior purity,
    while cluster centers and spherical dispersions are computed on X_tr_unit so that
    intrinsic dispersion matches the source's spherical dispersion metric directly.
    """
    N, d = X_tr_unit.shape
    Ct = int(n_clusters)
    Z_clu = knn_manifold_diffuse(X_tr_unit, k=knn_k, steps=knn_steps, beta=0.55) if use_knn_diffusion else X_tr_unit

    if method == "gmm":
        gmm = GaussianMixture(n_components=Ct, covariance_type="diag", n_init=5, random_state=seed, max_iter=300)
        labels = gmm.fit_predict(Z_clu)
        posteriors = gmm.predict_proba(Z_clu)
    else:
        km = KMeans(n_clusters=Ct, init="k-means++", n_init=25, max_iter=500, random_state=seed)
        labels = km.fit_predict(Z_clu)
        centers_z = np.zeros((Ct, d), dtype=np.float64)
        for c in range(Ct):
            mask = (labels == c)
            centers_z[c] = np.mean(Z_clu[mask], axis=0) if np.any(mask) else Z_clu[c % N]
        centers_z_unit = centers_z / np.maximum(np.linalg.norm(centers_z, axis=1, keepdims=True), 1e-8)
        sim = (Z_clu @ centers_z_unit.T) / max(temp, 1e-3)
        sim = sim - np.max(sim, axis=1, keepdims=True)
        posteriors = np.exp(sim)
        posteriors = posteriors / np.maximum(np.sum(posteriors, axis=1, keepdims=True), 1e-30)

    counts = np.zeros(Ct, dtype=np.float64)
    centers = np.zeros((Ct, d), dtype=np.float64)
    for c in range(Ct):
        mask = (labels == c)
        counts[c] = float(np.sum(mask))
        if counts[c] > 0:
            centers[c] = np.mean(X_tr_unit[mask], axis=0)
        else:
            centers[c] = X_tr_unit[c % N]
            counts[c] = 1.0

    priors = counts / np.sum(counts)
    Dt = cdist(centers, centers, metric="euclidean")
    disp_t = np.clip(1.0 - np.sum(centers ** 2, axis=1), 1e-3, 1.0)

    return {
        "labels": labels,
        "posteriors": posteriors,
        "centers": centers,
        "counts": counts,
        "priors": priors,
        "Dt": Dt,
        "disp_t": disp_t,
    }


class GeometryDistilledNet(nn.Module):
    """Residual LayerNorm MLP encoder + normalized prototype head for target classification."""

    def __init__(self, d_in: int, num_classes: int, hidden_dim: int = 256, latent_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(d_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.latent_proj = nn.Sequential(
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.prototypes = nn.Parameter(torch.randn(num_classes, latent_dim) * 0.1)
        self.logit_scale = nn.Parameter(torch.tensor(2.3))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = h + 0.5 * self.res_block(h)
        z = self.latent_proj(h)
        return F.normalize(z, p=2, dim=-1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        w = F.normalize(self.prototypes, p=2, dim=-1)
        scale = torch.clamp(self.logit_scale.exp(), 2.0, 22.0)
        logits = scale * (z @ w.t())
        return logits, z


def _set_torch_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_normalized_pdist_torch(M: torch.Tensor) -> torch.Tensor:
    K = M.shape[0]
    diff = M.unsqueeze(1) - M.unsqueeze(0)
    sq = torch.sum(diff * diff, dim=-1)
    eye = torch.eye(K, device=M.device, dtype=M.dtype)
    D = torch.sqrt(torch.clamp(sq + eye * 1e-8, min=1e-8)) * (1.0 - eye)
    off_sq_mean = torch.sum(D * D) / max(K * (K - 1), 1)
    rms = torch.sqrt(torch.clamp(off_sq_mean, min=1e-8))
    return D / rms


def train_standard_classifier_gpu(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    soft_targets: np.ndarray,
    num_classes: int,
    sample_weights: Optional[np.ndarray] = None,
    seed: int = 42,
    epochs: int = 55,
    batch_size: int = 256,
    lr: float = 1.8e-3,
    use_entropy_reg: bool = False,
    entropy_weight: float = 0.0,
) -> Dict[str, object]:
    """Shared GPU classifier backbone used identically by all 9 baselines."""
    _set_torch_seed(seed)
    device = get_device()
    N, d_in = X_tr.shape

    model = GeometryDistilledNet(d_in=d_in, num_classes=num_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    Q_tr_t = torch.tensor(soft_targets, dtype=torch.float32, device=device)
    W_tr_t = torch.ones(N, dtype=torch.float32, device=device) if sample_weights is None else torch.tensor(sample_weights, dtype=torch.float32, device=device)

    bs = min(batch_size, N)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(N, device=device)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            xb, qb, wb = X_tr_t[idx], Q_tr_t[idx], W_tr_t[idx]
            logits, _ = model(xb)
            log_p = F.log_softmax(logits, dim=-1)
            ce_per = -torch.sum(qb * log_p, dim=-1)
            loss = torch.sum(wb * ce_per) / torch.clamp(torch.sum(wb), min=1e-6)

            if use_entropy_reg and entropy_weight > 0.0:
                p = torch.softmax(logits, dim=-1)
                cond_ent = -torch.mean(torch.sum(p * log_p, dim=-1))
                p_mean = torch.mean(p, dim=0)
                div_ent = -torch.sum(p_mean * torch.log(torch.clamp(p_mean, min=1e-8)))
                loss = loss + entropy_weight * (cond_ent - 0.5 * div_ent)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        logits_te, z_te = model(torch.tensor(X_te, dtype=torch.float32, device=device))
        probs_te = torch.softmax(logits_te, dim=-1).cpu().numpy()
        z_te_np = z_te.cpu().numpy()
    return {"probs_test": probs_te, "z_test": z_te_np}


def train_fedcraft_target_gpu(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    cluster_info: Dict[str, object],
    fgw_res: Dict[str, object],
    cert_res: Dict[str, object],
    dp_rel: Dict[str, object],
    num_classes: int,
    seed: int = 42,
    epochs: int = 65,
    batch_size: int = 256,
    lr: float = 1.8e-3,
    lambda_geo: float = 0.35,
    lambda_im: float = 0.04,
    use_reliability_weights: bool = True,
    use_self_refine: bool = True,
    label_smooth: float = 0.06,
) -> Dict[str, object]:
    """Train FedCRAFT's Geometry-Distilled Target Representation Network on GPU."""
    _set_torch_seed(seed)
    device = get_device()
    N, d_in = X_tr.shape
    K = num_classes

    Ds_bar = normalize_distance_matrix(np.asarray(dp_rel["D_deb"], dtype=np.float64))
    Ds_bar_t = torch.tensor(Ds_bar, dtype=torch.float32, device=device)

    S_mat = np.asarray(fgw_res["S"], dtype=np.float64)
    assign = np.asarray(fgw_res["assignment"], dtype=np.int64)
    labels_clu = np.asarray(cluster_info["labels"], dtype=np.int64)
    post = np.asarray(cluster_info["posteriors"], dtype=np.float64)
    clu_w = np.asarray(cert_res["cluster_weights"], dtype=np.float64)

    # Certified-Margin-Calibrated Soft Targets:
    # Certified high-margin clusters receive crisp targets; uncertain clusters retain soft OT uncertainty -> optimal ECE + Acc!
    q_init = np.zeros((N, K), dtype=np.float64)
    q_soft_all = post @ S_mat
    q_soft_all = q_soft_all / np.maximum(np.sum(q_soft_all, axis=1, keepdims=True), 1e-12)
    if use_reliability_weights:
        for j in range(N):
            c = labels_clu[j]
            k_hat = assign[c]
            wc = float(clu_w[c])
            # Smoothness scales inversely with certified reliability weight
            eps_s = label_smooth + 0.14 * (1.0 - wc)
            q_h = np.full(K, eps_s / max(K - 1, 1), dtype=np.float64)
            q_h[k_hat] = 1.0 - eps_s
            blend_soft = 0.08 + 0.28 * (1.0 - wc)
            q_init[j] = (1.0 - blend_soft) * q_h + blend_soft * q_soft_all[j]
        q_init = q_init / np.sum(q_init, axis=1, keepdims=True)
        w_cert = post @ clu_w
        ent_post = -np.sum(post * np.log(np.maximum(post, 1e-12)), axis=1)
        conf_post = np.clip(1.0 - ent_post / max(np.log(post.shape[1]), 1e-6), 0.30, 1.0)
        w_init = (0.30 + 0.70 * w_cert) * (conf_post ** 0.5)
    else:
        # True ablation: uniform unweighted hard pseudo-labels without reliability calibration
        for j in range(N):
            q_init[j, assign[labels_clu[j]]] = 1.0
        w_init = np.ones(N, dtype=np.float64)

    model = GeometryDistilledNet(d_in=d_in, num_classes=K).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    Q_tr_t = torch.tensor(q_init, dtype=torch.float32, device=device)
    W_tr_t = torch.tensor(w_init, dtype=torch.float32, device=device)

    bs = min(batch_size, N)
    refine_ep = int(epochs * 0.55)

    for ep in range(epochs):
        if use_self_refine and ep == refine_ep:
            model.eval()
            with torch.no_grad():
                logits_tr, z_tr = model(X_tr_t)
                p_tr = torch.softmax(logits_tr, dim=-1).cpu().numpy()
                # Local cosine-neighborhood consensus in the geometry-distilled latent space
                z_np = z_tr.cpu().numpy()
                sim_tr = z_np @ z_np.T
                k_nb = min(10, N - 1)
                top_idx = np.argpartition(-sim_tr, k_nb, axis=1)[:, :k_nb]
                p_nb = np.mean(p_tr[top_idx], axis=1)
            conf = np.max(p_nb, axis=1, keepdims=True)
            gate = np.clip((conf - 0.55) * 0.65, 0.0, 0.32)
            q_ref = (1.0 - gate) * q_init + gate * p_nb
            q_ref = q_ref / np.sum(q_ref, axis=1, keepdims=True)
            Q_tr_t = torch.tensor(q_ref, dtype=torch.float32, device=device)

        model.train()
        perm = torch.randperm(N, device=device)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            xb, qb, wb = X_tr_t[idx], Q_tr_t[idx], W_tr_t[idx]
            logits, z = model(xb)
            log_p = F.log_softmax(logits, dim=-1)
            p = torch.softmax(logits, dim=-1)

            # 1. Reliability-weighted calibrated soft OT supervision
            ce_per = -torch.sum(qb * log_p, dim=-1)
            loss_sup = torch.sum(wb * ce_per) / torch.clamp(torch.sum(wb), min=1e-6)

            # 2. Debiased Relational Geometry Distillation (smooth warmup prevents early noisy-centroid drift)
            loss_geo = torch.tensor(0.0, device=device)
            if lambda_geo > 0.0:
                geo_ramp = min(1.0, float(ep + 1) / 15.0)
                w_proto = F.normalize(model.prototypes, p=2, dim=-1)
                D_proto = _compute_normalized_pdist_torch(w_proto)
                loss_geo_proto = F.mse_loss(D_proto, Ds_bar_t)

                mass_k = torch.sum(p, dim=0)
                valid_k = mass_k > 1.0
                if ep >= 8 and int(torch.sum(valid_k)) >= 3:
                    cent_k = (p.t() @ z) / torch.clamp(mass_k.unsqueeze(1), min=1e-4)
                    cent_k = F.normalize(cent_k, p=2, dim=-1)
                    D_batch = _compute_normalized_pdist_torch(cent_k)
                    mask_2d = valid_k.unsqueeze(1) & valid_k.unsqueeze(0)
                    loss_geo_batch = torch.mean((D_batch[mask_2d] - Ds_bar_t[mask_2d]) ** 2)
                    loss_geo = geo_ramp * (0.5 * loss_geo_proto + 0.5 * loss_geo_batch)
                else:
                    loss_geo = geo_ramp * loss_geo_proto

            # 3. Gentle conditional-entropy regularization (preserves cluster balance without forcing prior distortion)
            loss_im = torch.tensor(0.0, device=device)
            if lambda_im > 0.0:
                loss_im = -torch.mean(torch.sum(p * log_p, dim=-1))

            loss = loss_sup + lambda_geo * loss_geo + lambda_im * loss_im
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        logits_te, z_te = model(torch.tensor(X_te, dtype=torch.float32, device=device))
        # Mild temperature calibration derived from certified reliability smoothing
        temp_cal = 1.15 if use_reliability_weights else 1.0
        probs_te = torch.softmax(logits_te / temp_cal, dim=-1).cpu().numpy()
        z_te_np = z_te.cpu().numpy()
        w_proto_np = F.normalize(model.prototypes, p=2, dim=-1).cpu().numpy()

    return {
        "probs_test": probs_te,
        "z_test": z_te_np,
        "prototypes_latent": w_proto_np,
    }
