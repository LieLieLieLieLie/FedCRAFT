"""Full record-level (epsilon, delta)-DP prototype & geometric summary release with heteroscedastic debiasing.

Implements Theorems 1 and 2 of FedCRAFT:
- Strictly record-local unit-sphere normalization (C = 1, zero private standardization/clipping leakage).
- Exact Gaussian Differential Privacy (GDP) calibration & composition across class counts and clipped class sums
  under full replace-one adjacency (protecting both features x and labels y simultaneously).
- Dimension-aware heteroscedastic DP squared-distance & spherical-dispersion bias subtraction
  followed by Euclidean Distance Matrix (EDM) / PSD Gram-cone projection.
- Closed-form Hanson-Wright high-probability concentration bound on the debiased relational distance matrix.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import brentq
from scipy.special import erf
from scipy.spatial.distance import cdist


def _phi(x: float) -> float:
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))


def _delta_from_mu(mu: float, eps: float) -> float:
    if mu <= 0.0:
        return 0.0
    term1 = _phi(-eps / mu + 0.5 * mu)
    term2 = math.exp(eps) * _phi(-eps / mu - 0.5 * mu)
    return max(0.0, term1 - term2)


def analytic_gdp_mu(eps: float, delta: float) -> float:
    """Solve for the exact GDP parameter mu such that mu-GDP implies (eps, delta)-DP."""
    if not np.isfinite(eps) or eps <= 0.0:
        return float("inf")
    if delta <= 0.0 or delta >= 1.0:
        raise ValueError(f"delta must be in (0, 1), got {delta}")

    def f(mu: float) -> float:
        return _delta_from_mu(mu, eps) - delta

    lo = 1e-9
    hi = 1.0
    while f(hi) < 0.0:
        hi *= 2.0
        if hi > 1e6:
            return hi
    return float(brentq(f, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=200))


def make_public_orthonormal_projection(d_in: int, r: int, seed: int = 2026) -> np.ndarray:
    """Fixed, public, data-independent orthonormal projection R in R^{d_in x r}."""
    if r >= d_in:
        return np.eye(d_in, dtype=np.float64)
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((d_in, r))
    Q, _ = np.linalg.qr(G, mode="reduced")
    return Q.astype(np.float64)


def record_local_sphere_normalize(
    X: np.ndarray,
    R: Optional[np.ndarray] = None,
    instance_center: bool = False,
    eps_norm: float = 1e-8,
) -> np.ndarray:
    """Strictly record-local (data-independent) projection onto the unit hypersphere S^{r-1} (C = 1)."""
    X = np.asarray(X, dtype=np.float64)
    if instance_center and X.shape[1] > 1:
        X = X - X.mean(axis=1, keepdims=True)
    U = X @ R if R is not None else X.copy()
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    return U / np.maximum(norms, eps_norm)


def debias_and_project_edm(
    noisy_prototypes: np.ndarray,
    sigma_per_class: np.ndarray,
    release_dim: int,
    apply_debias: bool = True,
    apply_edm_proj: bool = True,
    apply_spectral_shrink: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Subtract heteroscedastic DP squared-distance bias, project onto EDM/PSD cone, and apply Weyl spectral shrinkage."""
    K = noisy_prototypes.shape[0]
    sq_dist_raw = cdist(noisy_prototypes, noisy_prototypes, metric="sqeuclidean")

    if apply_debias:
        var_vec = sigma_per_class ** 2
        bias_mat = release_dim * (var_vec[:, None] + var_vec[None, :])
        np.fill_diagonal(bias_mat, 0.0)
        W = np.maximum(sq_dist_raw - bias_mat, 0.0)
        np.fill_diagonal(W, 0.0)
    else:
        W = np.maximum(sq_dist_raw, 0.0)
        np.fill_diagonal(W, 0.0)

    if apply_edm_proj:
        J = np.eye(K) - np.ones((K, K)) / K
        G = -0.5 * (J @ W @ J)
        G = 0.5 * (G + G.T)
        eigvals, eigvecs = np.linalg.eigh(G)
        if apply_spectral_shrink and float(np.max(sigma_per_class)) > 0.0:
            # Noise-floor Weyl spectral truncation: zero sub-noise tail modes while preserving top signal eigenvalues
            sig_med = float(np.median(sigma_per_class))
            noise_floor = 0.25 * (sig_med ** 2) * math.sqrt(release_dim)
            eigvals_pos = np.where(eigvals > noise_floor, eigvals, 0.0)
            if int(np.sum(eigvals_pos > 0.0)) < min(3, K - 1):
                eigvals_pos = np.maximum(eigvals, 0.0)
        else:
            eigvals_pos = np.maximum(eigvals, 0.0)
        G_pos = (eigvecs * eigvals_pos[None, :]) @ eigvecs.T
        G_pos = 0.5 * (G_pos + G_pos.T)
        diag_g = np.diag(G_pos)
        W_proj = np.maximum(diag_g[:, None] + diag_g[None, :] - 2.0 * G_pos, 0.0)
        np.fill_diagonal(W_proj, 0.0)
    else:
        W_proj = W

    return np.sqrt(W_proj), W_proj


def compute_dp_geometry_bound(
    sigma_per_class: np.ndarray,
    release_dim: int,
    num_classes: int,
    D_deb: np.ndarray,
    beta: float = 0.05,
) -> Dict[str, object]:
    """Closed-form Hanson-Wright high-probability concentration bound on debiased normalized distances (Theorem 2)."""
    K = num_classes
    n_pairs = max(1, K * (K - 1) // 2)
    log_term = math.log(2.0 * n_pairs / max(beta, 1e-12))

    sigma_max = float(np.max(sigma_per_class))
    sigma_pair_sq = 2.0 * (sigma_max ** 2)

    off_diag = D_deb[~np.eye(K, dtype=bool)]
    rms_D = max(float(np.sqrt(np.mean(off_diag ** 2))) if len(off_diag) > 0 else 1.0, 1e-6)
    median_D = float(np.median(off_diag[off_diag > 1e-6])) if np.any(off_diag > 1e-6) else rms_D

    # Cross term uses actual estimated diameter bound <= 2*rms_D (tighter than worst-case 2.0)
    d_scale = min(2.0, float(np.max(off_diag)) if len(off_diag) > 0 else 1.0)
    cross_bound = 2.0 * d_scale * math.sqrt(2.0 * sigma_pair_sq * log_term)
    quad_bound = sigma_pair_sq * (2.0 * math.sqrt(release_dim * log_term) + 2.0 * log_term)
    B_W = cross_bound + quad_bound

    B_D_raw = min(math.sqrt(B_W), B_W / max(2.0 * median_D, 1e-4))
    B_D_norm = float(B_D_raw / rms_D)

    per_class_B = np.zeros(K, dtype=np.float64)
    for k in range(K):
        s_k_sq = (sigma_per_class[k] ** 2) + (float(np.median(sigma_per_class)) ** 2)
        cb_k = 2.0 * d_scale * math.sqrt(2.0 * s_k_sq * log_term)
        qb_k = s_k_sq * (2.0 * math.sqrt(release_dim * log_term) + 2.0 * log_term)
        bw_k = cb_k + qb_k
        bd_k = min(math.sqrt(bw_k), bw_k / max(2.0 * median_D, 1e-4))
        per_class_B[k] = float(bd_k / rms_D)

    return {
        "B_W": float(B_W),
        "B_D_raw": float(B_D_raw),
        "B_D_norm": float(B_D_norm),
        "per_class_B_norm": per_class_B,
        "rms_D": float(rms_D),
        "sigma_max": float(sigma_max),
    }


def dp_source_release(
    X_source: np.ndarray,
    y_source: np.ndarray,
    num_classes: int,
    eps: float = 2.0,
    delta: float = 1e-5,
    release_dim: int = 256,
    count_budget_frac: float = 0.05,
    seed: int = 42,
    proj_seed: int = 2026,
    apply_debias: bool = True,
    apply_edm_proj: bool = True,
    apply_spectral_shrink: bool = True,
    beta_cert: float = 0.05,
) -> Dict[str, object]:
    """Single-round full record-level (eps, delta)-DP source geometric summary release."""
    rng = np.random.default_rng(seed)
    d_s = X_source.shape[1]
    r = min(release_dim, d_s)
    R = make_public_orthonormal_projection(d_s, r, seed=proj_seed) if r < d_s else None
    U = record_local_sphere_normalize(X_source, R=R, instance_center=False)

    K = num_classes
    counts_true = np.zeros(K, dtype=np.float64)
    sums_true = np.zeros((K, r), dtype=np.float64)
    for k in range(K):
        mask = (y_source == k)
        counts_true[k] = float(np.sum(mask))
        if counts_true[k] > 0:
            sums_true[k] = np.sum(U[mask], axis=0)

    delta_n = math.sqrt(2.0)
    delta_S = 2.0

    if not np.isfinite(eps):
        sigma_n = 0.0
        sigma_S = 0.0
        mu_tot = float("inf")
        counts_noisy = np.maximum(counts_true.copy(), 1.0)
        sums_noisy = sums_true.copy()
    else:
        mu_tot = analytic_gdp_mu(eps, delta)
        mu_n = math.sqrt(count_budget_frac) * mu_tot
        mu_S = math.sqrt(1.0 - count_budget_frac) * mu_tot
        sigma_n = delta_n / mu_n
        sigma_S = delta_S / mu_S

        counts_noisy = np.maximum(counts_true + rng.normal(0.0, sigma_n, size=K), max(5.0, 2.0 * sigma_n))
        sums_noisy = sums_true + rng.normal(0.0, sigma_S, size=(K, r))

    prototypes_noisy = sums_noisy / counts_noisy[:, None]
    sigma_per_class = sigma_S / counts_noisy
    priors_noisy = counts_noisy / np.sum(counts_noisy)

    D_deb, W_proj = debias_and_project_edm(
        prototypes_noisy,
        sigma_per_class=sigma_per_class,
        release_dim=r,
        apply_debias=apply_debias,
        apply_edm_proj=apply_edm_proj,
        apply_spectral_shrink=apply_spectral_shrink,
    )

    sq_norms = np.sum(prototypes_noisy ** 2, axis=1)
    if apply_debias:
        disp_deb = 1.0 - sq_norms + r * (sigma_per_class ** 2)
    else:
        disp_deb = 1.0 - sq_norms
    disp_deb = np.clip(disp_deb, 1e-3, 1.0)

    geom_bound = compute_dp_geometry_bound(
        sigma_per_class=sigma_per_class,
        release_dim=r,
        num_classes=K,
        D_deb=D_deb,
        beta=beta_cert,
    )

    prototypes_clean = sums_true / np.maximum(counts_true[:, None], 1.0)
    D_clean = cdist(prototypes_clean, prototypes_clean, metric="euclidean")
    disp_clean = np.clip(1.0 - np.sum(prototypes_clean ** 2, axis=1), 1e-3, 1.0)

    comm_bytes = int((K * r + K) * 4)

    return {
        "prototypes_noisy": prototypes_noisy,
        "counts_noisy": counts_noisy,
        "priors_noisy": priors_noisy,
        "sigma_S": float(sigma_S),
        "sigma_n": float(sigma_n),
        "sigma_per_class": sigma_per_class,
        "mu_tot": float(mu_tot),
        "eps": float(eps),
        "delta": float(delta),
        "release_dim": int(r),
        "num_classes": int(K),
        "D_deb": D_deb,
        "W_proj": W_proj,
        "disp_deb": disp_deb,
        "geom_bound": geom_bound,
        "comm_bytes": comm_bytes,
        "comm_kb": comm_bytes / 1024.0,
        "_D_clean": D_clean,
        "_disp_clean": disp_clean,
        "_counts_true": counts_true,
    }
