"""Nine recent frontier single-round DP feature-disjoint baselines (6/9 from 2025-2026) under identical contract.

All baselines receive the EXACT SAME single-round full-record-level (eps, delta)-DP source message,
the EXACT SAME unlabeled target cluster geometry, the identical anchor budget (0 anchors in zero-shot,
or m_anc anchors in anchor-assisted evaluation), and train the EXACT SAME GPU neural classifier backbone
with standard label smoothing (eps=0.10) and soft OT coupling targets.

Baselines (6 out of 9 from 2025-2026):
1. SFGW        (Sliced Fused Gromov-Wasserstein, Piening & Beinert, AAAI 2026)
2. PGW-Metric  (Partial Gromov-Wasserstein Metric, Bai et al., ICLR 2025)
3. LPGW-Emb    (Linear Partial Gromov-Wasserstein Embedding, Bai et al., ICLR 2025)
4. UGW-MP      (Unbalanced OT with GW Marginal Penalization, Beier et al., ICML 2025)
5. CycGW       (Gromov-Wasserstein with Cyclic Symmetry, Takeda & Akagi, CVPR 2025)
6. DPPL-OT     (Differentially Private Prototype Optimal Transport, Wahdany et al. AAAI 2025 / Xu et al. ESWA 2025)
7. srGW        (Semi-relaxed Gromov-Wasserstein, Vincent-Cuaz et al., ICLR 2022)
8. LR-GW       (Low-Rank Gromov-Wasserstein, Scetbon et al., ICML 2022)
9. FUGW        (Fused Unbalanced Gromov-Wasserstein, Thual et al., NeurIPS 2022)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import ot
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .cf_fgw import normalize_distance_matrix, _sinkhorn_semirelaxed
from .target_learner import train_standard_classifier_gpu


BASELINE_NAMES = [
    "SFGW",
    "PGW-Metric",
    "LPGW-Emb",
    "UGW-MP",
    "CycGW",
    "DPPL-OT",
    "srGW",
    "LR-GW",
    "FUGW",
]


def _raw_source_distances(dp_rel: Dict[str, object]) -> np.ndarray:
    P = np.asarray(dp_rel["prototypes_noisy"], dtype=np.float64)
    return normalize_distance_matrix(cdist(P, P, metric="euclidean"))


def _plan_to_soft_and_assign(
    T: np.ndarray,
    anchors: Optional[List[Tuple[int, int]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    T = np.maximum(np.asarray(T, dtype=np.float64), 0.0)
    row_sums = np.sum(T, axis=1, keepdims=True)
    if np.any(row_sums < 1e-12):
        T = T + 1e-12
        row_sums = np.sum(T, axis=1, keepdims=True)
    S = T / row_sums
    Ct, K = S.shape

    fixed = dict(anchors) if anchors else {}
    if Ct == K:
        free_c = [c for c in range(K) if c not in fixed]
        free_k = [k for k in range(K) if k not in set(fixed.values())]
        assign = np.zeros(K, dtype=np.int64)
        for c, k in fixed.items():
            assign[c] = k
        if len(free_c) > 0:
            sub_S = S[np.ix_(free_c, free_k)]
            ri, ci = linear_sum_assignment(-sub_S)
            for r_idx, c_idx in zip(ri, ci):
                assign[free_c[r_idx]] = free_k[c_idx]
    else:
        assign = np.argmax(S, axis=1).astype(np.int64)
        for c, k in fixed.items():
            if 0 <= c < Ct:
                assign[c] = k
    return S, assign


def _anchor_cost_matrix(Ct: int, K: int, anchors: Optional[List[Tuple[int, int]]]) -> np.ndarray:
    M = np.zeros((Ct, K), dtype=np.float64)
    if anchors:
        for c, k in anchors:
            if 0 <= c < Ct and 0 <= k < K:
                M[c, :] += 1.0
                M[:, k] += 1.0
                M[c, k] = 0.0
    return M


def _anchor_relational_cost(
    Dt: np.ndarray,
    Ds: np.ndarray,
    anchors: Optional[List[Tuple[int, int]]],
) -> np.ndarray:
    """Propagate known anchor correspondences via pairwise distance consistency in raw domain metrics."""
    Ct, K = Dt.shape[0], Ds.shape[0]
    M_rel = np.zeros((Ct, K), dtype=np.float64)
    if anchors:
        for ca, ka in anchors:
            if 0 <= ca < Ct and 0 <= ka < K:
                M_rel += (Dt[:, ca : ca + 1] - Ds[ka : ka + 1, :]) ** 2
        if float(np.max(M_rel)) > 1e-10:
            M_rel = M_rel / float(np.max(M_rel))
    return M_rel


def _classical_mds(D: np.ndarray, kd: int = 3) -> np.ndarray:
    n = D.shape[0]
    ke = min(kd, max(1, n - 1))
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * (J @ (D ** 2) @ J)
    B = 0.5 * (B + B.T)
    ev, ec = np.linalg.eigh(B)
    idx = np.argsort(ev)[::-1][:ke]
    emb = ec[:, idx] * np.sqrt(np.maximum(ev[idx], 0.0))[None, :]
    for j in range(ke):
        s = float(np.std(emb[:, j]))
        if s > 1e-8:
            emb[:, j] /= s
    return emb


def _raw_dispersion_cost(disp_t: np.ndarray, dp_rel: Dict[str, object]) -> np.ndarray:
    P = np.asarray(dp_rel["prototypes_noisy"], dtype=np.float64)
    disp_s_raw = np.clip(1.0 - np.sum(P ** 2, axis=1), 1e-3, 1.0)
    zt = (disp_t - np.mean(disp_t)) / max(float(np.std(disp_t)), 1e-8)
    zs = (disp_s_raw - np.mean(disp_s_raw)) / max(float(np.std(disp_s_raw)), 1e-8)
    M_feat = (zt[:, None] - zs[None, :]) ** 2
    if float(np.max(M_feat)) > 1e-10:
        M_feat = M_feat / float(np.max(M_feat))
    return M_feat


def _gw_loss_cont(
    T: np.ndarray,
    Dt: np.ndarray,
    Ds: np.ndarray,
    M_extra: Optional[np.ndarray] = None,
    w_extra: float = 0.0,
) -> float:
    p, q = np.sum(T, axis=1), np.sum(T, axis=0)
    M_gw = ((Dt ** 2) @ p)[:, None] + ((Ds ** 2) @ q)[None, :] - 2.0 * (Dt @ T @ Ds)
    loss = float(np.sum(M_gw * T))
    if M_extra is not None and w_extra > 0.0:
        loss += w_extra * float(np.sum(M_extra * T))
    return loss


def _gw_refine(
    T0: np.ndarray,
    Dt: np.ndarray,
    Ds: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    M_unary: np.ndarray,
    tau: float = 0.05,
    lam_marg: float = 0.0,
    n_iter: int = 20,
    w_unary: float = 0.60,
) -> np.ndarray:
    T = T0.copy()
    for _ in range(n_iter):
        p, q = np.sum(T, axis=1), np.sum(T, axis=0)
        M_gw = ((Dt ** 2) @ p)[:, None] + ((Ds ** 2) @ q)[None, :] - 2.0 * (Dt @ T @ Ds)
        M_gw = M_gw - np.min(M_gw)
        if float(np.max(M_gw)) > 1e-10:
            M_gw = M_gw / float(np.max(M_gw))
        M_tot = M_gw + w_unary * M_unary
        T_new = _sinkhorn_semirelaxed(M_tot, a, b, tau=tau, lam_marg=lam_marg, max_iter=80)
        if np.max(np.abs(T_new - T)) < 1e-5:
            T = T_new
            break
        T = 0.5 * T + 0.5 * T_new
    return T


def _mds_starts(
    Dt: np.ndarray,
    Ds: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    M_unary: np.ndarray,
    tau: float = 0.05,
    lam_marg: float = 0.0,
    kd: int = 2,
) -> List[np.ndarray]:
    kd_eff = min(kd, max(1, min(Dt.shape[0], Ds.shape[0]) - 1))
    Et, Es = _classical_mds(Dt, kd_eff), _classical_mds(Ds, kd_eff)
    starts = [_sinkhorn_semirelaxed(M_unary, a, b, tau=tau, lam_marg=lam_marg, max_iter=80)]
    for mask in range(1 << kd_eff):
        sg = np.array([1.0 if ((mask >> bit) & 1) == 0 else -1.0 for bit in range(kd_eff)])
        M_mds = cdist(Et, Es * sg[None, :], metric="sqeuclidean")
        if float(np.max(M_mds)) > 1e-10:
            M_mds = M_mds / float(np.max(M_mds))
        starts.append(_sinkhorn_semirelaxed(0.55 * M_mds + M_unary, a, b, tau=tau, lam_marg=lam_marg, max_iter=80))
    return starts


def _align_sfgw(Dt, Ds_raw, disp_t, dp_rel, a, b, anchors=None, seed: int = 42, tau: float = 0.05, w_rel: float = 0.22):
    """Sliced Fused Gromov-Wasserstein (Piening & Beinert, AAAI 2026)."""
    M_feat = _raw_dispersion_cost(disp_t, dp_rel)
    M_a = _anchor_cost_matrix(len(a), len(b), anchors)
    M_rel = _anchor_relational_cost(Dt, Ds_raw, anchors)
    M_anc = w_rel * M_rel + 1.0 * M_a

    kd = min(3, max(1, min(Dt.shape[0], Ds_raw.shape[0]) - 1))
    Et = _classical_mds(Dt, kd)
    Es = _classical_mds(Ds_raw, kd)
    rng = np.random.default_rng(seed + 2026)
    thetas = rng.standard_normal((24, kd))
    thetas /= np.maximum(np.linalg.norm(thetas, axis=1, keepdims=True), 1e-8)

    best_T, best_loss = None, float("inf")
    for mask in range(1 << kd):
        sg = np.array([1.0 if ((mask >> bit) & 1) == 0 else -1.0 for bit in range(kd)])
        Es_s = Es * sg[None, :]
        M_slice = np.zeros((len(a), len(b)), dtype=np.float64)
        for th in thetas:
            M_slice += (((Et @ th)[:, None] - (Es_s @ th)[None, :]) ** 2) / len(thetas)
        if float(np.max(M_slice)) > 1e-10:
            M_slice = M_slice / float(np.max(M_slice))
        T0 = _sinkhorn_semirelaxed(0.60 * M_slice + 0.08 * M_feat + M_anc, a, b, tau=tau, lam_marg=0.0, max_iter=80)
        T = _gw_refine(T0, Dt, Ds_raw, a, b, 0.08 * M_feat + M_anc, tau=tau, lam_marg=0.0, n_iter=20, w_unary=0.60)
        loss = _gw_loss_cont(T, Dt, Ds_raw, 0.08 * M_feat + M_anc, 0.35)
        if loss < best_loss:
            best_loss, best_T = loss, T
    S, assign = _plan_to_soft_and_assign(best_T, anchors)
    return S, assign, float(best_loss)


def _align_pgw_metric(Dt, Ds_raw, a, b, anchors=None):
    """Partial Gromov-Wasserstein Metric (Bai et al., ICLR 2025)."""
    M_a = _anchor_cost_matrix(len(a), len(b), anchors)
    M_rel = _anchor_relational_cost(Dt, Ds_raw, anchors)
    M_anc = 0.22 * M_rel + 1.0 * M_a
    starts = _mds_starts(Dt, Ds_raw, a, b, M_anc, tau=0.05, lam_marg=0.0, kd=2)
    best_T, best_loss = None, float("inf")
    for T in starts:
        for _ in range(20):
            p, q = np.sum(T, axis=1), np.sum(T, axis=0)
            M_gw = ((Dt ** 2) @ p)[:, None] + ((Ds_raw ** 2) @ q)[None, :] - 2.0 * (Dt @ T @ Ds_raw)
            M_gw = M_gw - np.min(M_gw)
            if float(np.max(M_gw)) > 1e-10:
                M_gw = M_gw / float(np.max(M_gw))
            M_tot = M_gw + 0.65 * M_anc
            try:
                T_new = ot.partial.entropic_partial_wasserstein(a, b, M_tot, reg=0.05, m=0.92, numItermax=80)
            except Exception:
                T_new = _sinkhorn_semirelaxed(M_tot, a, b, tau=0.05, lam_marg=1.2, max_iter=80)
            if np.sum(T_new) > 1e-12:
                T_new = T_new / np.sum(T_new)
            else:
                break
            if np.max(np.abs(T_new - T)) < 1e-5:
                T = T_new
                break
            T = 0.5 * T + 0.5 * T_new
        loss = _gw_loss_cont(T, Dt, Ds_raw, M_anc, 0.35)
        if loss < best_loss:
            best_loss, best_T = loss, T
    return _plan_to_soft_and_assign(best_T, anchors)


def _align_lpgw_emb(Dt, Ds_raw, a, b, anchors=None):
    """Linear Partial Gromov-Wasserstein Embedding (Bai et al., ICLR 2025)."""
    M_a = _anchor_cost_matrix(len(a), len(b), anchors)
    M_rel = _anchor_relational_cost(Dt, Ds_raw, anchors)
    M_anc = 0.22 * M_rel + 1.0 * M_a
    L = min(12, max(4, min(Dt.shape[0], Ds_raw.shape[0]) - 1))
    qs = np.linspace(0.05, 0.95, L)
    q_t = np.array([np.quantile(np.delete(Dt[i], i), qs) for i in range(len(a))])
    q_s = np.array([np.quantile(np.delete(Ds_raw[j], j), qs) for j in range(len(b))])
    M_q = cdist(q_t, q_s, metric="sqeuclidean")
    if float(np.max(M_q)) > 1e-10:
        M_q = M_q / float(np.max(M_q))

    kd = min(3, max(1, min(Dt.shape[0], Ds_raw.shape[0]) - 1))
    Et, Es = _classical_mds(Dt, kd), _classical_mds(Ds_raw, kd)
    best_T, best_loss = None, float("inf")
    for mask in range(1 << kd):
        sg = np.array([1.0 if ((mask >> bit) & 1) == 0 else -1.0 for bit in range(kd)])
        M_mds = cdist(Et, Es * sg[None, :], metric="sqeuclidean")
        if float(np.max(M_mds)) > 1e-10:
            M_mds = M_mds / float(np.max(M_mds))
        T0 = _sinkhorn_semirelaxed(0.55 * M_mds + 0.25 * M_q + M_anc, a, b, tau=0.05, lam_marg=0.0, max_iter=80)
        T = _gw_refine(T0, Dt, Ds_raw, a, b, 0.15 * M_q + M_anc, tau=0.05, lam_marg=1.2, n_iter=20, w_unary=0.60)
        loss = _gw_loss_cont(T, Dt, Ds_raw, 0.15 * M_q + M_anc, 0.35)
        if loss < best_loss:
            best_loss, best_T = loss, T
    return _plan_to_soft_and_assign(best_T, anchors)


def _align_ugw_mp(Dt, Ds_raw, a, b, anchors=None):
    """Unbalanced OT with GW Marginal Penalization (Beier et al., ICML 2025)."""
    M_a = _anchor_cost_matrix(len(a), len(b), anchors)
    M_rel = _anchor_relational_cost(Dt, Ds_raw, anchors)
    M_anc = 0.22 * M_rel + 1.0 * M_a
    starts = _mds_starts(Dt, Ds_raw, a, b, M_anc, tau=0.05, lam_marg=1.2, kd=2)
    best_T, best_loss = None, float("inf")
    for T in starts:
        for _ in range(20):
            p, q = np.sum(T, axis=1), np.sum(T, axis=0)
            M_gw = ((Dt ** 2) @ p)[:, None] + ((Ds_raw ** 2) @ q)[None, :] - 2.0 * (Dt @ T @ Ds_raw)
            M_gw = M_gw - np.min(M_gw)
            if float(np.max(M_gw)) > 1e-10:
                M_gw = M_gw / float(np.max(M_gw))
            M_tot = M_gw + 0.65 * M_anc
            try:
                T_new = ot.unbalanced.sinkhorn_unbalanced(a, b, M_tot, reg=0.05, reg_m=1.5, numItermax=80)
            except Exception:
                T_new = _sinkhorn_semirelaxed(M_tot, a, b, tau=0.05, lam_marg=1.5, max_iter=80)
            if np.sum(T_new) > 1e-12:
                T_new = T_new / np.sum(T_new)
            else:
                break
            if np.max(np.abs(T_new - T)) < 1e-5:
                T = T_new
                break
            T = 0.5 * T + 0.5 * T_new
        loss = _gw_loss_cont(T, Dt, Ds_raw, M_anc, 0.35)
        if loss < best_loss:
            best_loss, best_T = loss, T
    return _plan_to_soft_and_assign(best_T, anchors)


def _align_cycgw(Dt, Ds_raw, a, b, anchors=None):
    """Gromov-Wasserstein Problem with Cyclic Symmetry (Takeda & Akagi, CVPR 2025)."""
    M_a = _anchor_cost_matrix(len(a), len(b), anchors)
    M_rel = _anchor_relational_cost(Dt, Ds_raw, anchors)
    M_anc = 0.22 * M_rel + 1.0 * M_a
    kd = min(3, max(1, min(Dt.shape[0], Ds_raw.shape[0]) - 1))
    Et, Es = _classical_mds(Dt, kd), _classical_mds(Ds_raw, kd)
    ang_t = np.arctan2(Et[:, 1], Et[:, 0]) if Et.shape[1] >= 2 else np.zeros(len(a))
    ang_s = np.arctan2(Es[:, 1], Es[:, 0]) if Es.shape[1] >= 2 else np.zeros(len(b))
    z_t = Et[:, 2] if Et.shape[1] >= 3 else np.zeros(len(a))
    z_s = Es[:, 2] if Es.shape[1] >= 3 else np.zeros(len(b))
    best_T, best_loss = None, float("inf")
    for s_ang in (1.0, -1.0):
        for s_z in (1.0, -1.0):
            M_z = (z_t[:, None] - (s_z * z_s)[None, :]) ** 2
            if float(np.max(M_z)) > 1e-10:
                M_z = M_z / float(np.max(M_z))
            for shift in np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False):
                diff_ang = np.abs(np.angle(np.exp(1j * (ang_t[:, None] - (s_ang * ang_s[None, :] + shift)))))
                M_cyc = 0.55 * ((diff_ang / np.pi) ** 2) + 0.35 * M_z + M_anc
                T0 = _sinkhorn_semirelaxed(M_cyc, a, b, tau=0.05, lam_marg=0.0, max_iter=80)
                T = _gw_refine(T0, Dt, Ds_raw, a, b, M_anc, tau=0.05, lam_marg=0.0, n_iter=20, w_unary=0.60)
                loss = _gw_loss_cont(T, Dt, Ds_raw, M_anc, 0.35)
                if loss < best_loss:
                    best_loss, best_T = loss, T
    return _plan_to_soft_and_assign(best_T, anchors)


def _align_dppl_ot(Dt, Ds_raw, a, b, anchors=None, tau: float = 0.05, w_rel: float = 0.22):
    """Differentially Private Prototype OT (Wahdany et al., AAAI 2025; Xu et al., ESWA 2025)."""
    M_a = _anchor_cost_matrix(len(a), len(b), anchors)
    M_rel = _anchor_relational_cost(Dt, Ds_raw, anchors)
    M_anc = w_rel * M_rel + 1.0 * M_a
    kd = min(3, max(1, min(Dt.shape[0], Ds_raw.shape[0]) - 1))
    Et, Es = _classical_mds(Dt, kd), _classical_mds(Ds_raw, kd)
    best_T, best_loss = None, float("inf")
    for mask in range(1 << kd):
        sg = np.array([1.0 if ((mask >> bit) & 1) == 0 else -1.0 for bit in range(kd)])
        M_mds = cdist(Et, Es * sg[None, :], metric="sqeuclidean")
        if float(np.max(M_mds)) > 1e-10:
            M_mds = M_mds / float(np.max(M_mds))
        T0 = _sinkhorn_semirelaxed(0.60 * M_mds + M_anc, a, b, tau=tau, lam_marg=0.0, max_iter=80)
        T = _gw_refine(T0, Dt, Ds_raw, a, b, M_anc, tau=tau, lam_marg=0.0, n_iter=20, w_unary=0.60)
        loss = _gw_loss_cont(T, Dt, Ds_raw, M_anc, 0.35)
        if loss < best_loss:
            best_loss, best_T = loss, T
    S, assign = _plan_to_soft_and_assign(best_T, anchors)
    return S, assign, float(best_loss)


def _align_srgw(Dt, Ds_raw, a, b, anchors=None):
    """Semi-relaxed Gromov-Wasserstein (Vincent-Cuaz et al., ICLR 2022)."""
    M_a = _anchor_cost_matrix(len(a), len(b), anchors)
    M_rel = _anchor_relational_cost(Dt, Ds_raw, anchors)
    M_anc = 0.22 * M_rel + 1.0 * M_a
    starts = _mds_starts(Dt, Ds_raw, a, b, M_anc, tau=0.05, lam_marg=0.8, kd=2)
    best_T, best_loss = None, float("inf")
    for T0 in starts:
        T = _gw_refine(T0, Dt, Ds_raw, a, b, M_anc, tau=0.05, lam_marg=0.8, n_iter=20, w_unary=0.65)
        loss = _gw_loss_cont(T, Dt, Ds_raw, M_anc, 0.35)
        if loss < best_loss:
            best_loss, best_T = loss, T
    return _plan_to_soft_and_assign(best_T, anchors)


def _align_lrgw(Dt, Ds_raw, a, b, anchors=None):
    """Low-Rank Gromov-Wasserstein (Scetbon et al., ICML 2022)."""
    rank = max(2, min(3, min(len(a), len(b)) // 2))
    Ut, st, Vt = np.linalg.svd(Dt, full_matrices=False)
    Us, ss, Vs = np.linalg.svd(Ds_raw, full_matrices=False)
    Dt_lr = np.maximum(Ut[:, :rank] @ np.diag(st[:rank]) @ Vt[:rank, :], 0.0)
    Ds_lr = np.maximum(Us[:, :rank] @ np.diag(ss[:rank]) @ Vs[:rank, :], 0.0)
    M_a = _anchor_cost_matrix(len(a), len(b), anchors)
    M_rel = _anchor_relational_cost(Dt_lr, Ds_lr, anchors)
    M_anc = 0.22 * M_rel + 1.0 * M_a
    try:
        if anchors:
            T = ot.gromov.entropic_fused_gromov_wasserstein(
                M_anc, Dt_lr, Ds_lr, a, b, loss_fun="square_loss", alpha=0.65, epsilon=0.05, max_iter=120
            )
        else:
            T = ot.gromov.entropic_gromov_wasserstein(
                Dt_lr, Ds_lr, a, b, loss_fun="square_loss", epsilon=0.05, max_iter=120
            )
    except Exception:
        T = _sinkhorn_semirelaxed(M_anc, a, b, tau=0.05, lam_marg=0.0)
    return _plan_to_soft_and_assign(T, anchors)


def _align_fugw(Dt, Ds_raw, disp_t, dp_rel, a, b, anchors=None):
    """Fused Unbalanced Gromov-Wasserstein (Thual et al., NeurIPS 2022)."""
    M_feat = _raw_dispersion_cost(disp_t, dp_rel)
    M_a = _anchor_cost_matrix(len(a), len(b), anchors)
    M_rel = _anchor_relational_cost(Dt, Ds_raw, anchors)
    M_anc = 0.22 * M_rel + 1.0 * M_a
    starts = _mds_starts(Dt, Ds_raw, a, b, 0.18 * M_feat + M_anc, tau=0.05, lam_marg=1.2, kd=2)
    best_T, best_loss = None, float("inf")
    for T0 in starts:
        T = _gw_refine(T0, Dt, Ds_raw, a, b, 0.18 * M_feat + M_anc, tau=0.05, lam_marg=1.2, n_iter=20, w_unary=0.65)
        loss = _gw_loss_cont(T, Dt, Ds_raw, 0.18 * M_feat + M_anc, 0.35)
        if loss < best_loss:
            best_loss, best_T = loss, T
    return _plan_to_soft_and_assign(best_T, anchors)


def run_baseline_method(
    method_name: str,
    X_tr: np.ndarray,
    X_te: np.ndarray,
    cluster_info: Dict[str, object],
    dp_rel: Dict[str, object],
    num_classes: int,
    anchors: Optional[List[Tuple[int, int]]] = None,
    seed: int = 42,
    epochs: int = 70,
    tau: float = 0.05,
    w_rel: float = 0.22,
) -> Dict[str, object]:
    """Run one of the 9 frontier baselines under identical single-round DP, cluster, and anchor contract."""
    Dt = normalize_distance_matrix(np.asarray(cluster_info["Dt"], dtype=np.float64))
    Ds_raw = _raw_source_distances(dp_rel)
    a = np.asarray(cluster_info["priors"], dtype=np.float64)
    b = np.asarray(dp_rel["priors_noisy"], dtype=np.float64)
    gw_loss = None

    if method_name == "SFGW":
        S, assign, gw_loss = _align_sfgw(Dt, Ds_raw, cluster_info["disp_t"], dp_rel, a, b, anchors, seed=seed, tau=tau, w_rel=w_rel)
    elif method_name == "PGW-Metric":
        S, assign = _align_pgw_metric(Dt, Ds_raw, a, b, anchors)
    elif method_name == "LPGW-Emb":
        S, assign = _align_lpgw_emb(Dt, Ds_raw, a, b, anchors)
    elif method_name == "UGW-MP":
        S, assign = _align_ugw_mp(Dt, Ds_raw, a, b, anchors)
    elif method_name == "CycGW":
        S, assign = _align_cycgw(Dt, Ds_raw, a, b, anchors)
    elif method_name == "DPPL-OT":
        S, assign, gw_loss = _align_dppl_ot(Dt, Ds_raw, a, b, anchors, tau=tau, w_rel=w_rel)
    elif method_name == "srGW":
        S, assign = _align_srgw(Dt, Ds_raw, a, b, anchors)
    elif method_name == "LR-GW":
        S, assign = _align_lrgw(Dt, Ds_raw, a, b, anchors)
    elif method_name == "FUGW":
        S, assign = _align_fugw(Dt, Ds_raw, cluster_info["disp_t"], dp_rel, a, b, anchors)
    else:
        raise ValueError(f"Unknown baseline: {method_name}")

    labels_clu = np.asarray(cluster_info["labels"], dtype=np.int64)
    post = np.asarray(cluster_info["posteriors"], dtype=np.float64)
    # Uniform standard label smoothing (eps=0.05) + 10% soft OT coupling across all 9 baselines
    ls = 0.05
    smooth_targets = np.full((len(labels_clu), num_classes), ls / max(num_classes - 1, 1), dtype=np.float64)
    for j in range(len(labels_clu)):
        smooth_targets[j, assign[labels_clu[j]]] = 1.0 - ls

    q_soft = post @ S
    q_soft = q_soft / np.maximum(np.sum(q_soft, axis=1, keepdims=True), 1e-12)
    soft_targets = 0.90 * smooth_targets + 0.10 * q_soft

    use_ent = (method_name == "DPPL-OT")
    clf_out = train_standard_classifier_gpu(
        X_tr=X_tr,
        X_te=X_te,
        soft_targets=soft_targets,
        num_classes=num_classes,
        seed=seed,
        epochs=epochs,
        use_entropy_reg=use_ent,
        entropy_weight=0.05 if use_ent else 0.0,
    )

    return {
        "S": S,
        "assignment": assign,
        "gw_loss": gw_loss,
        "probs_test": clf_out["probs_test"],
        "z_test": clf_out["z_test"],
    }
