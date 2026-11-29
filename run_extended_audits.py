"""Extended reproducibility entrypoints for FedCRAFT.

Provides clean, deterministic CLI entrypoints covering all extended tables and
audits in the manuscript beyond the core suite in `run_all_experiments.py`:
  --strict-and-rect       : Theorem 2->3 spectral propagation (Delta_spec_pub, B_D_spec),
                            strict conservative certificate check (280 unanchored clusters),
                            and rectangular outer + Fenchel primal-dual residual audit (N=80).
  --matched-epoch-control : Strictly matched-draw, matched-alignment 55 vs. 60 epoch control
                            across all 9 baselines (4 benchmarks x 10 seeds).
  --refresh-fig3          : Regenerate visual showcase caches for Fig. 3 (MFeat seed=123,
                            CIFAR-10 seed=42) under the unified Eq. (10)(i) gate with explicit
                            anchor vs. unanchored-accept vs. abstain tags.
  --table4-single-medoid  : Equal-60-epoch single-medoid individual-label benchmark (10 methods).
  --table5-five-splits    : Five independent institutional/subject splits (single-medoid & oracle).
  --table5-rect-medoid    : Rectangular C_t/K=1.2 single-medoid benchmark (5 seeds, zero oracle).
  --table6-gate-bootstrap : Unified Eq. (10)(i) operational gate + 10,000 seed-clustered bootstrap
                            and exact Clopper-Pearson 95% CIs + oracle feedback simulation.
  --table7-noisy-medoid   : Multi-draw (3 corruption draws x 10 seeds) 0/10/20% noisy-annotator audit.
  --timing-benchmark      : Stage 1-3 wall-clock runtime across K in {6, 10, 20}.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import platform
from typing import Dict, List

import numpy as np
from scipy import stats

os.environ.setdefault("OMP_NUM_THREADS", "4")

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from fedcraft.datasets import load_mfeat, load_har, load_vision_crossarch
from fedcraft.dp_release import dp_source_release, debias_and_project_edm
from fedcraft.cf_fgw import (
    solve_cf_fgw_multistart,
    compute_stability_certificate,
    compute_strict_theorem3_certificate,
    select_active_anchors_unlabeled,
)
from fedcraft.target_learner import (
    preprocess_target_local,
    cluster_target_unlabeled,
    train_fedcraft_target_gpu,
)
from fedcraft.baselines import BASELINE_NAMES, run_baseline_method
from fedcraft.metrics import evaluate_predictions, compute_selective_metrics
from run_all_experiments import get_cluster_oracle_map, MODELS_DIR

SEEDS_10 = [42, 123, 456, 789, 2026, 3141, 2718, 8080, 9001, 10007]
SEEDS_5 = SEEDS_10[:5]
SPLIT_SEEDS_5 = [2026, 2027, 2028, 2029, 2030]
RUN_SEEDS_3 = [42, 123, 456]
DS_KEYS = ["MFeat", "HAR", "FMNIST", "CIFAR10"]


def load_benchmark(dk: str, split_seed: int = 2026) -> dict:
    if dk == "MFeat":
        return load_mfeat("kar", "pix", split_seed=split_seed)
    if dk == "HAR":
        return load_har(split_seed=split_seed)
    if dk == "FMNIST":
        return load_vision_crossarch("fmnist", split_seed=split_seed)
    if dk == "CIFAR10":
        return load_vision_crossarch("cifar10", split_seed=split_seed)
    raise ValueError(f"Unknown dataset: {dk}")


def find_cluster_medoids(X_tr_u: np.ndarray, clu: dict) -> np.ndarray:
    labels = clu["labels"]
    Ct = int(clu["Dt"].shape[0])
    med = np.zeros(Ct, dtype=np.int64)
    for c in range(Ct):
        idxs = np.where(labels == c)[0]
        if len(idxs) == 0:
            med[c] = 0
            continue
        mu = np.mean(X_tr_u[idxs], axis=0, keepdims=True)
        med[c] = int(idxs[int(np.argmin(np.linalg.norm(X_tr_u[idxs] - mu, axis=1)))])
    return med


def make_medoid_anchors(sel: List[int], med_labels: np.ndarray):
    anc, seen = [], set()
    for c in sel:
        yk = int(med_labels[c])
        if yk not in seen:
            anc.append((int(c), yk))
            seen.add(yk)
    return anc


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05):
    if n == 0:
        return None
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(100.0 * lo, 1), round(100.0 * hi, 1)]


def run_strict_and_rect_audit() -> dict:
    """Verify Theorem 2->3 spectral propagation (Delta_spec_pub, B_D_spec), clean-covering diam_pub, strict certificate AURC, and rectangular residuals."""
    print("\n=== STRICT THEOREM 3 & RECTANGULAR RESIDUAL AUDIT (WITH DELTA_SPEC_PUB & DIAM_PUB) ===", flush=True)
    sq_strict_acc = 0
    sq_unanc = 0
    sq_deltas = []
    sq_bd = []
    sq_bd_spec = []
    sq_diam_pub = []
    sq_scores_all = []
    sq_corr_all = []
    sq_acc_all = []
    sq_ds_aurc = {}

    for dk in DS_KEYS:
        ds = load_benchmark(dk, 2026)
        K = ds["num_classes"]
        _, _, X_tr_u, _ = preprocess_target_local(ds["X_target_train"], ds["X_target_test"])
        y_tr = ds["y_target_train"]
        ds_scores, ds_corr, ds_acc = [], [], []
        for sd in SEEDS_10:
            dp_rel = dp_source_release(ds["X_source"], ds["y_source"], num_classes=K, eps=2.0, delta=1e-5, release_dim=256, seed=sd)
            clu = cluster_target_unlabeled(X_tr_u, n_clusters=K, use_knn_diffusion=True, knn_k=12, knn_steps=1, seed=sd)
            omap, _ = get_cluster_oracle_map(clu["labels"], y_tr, K, K)
            sel = select_active_anchors_unlabeled(clu["Dt"], clu["counts"], 2)
            anc = [(int(c), int(omap[c])) for c in sel]
            fgw = solve_cf_fgw_multistart(
                clu["Dt"], dp_rel["D_deb"], clu["disp_t"], dp_rel["disp_deb"],
                clu["priors"], dp_rel["priors_noisy"], alpha=0.10, tau=0.05,
                noise_scale=float(np.median(dp_rel["sigma_per_class"])), anchors=anc,
            )
            strict = compute_strict_theorem3_certificate(fgw, dp_rel, beta=0.05)
            sq_deltas.append(strict["delta_spec_pub"])
            sq_bd.append(strict["B_D"])
            sq_bd_spec.append(strict["B_D_spec"])
            sq_diam_pub.append(strict["diam_pub"])
            anc_set = set(int(c) for c in sel)
            for c in range(K):
                if c in anc_set:
                    continue
                sq_unanc += 1
                is_acc = bool(strict["strict_accepted"][c])
                is_cor = bool(int(fgw["assignment"][c]) == int(omap[c]))
                sc = float(strict["strict_scores"][c])
                if is_acc:
                    sq_strict_acc += 1
                ds_scores.append(sc); ds_corr.append(is_cor); ds_acc.append(is_acc)
                sq_scores_all.append(sc); sq_corr_all.append(is_cor); sq_acc_all.append(is_acc)
        sm_ds = compute_selective_metrics(np.array(ds_scores), np.array(ds_corr), np.array(ds_acc))
        sq_ds_aurc[dk] = round(float(sm_ds["aurc"]), 4)
    sm_pool = compute_selective_metrics(np.array(sq_scores_all), np.array(sq_corr_all), np.array(sq_acc_all))
    macro_strict_aurc = float(np.mean(list(sq_ds_aurc.values())))

    rect_d_out, rect_d_sink, rect_b_tau, rect_ratios, rect_deltas = [], [], [], [], []
    rect_strict_acc = 0
    rect_unanc = 0
    for dk in DS_KEYS:
        ds = load_benchmark(dk, 2026)
        K = ds["num_classes"]
        _, _, X_tr_u, _ = preprocess_target_local(ds["X_target_train"], ds["X_target_test"])
        y_tr = ds["y_target_train"]
        for ratio in [0.6, 0.8, 1.2, 1.5]:
            Ct = max(2, int(round(K * ratio)))
            if Ct == K:
                continue
            for sd in SEEDS_5:
                dp_rel = dp_source_release(ds["X_source"], ds["y_source"], num_classes=K, eps=2.0, delta=1e-5, release_dim=256, seed=sd)
                clu = cluster_target_unlabeled(X_tr_u, n_clusters=Ct, use_knn_diffusion=True, knn_k=12, knn_steps=1, seed=sd)
                omap, _ = get_cluster_oracle_map(clu["labels"], y_tr, Ct, K)
                sel = select_active_anchors_unlabeled(clu["Dt"], clu["counts"], min(2, Ct))
                anc = [(int(c), int(omap[c])) for c in sel]
                fgw = solve_cf_fgw_multistart(
                    clu["Dt"], dp_rel["D_deb"], clu["disp_t"], dp_rel["disp_deb"],
                    clu["priors"], dp_rel["priors_noisy"], alpha=0.10, tau=0.05, anchors=anc,
                )
                strict = compute_strict_theorem3_certificate(fgw, dp_rel, beta=0.05)
                rect_d_out.append(strict["delta_out"])
                rect_d_sink.append(strict["delta_sink_ub"])
                rect_b_tau.append(strict["B_eff_rect"] / 0.05)
                rect_ratios.append(strict["normalized_residual_ratio"])
                rect_deltas.append(strict["delta_spec_pub"])
                anc_set = set(int(c) for c in sel)
                for c in range(Ct):
                    if c in anc_set:
                        continue
                    rect_unanc += 1
                    if strict["strict_accepted"][c]:
                        rect_strict_acc += 1

    res = {
        "square": {
            "runs": len(sq_deltas),
            "unanchored_clusters": sq_unanc,
            "strict_accepted": sq_strict_acc,
            "delta_spec_pub_median": float(np.median(sq_deltas)),
            "delta_spec_pub_max": float(np.max(sq_deltas)),
            "B_D_median": float(np.median(sq_bd)),
            "B_D_spec_median": float(np.median(sq_bd_spec)),
            "diam_pub_median": float(np.median(sq_diam_pub)),
            "delta_spec_over_BD_max_pct": float(100.0 * np.max(np.array(sq_deltas) / np.array(sq_bd))),
            "strict_score_aurc_per_dataset": sq_ds_aurc,
            "strict_score_aurc_macro": round(macro_strict_aurc, 4),
            "strict_score_aurc_pooled": round(float(sm_pool["aurc"]), 4),
        },
        "rectangular": {
            "runs": len(rect_d_out),
            "unanchored_clusters": rect_unanc,
            "strict_accepted": rect_strict_acc,
            "delta_spec_pub_median": float(np.median(rect_deltas)),
            "delta_spec_pub_max": float(np.max(rect_deltas)),
            "delta_out_median": float(np.median(rect_d_out)),
            "delta_out_p95": float(np.percentile(rect_d_out, 95)),
            "delta_out_max": float(np.max(rect_d_out)),
            "delta_sink_ub_median": float(np.median(rect_d_sink)),
            "delta_sink_ub_p95": float(np.percentile(rect_d_sink, 95)),
            "delta_sink_ub_max": float(np.max(rect_d_sink)),
            "B_eff_rect_over_tau_median": float(np.median(rect_b_tau)),
            "B_eff_rect_over_tau_min": float(np.min(rect_b_tau)),
            "normalized_residual_ratio_median": float(np.median(rect_ratios)),
            "normalized_residual_ratio_p95": float(np.percentile(rect_ratios, 95)),
            "normalized_residual_ratio_max": float(np.max(rect_ratios)),
        },
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def run_matched_epoch_control() -> dict:
    """Strictly matched-draw, matched-cluster, matched-alignment 55 vs. 60 epoch control across all 9 baselines."""
    print("\n=== MATCHED-DRAW 55 vs. 60 EPOCH CONTROL (ALL 9 BASELINES, 4 DATASETS x 10 SEEDS) ===", flush=True)
    per_ds = {dk: {m: {"ep55_acc": [], "ep60_acc": [], "ep55_ece": [], "ep60_ece": []} for m in BASELINE_NAMES} for dk in DS_KEYS}

    for dk in DS_KEYS:
        t0 = time.time()
        ds = load_benchmark(dk, 2026)
        K = ds["num_classes"]
        X_tr_std, X_te_std, X_tr_u, _ = preprocess_target_local(ds["X_target_train"], ds["X_target_test"])
        y_tr, y_te = ds["y_target_train"], ds["y_target_test"]
        for sd in SEEDS_10:
            dp_rel = dp_source_release(ds["X_source"], ds["y_source"], num_classes=K, eps=2.0, delta=1e-5, release_dim=256, seed=sd)
            clu = cluster_target_unlabeled(X_tr_u, n_clusters=K, use_knn_diffusion=True, knn_k=12, knn_steps=1, seed=sd)
            omap, _ = get_cluster_oracle_map(clu["labels"], y_tr, K, K)
            sel = select_active_anchors_unlabeled(clu["Dt"], clu["counts"], 2)
            anc = [(int(c), int(omap[c])) for c in sel]
            for m in BASELINE_NAMES:
                tr55 = run_baseline_method(m, X_tr_std, X_te_std, clu, dp_rel, num_classes=K, anchors=anc, seed=sd, epochs=55)
                tr60 = run_baseline_method(m, X_tr_std, X_te_std, clu, dp_rel, num_classes=K, anchors=anc, seed=sd, epochs=60)
                m55 = evaluate_predictions(y_te, tr55["probs_test"], K)
                m60 = evaluate_predictions(y_te, tr60["probs_test"], K)
                per_ds[dk][m]["ep55_acc"].append(m55["accuracy"] * 100.0)
                per_ds[dk][m]["ep60_acc"].append(m60["accuracy"] * 100.0)
                per_ds[dk][m]["ep55_ece"].append(m55["ece"])
                per_ds[dk][m]["ep60_ece"].append(m60["ece"])
        print(f"  Completed {dk} in {time.time() - t0:.1f}s", flush=True)

    summary = {}
    for m in BASELINE_NAMES:
        a55 = np.mean([per_ds[dk][m]["ep55_acc"] for dk in DS_KEYS], axis=0)
        a60 = np.mean([per_ds[dk][m]["ep60_acc"] for dk in DS_KEYS], axis=0)
        e55 = np.mean([per_ds[dk][m]["ep55_ece"] for dk in DS_KEYS], axis=0)
        e60 = np.mean([per_ds[dk][m]["ep60_ece"] for dk in DS_KEYS], axis=0)
        diff = a60 - a55
        summary[m] = {
            "ep55_acc_mean": round(float(np.mean(a55)), 2),
            "ep55_acc_std": round(float(np.std(a55, ddof=1)), 2),
            "ep60_acc_mean": round(float(np.mean(a60)), 2),
            "ep60_acc_std": round(float(np.std(a60, ddof=1)), 2),
            "delta_60_minus_55_pp": round(float(np.mean(diff)), 2),
            "ep55_ece": round(float(np.mean(e55)), 3),
            "ep60_ece": round(float(np.mean(e60)), 3),
        }
        print(f"  {m:11s} | 55ep={summary[m]['ep55_acc_mean']:.2f}±{summary[m]['ep55_acc_std']:.2f} ({summary[m]['ep55_ece']:.3f}) | 60ep={summary[m]['ep60_acc_mean']:.2f}±{summary[m]['ep60_acc_std']:.2f} ({summary[m]['ep60_ece']:.3f}) | delta={summary[m]['delta_60_minus_55_pp']:+.2f} pp", flush=True)
    return {"per_dataset": per_ds, "macro_summary": summary}


def refresh_fig3_showcase() -> dict:
    """Regenerate Fig. 3 visual showcase caches under the exact unified Eq. (10)(i) gate with explicit anchors."""
    print("\n=== REFRESH FIG. 3 SHOWCASE CACHES (UNIFIED EQ. 10(i) GATE) ===", flush=True)
    info = {}
    for dk, sd in [("CIFAR10", 42), ("MFeat", 123)]:
        ds = load_benchmark(dk, 2026)
        K = ds["num_classes"]
        X_tr_std, X_te_std, X_tr_u, _ = preprocess_target_local(ds["X_target_train"], ds["X_target_test"])
        y_tr, y_te = ds["y_target_train"], ds["y_target_test"]
        dp_rel = dp_source_release(ds["X_source"], ds["y_source"], num_classes=K, eps=2.0, delta=1e-5, release_dim=256, seed=sd)
        clu = cluster_target_unlabeled(X_tr_u, n_clusters=K, use_knn_diffusion=True, knn_k=12, knn_steps=1, seed=sd)
        omap, _ = get_cluster_oracle_map(clu["labels"], y_tr, K, K)
        sel = select_active_anchors_unlabeled(clu["Dt"], clu["counts"], 2)
        anc = [(int(c), int(omap[c])) for c in sel]
        fgw = solve_cf_fgw_multistart(
            clu["Dt"], dp_rel["D_deb"], clu["disp_t"], dp_rel["disp_deb"],
            clu["priors"], dp_rel["priors_noisy"], alpha=0.10, tau=0.05,
            noise_scale=float(np.median(dp_rel["sigma_per_class"])), anchors=anc,
        )
        cert = compute_stability_certificate(fgw, dp_rel)
        tr = train_fedcraft_target_gpu(X_tr_std, X_te_std, clu, fgw, cert, dp_rel, num_classes=K, seed=sd, epochs=60)
        anc_clusters = np.array(sorted(int(c) for c in sel), dtype=np.int64)
        unanc_acc = [c for c in range(K) if (c not in set(anc_clusters.tolist())) and bool(cert["cluster_accepted"][c])]
        out_npz = os.path.join(MODELS_DIR, f"visual_showcase_{dk}.npz")
        np.savez_compressed(
            out_npz,
            test_images=ds["test_images"],
            y_test=y_te,
            probs_test=tr["probs_test"],
            z_test=tr["z_test"],
            X_test_raw=X_te_std,
            S=fgw["S"],
            assignment=fgw["assignment"],
            omap=omap,
            cluster_margins=cert["cluster_margins"],
            cluster_accepted=cert["cluster_accepted"],
            eta_cluster=cert["eta_cluster"],
            anchors=anc_clusters,
            seed=np.int64(sd),
            class_names=np.array(ds["class_names"]),
            D_deb=dp_rel["D_deb"],
            D_clean=dp_rel["_D_clean"],
            prototypes_latent=tr["prototypes_latent"],
            train_images=ds["train_images"],
            clu_labels_train=clu["labels"],
            y_train=y_tr,
        )
        # Summarize each cluster for caption accuracy
        clu_desc = []
        for c in range(K):
            idxs = np.where(clu["labels"] == c)[0]
            maj = int(np.bincount(y_tr[idxs]).argmax())
            pur = float(np.mean(y_tr[idxs] == maj))
            tag = "Anc" if c in set(anc_clusters.tolist()) else ("Acc" if bool(cert["cluster_accepted"][c]) else "Abst")
            clu_desc.append({"c": c, "tag": tag, "pred": int(fgw["assignment"][c]), "maj": maj, "purity": round(100.0 * pur, 1), "margin": round(float(cert["cluster_margins"][c]), 3)})
        info[dk] = {"seed": sd, "anchors": anc_clusters.tolist(), "unanc_accepted": unanc_acc, "clusters": clu_desc}
        print(f"  Saved {out_npz} (seed={sd}, anchors={anc_clusters.tolist()}, unanc_accepted={unanc_acc})", flush=True)
        for cd in clu_desc:
            print("   ", cd, flush=True)
    return info


def run_timing_benchmark() -> dict:
    """Measure Stage 1-3 wall-clock runtimes across K in {6, 10, 20}."""
    print("\n=== STAGE 1-3 WALL-CLOCK TIMING BENCHMARK ===", flush=True)
    rng = np.random.default_rng(42)
    res = {}
    for K, r in [(6, 213), (10, 256), (20, 256)]:
        y = np.repeat(np.arange(K), 200)
        centers = rng.normal(size=(K, r))
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        X = centers[y] + 0.35 * rng.normal(size=(K * 200, r))
        Dt = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
        Dt = Dt / np.sqrt(np.mean(Dt[Dt > 0] ** 2))
        disp_t = np.full(K, 0.4) + 0.05 * rng.normal(size=K)
        a = np.full(K, 1.0 / K)
        Ct_r = int(round(1.2 * K))
        cr = np.vstack([centers, centers[: Ct_r - K] + 0.05 * rng.normal(size=(Ct_r - K, r))])
        Dt_r = np.linalg.norm(cr[:, None, :] - cr[None, :, :], axis=-1)
        Dt_r = Dt_r / np.sqrt(np.mean(Dt_r[Dt_r > 0] ** 2))
        disp_tr = np.full(Ct_r, 0.4) + 0.05 * rng.normal(size=Ct_r)
        a_r = np.full(Ct_r, 1.0 / Ct_r)

        t_rel, t_deb, t_sq, t_gate, t_rect = [], [], [], [], []
        for rep in range(10):
            t0 = time.perf_counter()
            rel = dp_source_release(X, y, num_classes=K, eps=2.0, delta=1e-5, release_dim=r, seed=rep + 1)
            t1 = time.perf_counter()
            _ = debias_and_project_edm(rel["prototypes_noisy"], rel["sigma_per_class"], r)
            t2 = time.perf_counter()
            fgw = solve_cf_fgw_multistart(Dt, rel["D_deb"], disp_t, rel["disp_deb"], a, rel["priors_noisy"], anchors=[(0, 0), (1, 1)], alpha=0.10, tau=0.05)
            t3 = time.perf_counter()
            _ = compute_stability_certificate(fgw, rel)
            t4 = time.perf_counter()
            _ = solve_cf_fgw_multistart(Dt_r, rel["D_deb"], disp_tr, rel["disp_deb"], a_r, rel["priors_noisy"], anchors=[(0, 0), (1, 1)], alpha=0.10, tau=0.05)
            t5 = time.perf_counter()
            t_rel.append((t1 - t0) * 1e3); t_deb.append((t2 - t1) * 1e3); t_sq.append((t3 - t2) * 1e3)
            t_gate.append((t4 - t3) * 1e3); t_rect.append((t5 - t4) * 1e3)
        res[f"K={K}_r={r}"] = {
            "stage1_release_debias_ms": [round(float(np.mean(t_rel)), 2), round(float(np.std(t_rel)), 2)],
            "debias_edm_weyl_ms": [round(float(np.mean(t_deb)), 2), round(float(np.std(t_deb)), 2)],
            "cfgw_square_ms": [round(float(np.mean(t_sq)), 2), round(float(np.std(t_sq)), 2)],
            "gate_ms": [round(float(np.mean(t_gate)), 2), round(float(np.std(t_gate)), 2)],
            "cfgw_rect_1.2K_ms": [round(float(np.mean(t_rect)), 2), round(float(np.std(t_rect)), 2)],
        }
        print(f"  K={K}, r={r}: {res[f'K={K}_r={r}']}", flush=True)
    return res


def run_table4_single_medoid() -> dict:
    """Reproduce Table 4: equal-60-epoch single-medoid individual-label benchmark across all 10 methods."""
    print("\n=== TABLE 4: EQUAL-60-EPOCH SINGLE-MEDOID BENCHMARK (10 METHODS x 4 DATASETS x 10 SEEDS) ===", flush=True)
    methods = ["FedCRAFT"] + BASELINE_NAMES
    per_ds = {dk: {m: {"acc": [], "f1": [], "auc": [], "ece": [], "brier": []} for m in methods} for dk in DS_KEYS}
    for dk in DS_KEYS:
        ds = load_benchmark(dk, 2026)
        K = ds["num_classes"]
        X_tr_std, X_te_std, X_tr_u, _ = preprocess_target_local(ds["X_target_train"], ds["X_target_test"])
        y_tr, y_te = ds["y_target_train"], ds["y_target_test"]
        for sd in SEEDS_10:
            dp_rel = dp_source_release(ds["X_source"], ds["y_source"], num_classes=K, eps=2.0, delta=1e-5, release_dim=256, seed=sd)
            clu = cluster_target_unlabeled(X_tr_u, n_clusters=K, use_knn_diffusion=True, knn_k=12, knn_steps=1, seed=sd)
            med_idx = find_cluster_medoids(X_tr_u, clu)
            med_lbl = y_tr[med_idx]
            sel = select_active_anchors_unlabeled(clu["Dt"], clu["counts"], 2)
            anc = make_medoid_anchors(sel, med_lbl)
            fgw = solve_cf_fgw_multistart(
                clu["Dt"], dp_rel["D_deb"], clu["disp_t"], dp_rel["disp_deb"],
                clu["priors"], dp_rel["priors_noisy"], alpha=0.10, tau=0.05,
                noise_scale=float(np.median(dp_rel["sigma_per_class"])), anchors=anc,
            )
            cert = compute_stability_certificate(fgw, dp_rel)
            tr_fc = train_fedcraft_target_gpu(X_tr_std, X_te_std, clu, fgw, cert, dp_rel, num_classes=K, seed=sd, epochs=60)
            mf = evaluate_predictions(y_te, tr_fc["probs_test"], K)
            for k_m, k_e in [("acc", "accuracy"), ("f1", "macro_f1"), ("auc", "macro_auc"), ("ece", "ece"), ("brier", "brier")]:
                per_ds[dk]["FedCRAFT"][k_m].append(mf[k_e] * (100.0 if k_m in ("acc", "f1", "auc") else 1.0))
            for bm in BASELINE_NAMES:
                tr_b = run_baseline_method(bm, X_tr_std, X_te_std, clu, dp_rel, num_classes=K, anchors=anc, seed=sd, epochs=60)
                mb = evaluate_predictions(y_te, tr_b["probs_test"], K)
                for k_m, k_e in [("acc", "accuracy"), ("f1", "macro_f1"), ("auc", "macro_auc"), ("ece", "ece"), ("brier", "brier")]:
                    per_ds[dk][bm][k_m].append(mb[k_e] * (100.0 if k_m in ("acc", "f1", "auc") else 1.0))
        print(f"  Finished {dk}", flush=True)
    return {"per_dataset": per_ds}


def run_table5_five_splits(protocol: str = "single_medoid") -> dict:
    """Reproduce Table 3 (protocol='oracle') or Table 5 left panel (protocol='single_medoid')."""
    print(f"\n=== FIVE INDEPENDENT SPLITS ({protocol}, 5 splits x 3 seeds, 60 epochs) ===", flush=True)
    methods = ["FedCRAFT", "PGW-Metric", "SFGW"] if protocol == "single_medoid" else ["FedCRAFT", "SFGW", "DPPL-OT"]
    per_ds = {dk: {m: {"acc": [], "ece": []} for m in methods} for dk in DS_KEYS}
    for dk in DS_KEYS:
        for sp in SPLIT_SEEDS_5:
            ds = load_benchmark(dk, sp)
            K = ds["num_classes"]
            X_tr_std, X_te_std, X_tr_u, _ = preprocess_target_local(ds["X_target_train"], ds["X_target_test"])
            y_tr, y_te = ds["y_target_train"], ds["y_target_test"]
            sp_acc = {m: [] for m in methods}
            sp_ece = {m: [] for m in methods}
            for sd in RUN_SEEDS_3:
                dp_rel = dp_source_release(ds["X_source"], ds["y_source"], num_classes=K, eps=2.0, delta=1e-5, release_dim=256, seed=sd)
                clu = cluster_target_unlabeled(X_tr_u, n_clusters=K, use_knn_diffusion=True, knn_k=12, knn_steps=1, seed=sd)
                sel = select_active_anchors_unlabeled(clu["Dt"], clu["counts"], 2)
                if protocol == "single_medoid":
                    med_idx = find_cluster_medoids(X_tr_u, clu)
                    anc = make_medoid_anchors(sel, y_tr[med_idx])
                else:
                    omap, _ = get_cluster_oracle_map(clu["labels"], y_tr, K, K)
                    anc = [(int(c), int(omap[c])) for c in sel]
                for m in methods:
                    if m == "FedCRAFT":
                        fgw = solve_cf_fgw_multistart(
                            clu["Dt"], dp_rel["D_deb"], clu["disp_t"], dp_rel["disp_deb"],
                            clu["priors"], dp_rel["priors_noisy"], alpha=0.10, tau=0.05,
                            noise_scale=float(np.median(dp_rel["sigma_per_class"])), anchors=anc,
                        )
                        cert = compute_stability_certificate(fgw, dp_rel)
                        tr = train_fedcraft_target_gpu(X_tr_std, X_te_std, clu, fgw, cert, dp_rel, num_classes=K, seed=sd, epochs=60)
                    else:
                        tr = run_baseline_method(m, X_tr_std, X_te_std, clu, dp_rel, num_classes=K, anchors=anc, seed=sd, epochs=60)
                    met = evaluate_predictions(y_te, tr["probs_test"], K)
                    sp_acc[m].append(met["accuracy"] * 100.0)
                    sp_ece[m].append(met["ece"])
            for m in methods:
                per_ds[dk][m]["acc"].append(float(np.mean(sp_acc[m])))
                per_ds[dk][m]["ece"].append(float(np.mean(sp_ece[m])))
        print(f"  Finished {dk}", flush=True)
    return {"protocol": protocol, "split_seeds": SPLIT_SEEDS_5, "run_seeds": RUN_SEEDS_3, "per_dataset": per_ds}


def run_table5_rect_medoid() -> dict:
    """Reproduce Table 5 right panel: rectangular C_t/K=1.2 single-medoid (5 seeds, zero oracle)."""
    print("\n=== TABLE 5 RIGHT: RECTANGULAR C_t/K=1.2 SINGLE-MEDOID (5 SEEDS, ZERO ORACLE) ===", flush=True)
    out = {}
    for dk in DS_KEYS:
        ds = load_benchmark(dk, 2026)
        K = ds["num_classes"]
        Ct = int(round(1.2 * K))
        X_tr_std, X_te_std, X_tr_u, _ = preprocess_target_local(ds["X_target_train"], ds["X_target_test"])
        y_tr, y_te = ds["y_target_train"], ds["y_target_test"]
        accs, covs = [], []
        for sd in SEEDS_5:
            dp_rel = dp_source_release(ds["X_source"], ds["y_source"], num_classes=K, eps=2.0, delta=1e-5, release_dim=256, seed=sd)
            clu = cluster_target_unlabeled(X_tr_u, n_clusters=Ct, use_knn_diffusion=True, knn_k=12, knn_steps=1, seed=sd)
            med_idx = find_cluster_medoids(X_tr_u, clu)
            sel = select_active_anchors_unlabeled(clu["Dt"], clu["counts"], 2)
            anc = make_medoid_anchors(sel, y_tr[med_idx])
            fgw = solve_cf_fgw_multistart(
                clu["Dt"], dp_rel["D_deb"], clu["disp_t"], dp_rel["disp_deb"],
                clu["priors"], dp_rel["priors_noisy"], alpha=0.10, tau=0.05, anchors=anc,
            )
            cert = compute_stability_certificate(fgw, dp_rel)
            tr = train_fedcraft_target_gpu(X_tr_std, X_te_std, clu, fgw, cert, dp_rel, num_classes=K, seed=sd, epochs=60)
            accs.append(evaluate_predictions(y_te, tr["probs_test"], K)["accuracy"] * 100.0)
            covs.append(100.0 * float(cert["accept_fraction"]))
        out[dk] = {"Ct": Ct, "acc_mean": round(float(np.mean(accs)), 2), "acc_std": round(float(np.std(accs)), 2), "accept_pct": round(float(np.mean(covs)), 1)}
        print(f"  {dk:8s}: {out[dk]}", flush=True)
    return out


def run_table6_gate_bootstrap() -> dict:
    """Reproduce Table 6: unified Eq. (10)(i) operational gate + seed-clustered bootstrap & Clopper-Pearson CIs."""
    print("\n=== TABLE 6: UNIFIED OPERATIONAL GATE + DUAL 95% CIs ===", flush=True)
    out = {"datasets": {}, "per_seed_counts": {}}
    for dk in DS_KEYS:
        ds = load_benchmark(dk, 2026)
        K = ds["num_classes"]
        X_tr_std, X_te_std, X_tr_u, _ = preprocess_target_local(ds["X_target_train"], ds["X_target_test"])
        y_tr, y_te = ds["y_target_train"], ds["y_target_test"]
        auto_accs, fb_accs, all_sc, all_ok, all_fl, seed_rows = [], [], [], [], [], []
        for sd in SEEDS_10:
            dp_rel = dp_source_release(ds["X_source"], ds["y_source"], num_classes=K, eps=2.0, delta=1e-5, release_dim=256, seed=sd)
            clu = cluster_target_unlabeled(X_tr_u, n_clusters=K, use_knn_diffusion=True, knn_k=12, knn_steps=1, seed=sd)
            omap, _ = get_cluster_oracle_map(clu["labels"], y_tr, K, K)
            sel = select_active_anchors_unlabeled(clu["Dt"], clu["counts"], 2)
            anc_set = set(int(c) for c in sel)
            anc = [(int(c), int(omap[c])) for c in sel]
            fgw = solve_cf_fgw_multistart(
                clu["Dt"], dp_rel["D_deb"], clu["disp_t"], dp_rel["disp_deb"],
                clu["priors"], dp_rel["priors_noisy"], alpha=0.10, tau=0.05,
                noise_scale=float(np.median(dp_rel["sigma_per_class"])), anchors=anc,
            )
            cert = compute_stability_certificate(fgw, dp_rel)
            tr_a = train_fedcraft_target_gpu(X_tr_std, X_te_std, clu, fgw, cert, dp_rel, num_classes=K, seed=sd, epochs=60)
            auto_accs.append(evaluate_predictions(y_te, tr_a["probs_test"], K)["accuracy"] * 100.0)
            tp = fp = wrong = acc_cnt = 0
            asgn_fb = fgw["assignment"].copy()
            cw_fb = cert["cluster_weights"].copy()
            for c in range(K):
                if c in anc_set:
                    continue
                is_ok = int(fgw["assignment"][c] == omap[c])
                is_acc = bool(cert["cluster_accepted"][c])
                all_sc.append(float(cert["cluster_scores"][c])); all_ok.append(is_ok); all_fl.append(int(is_acc))
                if not is_ok:
                    wrong += 1
                if is_acc:
                    acc_cnt += 1
                    if is_ok: tp += 1
                    else: fp += 1
                else:
                    asgn_fb[c] = int(omap[c]); cw_fb[c] = 1.0
            seed_rows.append([tp, fp, wrong, acc_cnt, K - len(anc_set)])
            fgw_fb = dict(fgw); fgw_fb["assignment"] = asgn_fb
            cert_fb = dict(cert); cert_fb["cluster_weights"] = cw_fb
            tr_f = train_fedcraft_target_gpu(X_tr_std, X_te_std, clu, fgw_fb, cert_fb, dp_rel, num_classes=K, seed=sd, epochs=60)
            fb_accs.append(evaluate_predictions(y_te, tr_f["probs_test"], K)["accuracy"] * 100.0)
        arr = np.array(seed_rows)
        tp, fp, wrong, acc_cnt, unanc = [int(x) for x in arr.sum(axis=0)]
        rng = np.random.default_rng(2026)
        bp, bf = [], []
        for _ in range(10000):
            s = arr[rng.integers(0, 10, size=10)].sum(axis=0)
            if s[3] > 0: bp.append(100.0 * s[0] / s[3])
            if s[2] > 0: bf.append(100.0 * s[1] / s[2])
        met = compute_selective_metrics(np.array(all_sc), np.array(all_ok), np.array(all_fl))
        out["datasets"][dk] = {
            "unanc": unanc, "wrong": wrong, "tp": tp, "fp": fp, "acc_cnt": acc_cnt, "abst": unanc - acc_cnt,
            "prec_pct": round(100.0 * tp / acc_cnt, 1),
            "prec_boot_ci": [round(float(np.percentile(bp, 2.5)), 1), round(float(np.percentile(bp, 97.5)), 1)],
            "prec_cp_ci": clopper_pearson_ci(tp, acc_cnt),
            "far_pct": round(100.0 * fp / wrong, 1) if wrong > 0 else None,
            "far_boot_ci": [round(float(np.percentile(bf, 2.5)), 1), round(float(np.percentile(bf, 97.5)), 1)] if wrong > 0 else None,
            "far_cp_ci": clopper_pearson_ci(fp, wrong) if wrong > 0 else None,
            "aurc": round(float(met["aurc"]), 3),
            "sel_auroc": round(float(met["sel_auroc"]), 3) if wrong > 0 else None,
            "auto_acc": round(float(np.mean(auto_accs)), 2),
            "fb_acc": round(float(np.mean(fb_accs)), 2),
        }
        out["per_seed_counts"][dk] = seed_rows
        print(f"  {dk:8s}: {out['datasets'][dk]}", flush=True)
    return out


def run_table7_noisy_medoid() -> dict:
    """Reproduce Table 7: multi-draw (3 draws x 10 seeds) 0/10/20% noisy single-medoid expert-review audit.

    Duplicate-medoid rule: when two actively queried cluster medoids share the same individual class label,
    only the first cluster is locked as a bijective anchor constraint (`locked_anc_set`); the second cluster
    remains unlocked in CF-FGW and participates normally in the selective gate, reusing its already-queried
    expert label if abstained without double-counting an extra query.
    """
    print("\n=== TABLE 7: MULTI-DRAW NOISY SINGLE-MEDOID AUDIT (0%, 10%, 20% ERR, CONSISTENT LOCKED-ANCHOR MASK) ===", flush=True)
    out = {}
    for dk in DS_KEYS:
        ds = load_benchmark(dk, 2026)
        K = ds["num_classes"]
        X_tr_std, X_te_std, X_tr_u, _ = preprocess_target_local(ds["X_target_train"], ds["X_target_test"])
        y_tr, y_te = ds["y_target_train"], ds["y_target_test"]
        n_tr = len(y_tr)
        out[dk] = {}
        for err_rate in [0.0, 0.10, 0.20]:
            draws = [0] if err_rate == 0.0 else [0, 1, 2]
            auto_all, fb_all = [], []
            anc_match, anc_tot = 0, 0
            abst_match, abst_tot = 0, 0
            dup_runs = 0
            total_queries = 0
            for dr in draws:
                for sd in SEEDS_10:
                    rng_e = np.random.default_rng(sd * 100 + dr * 17 + int(round(err_rate * 1000)))
                    dp_rel = dp_source_release(ds["X_source"], ds["y_source"], num_classes=K, eps=2.0, delta=1e-5, release_dim=256, seed=sd)
                    clu = cluster_target_unlabeled(X_tr_u, n_clusters=K, use_knn_diffusion=True, knn_k=12, knn_steps=1, seed=sd)
                    omap, _ = get_cluster_oracle_map(clu["labels"], y_tr, K, K)
                    med_idx = find_cluster_medoids(X_tr_u, clu)
                    med_lbl = y_tr[med_idx].copy()
                    for c in range(K):
                        if err_rate > 0.0 and rng_e.random() < err_rate:
                            choices = [k for k in range(K) if k != int(med_lbl[c])]
                            med_lbl[c] = int(rng_e.choice(choices))
                    sel = select_active_anchors_unlabeled(clu["Dt"], clu["counts"], 2)
                    queried_init = set(int(c) for c in sel)
                    anc = make_medoid_anchors(sel, med_lbl)
                    locked_anc_set = set(int(c) for c, _ in anc)
                    if len(locked_anc_set) < len(queried_init):
                        dup_runs += 1
                    for c in sel:
                        anc_tot += 1
                        if int(med_lbl[c]) == int(omap[c]):
                            anc_match += 1
                    fgw = solve_cf_fgw_multistart(
                        clu["Dt"], dp_rel["D_deb"], clu["disp_t"], dp_rel["disp_deb"],
                        clu["priors"], dp_rel["priors_noisy"], alpha=0.10, tau=0.05,
                        noise_scale=float(np.median(dp_rel["sigma_per_class"])), anchors=anc,
                    )
                    cert = compute_stability_certificate(fgw, dp_rel)
                    tr_a = train_fedcraft_target_gpu(X_tr_std, X_te_std, clu, fgw, cert, dp_rel, num_classes=K, seed=sd, epochs=60)
                    auto_all.append(evaluate_predictions(y_te, tr_a["probs_test"], K)["accuracy"] * 100.0)
                    asgn_fb = fgw["assignment"].copy()
                    cw_fb = cert["cluster_weights"].copy()
                    queried_all = set(queried_init)
                    for c in range(K):
                        if c not in locked_anc_set and not bool(cert["cluster_accepted"][c]):
                            asgn_fb[c] = int(med_lbl[c]); cw_fb[c] = 1.0
                            queried_all.add(int(c))
                            abst_tot += 1
                            if int(med_lbl[c]) == int(omap[c]):
                                abst_match += 1
                    total_queries += len(queried_all)
                    fgw_fb = dict(fgw); fgw_fb["assignment"] = asgn_fb
                    cert_fb = dict(cert); cert_fb["cluster_weights"] = cw_fb
                    tr_f = train_fedcraft_target_gpu(X_tr_std, X_te_std, clu, fgw_fb, cert_fb, dp_rel, num_classes=K, seed=sd, epochs=60)
                    fb_all.append(evaluate_predictions(y_te, tr_f["probs_test"], K)["accuracy"] * 100.0)
            n_runs = len(draws) * len(SEEDS_10)
            out[dk][f"err_{int(err_rate*100)}"] = {
                "auto_mean": round(float(np.mean(auto_all)), 2), "auto_std": round(float(np.std(auto_all)), 2),
                "fb_mean": round(float(np.mean(fb_all)), 2), "fb_std": round(float(np.std(fb_all)), 2),
                "anc_match": f"{anc_match}/{anc_tot}",
                "abst_match": f"{abst_match}/{abst_tot}",
                "dup_anchor_runs": dup_runs,
                "label_rate_pct": round(100.0 * (total_queries / n_runs) / n_tr, 2),
                "auto_runs": [round(x, 4) for x in auto_all],
                "fb_runs": [round(x, 4) for x in fb_all],
            }
        print(f"  {dk:8s}: err0={out[dk]['err_0']['auto_mean']}->{out[dk]['err_0']['fb_mean']} (dup={out[dk]['err_0']['dup_anchor_runs']}), err10={out[dk]['err_10']['auto_mean']}->{out[dk]['err_10']['fb_mean']} (dup={out[dk]['err_10']['dup_anchor_runs']}), err20={out[dk]['err_20']['auto_mean']}->{out[dk]['err_20']['fb_mean']} (dup={out[dk]['err_20']['dup_anchor_runs']})", flush=True)
    # Compute 4-dataset macro summaries across paired runs
    macro = {}
    for key in ["err_0", "err_10", "err_20"]:
        a_mat = np.mean([out[dk][key]["auto_runs"] for dk in DS_KEYS], axis=0)
        f_mat = np.mean([out[dk][key]["fb_runs"] for dk in DS_KEYS], axis=0)
        macro[key] = {
            "auto_mean": round(float(np.mean(a_mat)), 2),
            "auto_std": round(float(np.std(a_mat, ddof=1)), 2),
            "fb_mean": round(float(np.mean(f_mat)), 2),
            "fb_std": round(float(np.std(f_mat, ddof=1)), 2),
            "gain_mean": round(float(np.mean(f_mat - a_mat)), 2),
            "gain_std": round(float(np.std(f_mat - a_mat, ddof=1)), 2),
        }
    out["macro"] = macro
    print("  MACRO:", macro, flush=True)
    return out


def run_baseline_sensitivity() -> dict:
    """Zero-test-leakage baseline sensitivity sweep over tau in {0.02, 0.05, 0.10}, w_rel in {0.10, 0.22, 0.50},
    and unsupervised GW-objective selection on unlabeled D_t^tr for SFGW and DPPL-OT (10 seeds)."""
    print("\n=== BASELINE SENSITIVITY & UNSUPERVISED GW SELECTION (SFGW & DPPL-OT, 10 SEEDS) ===", flush=True)
    grid = [(tau, wr) for tau in (0.02, 0.05, 0.10) for wr in (0.10, 0.22, 0.50)]
    out = {}
    for bname in ("SFGW", "DPPL-OT"):
        grid_acc = {f"tau={t}_wrel={w}": [] for t, w in grid}
        grid_ece = {f"tau={t}_wrel={w}": [] for t, w in grid}
        unsup_acc, unsup_ece = [], []
        for dk in DS_KEYS:
            ds = load_benchmark(dk, 2026)
            K = ds["num_classes"]
            X_tr_std, X_te_std, X_tr_u, _ = preprocess_target_local(ds["X_target_train"], ds["X_target_test"])
            y_tr, y_te = ds["y_target_train"], ds["y_target_test"]
            for sd in SEEDS_10:
                dp_rel = dp_source_release(ds["X_source"], ds["y_source"], num_classes=K, eps=2.0, delta=1e-5, release_dim=256, seed=sd)
                clu = cluster_target_unlabeled(X_tr_u, n_clusters=K, use_knn_diffusion=True, knn_k=12, knn_steps=1, seed=sd)
                omap, _ = get_cluster_oracle_map(clu["labels"], y_tr, K, K)
                sel = select_active_anchors_unlabeled(clu["Dt"], clu["counts"], 2)
                anc = [(int(c), int(omap[c])) for c in sel]
                best_loss, best_m = float("inf"), None
                for t, w in grid:
                    res = run_baseline_method(bname, X_tr_std, X_te_std, clu, dp_rel, num_classes=K, anchors=anc, seed=sd, epochs=60, tau=t, w_rel=w)
                    met = evaluate_predictions(y_te, res["probs_test"], K)
                    grid_acc[f"tau={t}_wrel={w}"].append(met["accuracy"] * 100.0)
                    grid_ece[f"tau={t}_wrel={w}"].append(met["ece"])
                    if res["gw_loss"] is not None and res["gw_loss"] < best_loss:
                        best_loss, best_m = res["gw_loss"], met
                unsup_acc.append(best_m["accuracy"] * 100.0)
                unsup_ece.append(best_m["ece"])
        g_sum = {k: {"acc": round(float(np.mean(v)), 2), "ece": round(float(np.mean(grid_ece[k])), 3)} for k, v in grid_acc.items()}
        accs = [v["acc"] for v in g_sum.values()]
        eces = [v["ece"] for v in g_sum.values()]
        out[bname] = {
            "grid": g_sum,
            "acc_range": [min(accs), max(accs)],
            "ece_range": [min(eces), max(eces)],
            "unsupervised_gw_selected_acc": round(float(np.mean(unsup_acc)), 2),
            "unsupervised_gw_selected_ece": round(float(np.mean(unsup_ece)), 3),
        }
        print(f"  {bname}: acc_range={out[bname]['acc_range']}, ece_range={out[bname]['ece_range']}, unsup_gw={out[bname]['unsupervised_gw_selected_acc']}% ({out[bname]['unsupervised_gw_selected_ece']})", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description="FedCRAFT extended reproducibility audits.")
    parser.add_argument("--strict-and-rect", action="store_true")
    parser.add_argument("--matched-epoch-control", action="store_true")
    parser.add_argument("--refresh-fig3", action="store_true")
    parser.add_argument("--table4-single-medoid", action="store_true")
    parser.add_argument("--table5-five-splits", action="store_true")
    parser.add_argument("--table5-rect-medoid", action="store_true")
    parser.add_argument("--table6-gate-bootstrap", action="store_true")
    parser.add_argument("--table7-noisy-medoid", action="store_true")
    parser.add_argument("--baseline-sensitivity", action="store_true")
    parser.add_argument("--timing-benchmark", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)
    results = {}
    if args.all or args.strict_and_rect:
        results["strict_and_rect"] = run_strict_and_rect_audit()
    if args.all or args.refresh_fig3:
        results["fig3_showcase"] = refresh_fig3_showcase()
    if args.all or args.matched_epoch_control:
        results["matched_epoch_control"] = run_matched_epoch_control()
    if args.all or args.table4_single_medoid:
        results["table4_single_medoid"] = run_table4_single_medoid()
    if args.all or args.table5_five_splits:
        results["table3_five_splits_oracle"] = run_table5_five_splits("oracle")
        results["table5_five_splits_medoid"] = run_table5_five_splits("single_medoid")
    if args.all or args.table5_rect_medoid:
        results["table5_rect_medoid"] = run_table5_rect_medoid()
    if args.all or args.table6_gate_bootstrap:
        results["table6_gate_bootstrap"] = run_table6_gate_bootstrap()
    if args.all or args.table7_noisy_medoid:
        results["table7_noisy_medoid"] = run_table7_noisy_medoid()
    if args.all or args.baseline_sensitivity:
        results["baseline_sensitivity"] = run_baseline_sensitivity()
    if args.all or args.timing_benchmark:
        results["timing_benchmark"] = run_timing_benchmark()

    if results:
        out_path = os.path.join(MODELS_DIR, "extended_audits_summary.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
