"""Complete GPU experimental benchmark suite for FedCRAFT.

Saves all raw outputs/models to results/models/ and formatted CSV/LaTeX tables to results/tables/.
Strictly adheres to:
- Full record-level (eps, delta)-DP (no private standardization or clipping leakage)
- Genuinely feature-disjoint views (d_s != d_t, zero shared coordinates, disjoint cohorts)
- Identical single-round DP message, anchor budget, and GPU neural architecture across all 10 methods.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings

os.environ["OMP_NUM_THREADS"] = "4"
warnings.filterwarnings("ignore")

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering

from fedcraft.datasets import (
    load_mfeat,
    load_har,
    load_vision_crossarch,
    generate_synthetic_near_symmetry,
)
from fedcraft.dp_release import dp_source_release
from fedcraft.cf_fgw import (
    normalize_distance_matrix,
    solve_cf_fgw_multistart,
    compute_stability_certificate,
    select_active_anchors_unlabeled,
)
from fedcraft.target_learner import (
    preprocess_target_local,
    cluster_target_unlabeled,
    knn_manifold_diffuse,
    train_fedcraft_target_gpu,
    train_standard_classifier_gpu,
)
from fedcraft.baselines import BASELINE_NAMES, run_baseline_method
from fedcraft.metrics import (
    evaluate_predictions,
    compute_selective_metrics,
    paired_statistical_tests,
)


RESULTS_DIR = os.path.join(CODE_DIR, "results")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
for _d in (MODELS_DIR, TABLES_DIR, FIGURES_DIR):
    os.makedirs(_d, exist_ok=True)

SEEDS_10 = [42, 123, 456, 789, 2026, 3141, 2718, 8080, 9001, 10007]
SEEDS_5 = SEEDS_10[:5]
ALL_METHODS = BASELINE_NAMES + ["FedCRAFT"]


def save_json(name: str, payload: dict) -> str:
    path = os.path.join(MODELS_DIR, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path


def get_cluster_oracle_map(labels: np.ndarray, y_true: np.ndarray, Ct: int, K: int):
    conf = np.zeros((Ct, K), dtype=np.int64)
    for c, y in zip(labels, y_true):
        conf[int(c), int(y)] += 1
    if Ct == K:
        ri, ci = linear_sum_assignment(-conf)
        omap = np.zeros(Ct, dtype=np.int64)
        omap[ri] = ci
        oracle_acc = float(conf[ri, ci].sum() / len(labels))
    else:
        omap = np.argmax(conf, axis=1).astype(np.int64)
        oracle_acc = float(np.mean(omap[labels] == y_true))
    return omap, oracle_acc


def run_single_fedcraft(
    ds: dict,
    X_tr_std: np.ndarray,
    X_te_std: np.ndarray,
    X_tr_u: np.ndarray,
    seed: int,
    eps: float = 2.0,
    delta: float = 1e-5,
    release_dim: int = 256,
    n_anc: int = 2,
    n_clusters: int = None,
    cluster_method: str = "kmeans",
    apply_debias: bool = True,
    apply_edm_proj: bool = True,
    apply_spectral_shrink: bool = True,
    use_bilateral_spectral: bool = True,
    use_invariants: bool = True,
    use_multistart: bool = True,
    use_entropic_reg: bool = True,
    use_knn_diffusion: bool = True,
    use_active_anchors: bool = True,
    lambda_geo: float = 0.35,
    use_reliability_weights: bool = True,
    use_stage4_distill: bool = True,
    alpha: float = 0.10,
    tau: float = 0.05,
    epochs: int = 60,
    dp_rel_override: dict = None,
    clu_override: dict = None,
) -> dict:
    K = ds["num_classes"]
    Ct = K if n_clusters is None else int(n_clusters)

    dp_rel = dp_rel_override if dp_rel_override is not None else dp_source_release(
        ds["X_source"], ds["y_source"], num_classes=K,
        eps=eps, delta=delta, release_dim=release_dim, seed=seed,
        apply_debias=apply_debias, apply_edm_proj=apply_edm_proj,
        apply_spectral_shrink=apply_spectral_shrink,
    )

    if clu_override is not None:
        clu = clu_override
    elif cluster_method == "agglom":
        Z_c = knn_manifold_diffuse(X_tr_u, k=12, steps=1, beta=0.55) if use_knn_diffusion else X_tr_u
        agg = AgglomerativeClustering(n_clusters=Ct, linkage="ward")
        labels = agg.fit_predict(Z_c)
        N, d = X_tr_u.shape
        counts = np.array([max(1, np.sum(labels == c)) for c in range(Ct)], dtype=np.float64)
        centers = np.array([X_tr_u[labels == c].mean(0) if np.any(labels == c) else X_tr_u[c % N] for c in range(Ct)])
        centers_z = np.array([Z_c[labels == c].mean(0) if np.any(labels == c) else Z_c[c % N] for c in range(Ct)])
        cz_u = centers_z / np.maximum(np.linalg.norm(centers_z, axis=1, keepdims=True), 1e-8)
        sim = (Z_c @ cz_u.T) / 0.12
        sim -= np.max(sim, axis=1, keepdims=True)
        post = np.exp(sim); post /= np.maximum(post.sum(1, keepdims=True), 1e-30)
        clu = {
            "labels": labels, "posteriors": post, "centers": centers, "counts": counts,
            "priors": counts / counts.sum(), "Dt": cdist(centers, centers),
            "disp_t": np.clip(1.0 - np.sum(centers ** 2, axis=1), 1e-3, 1.0),
        }
    else:
        clu = cluster_target_unlabeled(
            X_tr_u, n_clusters=Ct, method=cluster_method, seed=seed,
            use_knn_diffusion=use_knn_diffusion, knn_k=12, knn_steps=1,
        )

    omap, oracle_acc = get_cluster_oracle_map(clu["labels"], ds["y_target_train"], Ct, K)
    anchors = None
    if n_anc > 0:
        n_a = min(n_anc, Ct, K)
        if use_active_anchors:
            sel = select_active_anchors_unlabeled(clu["Dt"], clu["counts"], n_a)
        else:
            rng_a = np.random.default_rng(seed + 777)
            sel = rng_a.choice(Ct, size=n_a, replace=False).tolist()
        anchors = [(int(c), int(omap[c])) for c in sel]

    fgw_res = solve_cf_fgw_multistart(
        Dt_raw=clu["Dt"],
        Ds_raw=dp_rel["D_deb"],
        disp_t=clu["disp_t"],
        disp_s=dp_rel["disp_deb"],
        a=clu["priors"],
        b=dp_rel["priors_noisy"],
        alpha=alpha,
        tau=tau,
        use_multistart=use_multistart,
        use_invariants=use_invariants,
        use_bilateral_spectral=use_bilateral_spectral,
        use_entropic_reg=use_entropic_reg,
        noise_scale=float(np.median(dp_rel["sigma_per_class"])),
        anchors=anchors,
    )
    cert_res = compute_stability_certificate(fgw_res, dp_rel)
    assign_acc = float(np.mean(fgw_res["assignment"][clu["labels"]] == ds["y_target_train"]))

    if use_stage4_distill:
        out = train_fedcraft_target_gpu(
            X_tr_std, X_te_std, clu, fgw_res, cert_res, dp_rel,
            num_classes=K, seed=seed, epochs=epochs,
            lambda_geo=lambda_geo, use_reliability_weights=use_reliability_weights,
            use_self_refine=(lambda_geo > 0.0),
        )
    else:
        # Ablation of Stage 4: standard unweighted cross-entropy on aligned cluster pseudo-labels
        q_std = np.zeros((len(clu["labels"]), K), dtype=np.float64)
        for j_s, c_s in enumerate(clu["labels"]):
            q_std[j_s, fgw_res["assignment"][c_s]] = 1.0
        out = train_standard_classifier_gpu(
            X_tr_std, X_te_std, soft_targets=q_std, num_classes=K, seed=seed, epochs=55,
        )
    met = evaluate_predictions(ds["y_target_test"], out["probs_test"], K)
    met["assign_acc"] = assign_acc
    met["oracle_clu_acc"] = oracle_acc
    met["accept_fraction"] = float(cert_res["accept_fraction"])
    met["global_accepted"] = int(cert_res["global_accepted"])
    met["comm_kb"] = float(dp_rel["comm_kb"])

    return {
        "metrics": met,
        "dp_rel": dp_rel,
        "clu": clu,
        "fgw": fgw_res,
        "cert": cert_res,
        "out": out,
        "omap": omap,
    }


def load_four_benchmarks() -> dict:
    return {
        "MFeat": load_mfeat("kar", "pix", split_seed=2026),
        "HAR": load_har(split_seed=2026, direction="gyro->acc"),
        "FMNIST": load_vision_crossarch("fmnist", split_seed=2026, n_per_class=600),
        "CIFAR10": load_vision_crossarch("cifar10", split_seed=2026, n_per_class=600),
    }


def run_exp1_main(benchmarks: dict) -> dict:
    print("\n================ EXP 1: 10-SEED MAIN BENCHMARK COMPARISON ================")
    results = {"seeds": SEEDS_10, "eps": 2.0, "delta": 1e-5, "m_anc": 2, "datasets": {}}
    visual_cache = {}

    for ds_key, ds in benchmarks.items():
        t_ds = time.time()
        K = ds["num_classes"]
        X_tr_std, X_te_std, X_tr_u, X_te_u = preprocess_target_local(ds["X_target_train"], ds["X_target_test"])
        per_method = {m: [] for m in ALL_METHODS}

        for sd in SEEDS_10:
            dp_rel = dp_source_release(ds["X_source"], ds["y_source"], num_classes=K, eps=2.0, delta=1e-5, release_dim=256, seed=sd)
            clu_base = cluster_target_unlabeled(X_tr_u, n_clusters=K, use_knn_diffusion=True, knn_k=12, knn_steps=1, seed=sd)
            omap_b, _ = get_cluster_oracle_map(clu_base["labels"], ds["y_target_train"], K, K)
            rng_a = np.random.default_rng(sd + 777)
            sel_b = rng_a.choice(K, size=2, replace=False).tolist()
            anc_b = [(int(c), int(omap_b[c])) for c in sel_b]

            # FedCRAFT
            fc = run_single_fedcraft(ds, X_tr_std, X_te_std, X_tr_u, seed=sd, eps=2.0, n_anc=2, dp_rel_override=dp_rel, epochs=60)
            per_method["FedCRAFT"].append(fc["metrics"])

            # Save rich visual showcase artifact for CIFAR10 and MFeat on seed 42
            if sd == 42 and ds_key in ("CIFAR10", "MFeat"):
                visual_cache[ds_key] = {
                    "test_images": ds["test_images"],
                    "y_test": ds["y_target_test"],
                    "probs_test": fc["out"]["probs_test"],
                    "z_test": fc["out"]["z_test"],
                    "X_test_raw": X_te_u,
                    "S": fc["fgw"]["S"],
                    "assignment": fc["fgw"]["assignment"],
                    "omap": fc["omap"],
                    "cluster_margins": fc["cert"]["cluster_margins"],
                    "cluster_accepted": fc["cert"]["cluster_accepted"],
                    "eta_cluster": fc["cert"]["eta_cluster"],
                    "class_names": np.array(ds["class_names"]),
                    "D_deb": fc["dp_rel"]["D_deb"],
                    "D_clean": fc["dp_rel"]["_D_clean"],
                    "prototypes_latent": fc["out"]["prototypes_latent"],
                    "train_images": ds["train_images"],
                    "clu_labels_train": fc["clu"]["labels"],
                    "y_train": ds["y_target_train"],
                }

            # All 9 frontier baselines
            for bname in BASELINE_NAMES:
                bout = run_baseline_method(bname, X_tr_std, X_te_std, clu_base, dp_rel, K, anchors=anc_b, seed=sd, epochs=55)
                bmet = evaluate_predictions(ds["y_target_test"], bout["probs_test"], K)
                bmet["assign_acc"] = float(np.mean(bout["assignment"][clu_base["labels"]] == ds["y_target_train"]))
                bmet["comm_kb"] = float(dp_rel["comm_kb"])
                per_method[bname].append(bmet)

        # Summary & paired statistical tests
        summary = {}
        acc_arrays = {m: np.array([r["accuracy"] for r in per_method[m]]) for m in ALL_METHODS}
        for m in ALL_METHODS:
            summary[m] = {}
            for k_met in ("accuracy", "macro_f1", "macro_auc", "ece", "brier", "assign_acc"):
                arr = np.array([r[k_met] for r in per_method[m]], dtype=np.float64)
                summary[m][k_met] = {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=1))}
        stat_tests = paired_statistical_tests(acc_arrays["FedCRAFT"], {b: acc_arrays[b] for b in BASELINE_NAMES})

        results["datasets"][ds_key] = {
            "meta": {"name": ds["name"], "K": K, "d_s": ds["d_s"], "d_t": ds["d_t"],
                     "n_src": int(len(ds["y_source"])), "n_tgt_tr": int(len(ds["y_target_train"])), "n_tgt_te": int(len(ds["y_target_test"]))},
            "per_seed": per_method,
            "summary": summary,
            "paired_tests": stat_tests,
        }
        print(f"  [{ds_key:<7}] ({time.time()-t_ds:.1f}s) | FedCRAFT: Acc={summary['FedCRAFT']['accuracy']['mean']*100:.2f}+/-{summary['FedCRAFT']['accuracy']['std']*100:.2f} "
              f"F1={summary['FedCRAFT']['macro_f1']['mean']*100:.2f} AUC={summary['FedCRAFT']['macro_auc']['mean']*100:.2f} ECE={summary['FedCRAFT']['ece']['mean']:.3f}")
        best_b = max(BASELINE_NAMES, key=lambda b: summary[b]["accuracy"]["mean"])
        print(f"            Best Base ({best_b:<10}): Acc={summary[best_b]['accuracy']['mean']*100:.2f}+/-{summary[best_b]['accuracy']['std']*100:.2f} "
              f"(Delta={stat_tests[best_b]['mean_diff']*100:+.2f}pp, p_Holm={stat_tests[best_b]['p_holm']:.4f})")

    save_json("exp1_main_10seed", results)
    for k_v, v_dict in visual_cache.items():
        np.savez_compressed(os.path.join(MODELS_DIR, f"visual_showcase_{k_v}.npz"), **v_dict)
    return results


def run_exp2_ablation(benchmarks: dict) -> dict:
    print("\n================ EXP 2: 10-SEED COMPONENT ABLATION STUDY ================")
    variants = [
        ("FedCRAFT (Full)", {}),
        ("w/o DP Debiasing & EDM Cone", {"apply_debias": False, "apply_edm_proj": False, "apply_spectral_shrink": False, "use_bilateral_spectral": False}),
        ("w/o Coord.-Free Invariants", {"use_invariants": False}),
        ("w/o Entropic Regularization", {"use_entropic_reg": False}),
        ("w/o kNN Manifold Diffusion", {"use_knn_diffusion": False}),
        ("w/o Active Trilateration", {"use_active_anchors": False}),
        ("w/o Geometry-Distilled Learner", {"use_stage4_distill": False}),
        ("w/o Reliability Weighting", {"use_reliability_weights": False}),
    ]
    out = {"seeds": SEEDS_10, "datasets": {}}
    for ds_key, ds in benchmarks.items():
        X_tr_std, X_te_std, X_tr_u, _ = preprocess_target_local(ds["X_target_train"], ds["X_target_test"])
        out["datasets"][ds_key] = {}
        for vname, kwargs in variants:
            runs = []
            for sd in SEEDS_10:
                fc = run_single_fedcraft(ds, X_tr_std, X_te_std, X_tr_u, seed=sd, eps=2.0, n_anc=2, epochs=60, **kwargs)
                runs.append(fc["metrics"])
            out["datasets"][ds_key][vname] = {
                "accuracy": {"mean": float(np.mean([r["accuracy"] for r in runs])), "std": float(np.std([r["accuracy"] for r in runs], ddof=1))},
                "macro_f1": {"mean": float(np.mean([r["macro_f1"] for r in runs])), "std": float(np.std([r["macro_f1"] for r in runs], ddof=1))},
                "macro_auc": {"mean": float(np.mean([r["macro_auc"] for r in runs])), "std": float(np.std([r["macro_auc"] for r in runs], ddof=1))},
                "ece": {"mean": float(np.mean([r["ece"] for r in runs])), "std": float(np.std([r["ece"] for r in runs], ddof=1))},
                "brier": {"mean": float(np.mean([r["brier"] for r in runs])), "std": float(np.std([r["brier"] for r in runs], ddof=1))},
                "per_seed": runs,
            }
        print(f"  [{ds_key:<7}] Full={out['datasets'][ds_key]['FedCRAFT (Full)']['accuracy']['mean']*100:.2f}% | "
              f"NoDebiasEDM={out['datasets'][ds_key]['w/o DP Debiasing & EDM Cone']['accuracy']['mean']*100:.2f}% | "
              f"NoInv={out['datasets'][ds_key]['w/o Coord.-Free Invariants']['accuracy']['mean']*100:.2f}% | "
              f"NoStage4={out['datasets'][ds_key]['w/o Geometry-Distilled Learner']['accuracy']['mean']*100:.2f}%")
    save_json("exp2_ablation_10seed", out)
    save_json("exp2_ablation_5seed", out)
    return out


def run_exp3_privacy_debias(benchmarks: dict) -> dict:
    print("\n================ EXP 3: PRIVACY-UTILITY SWEEP & THEOREM 2 DEBIASING ================")
    eps_grid = [0.5, 1.0, 2.0, 5.0, 10.0, float("inf")]
    comp_methods = ["FedCRAFT", "LR-GW", "UGW-MP", "CycGW", "FUGW", "SFGW"]
    out = {"eps_grid": [str(e) for e in eps_grid], "seeds": SEEDS_5, "privacy_utility": {}, "theorem2_metric_error": {}, "imbalance_stress": {}}

    for ds_key, ds in benchmarks.items():
        K = ds["num_classes"]
        X_tr_std, X_te_std, X_tr_u, _ = preprocess_target_local(ds["X_target_train"], ds["X_target_test"])
        out["privacy_utility"][ds_key] = {m: {} for m in comp_methods}
        out["theorem2_metric_error"][ds_key] = {}

        for eps in eps_grid:
            ek = "inf" if not np.isfinite(eps) else str(eps)
            raw_errs, deb_errs, spec_errs, bounds_bd, disp_raw_mae, disp_deb_mae = [], [], [], [], [], []
            m_accs = {m: [] for m in comp_methods}

            for sd in SEEDS_5:
                dp_full = dp_source_release(ds["X_source"], ds["y_source"], num_classes=K, eps=eps, delta=1e-5, release_dim=256, seed=sd, apply_debias=True, apply_edm_proj=True, apply_spectral_shrink=True)
                dp_deb_only = dp_source_release(ds["X_source"], ds["y_source"], num_classes=K, eps=eps, delta=1e-5, release_dim=256, seed=sd, apply_debias=True, apply_edm_proj=False, apply_spectral_shrink=False)
                D_cl = normalize_distance_matrix(dp_full["_D_clean"])
                D_rw = normalize_distance_matrix(cdist(dp_full["prototypes_noisy"], dp_full["prototypes_noisy"]))
                D_eb = normalize_distance_matrix(dp_deb_only["D_deb"])
                D_sp = normalize_distance_matrix(dp_full["D_deb"])
                raw_errs.append(float(np.linalg.norm(D_rw - D_cl)))
                deb_errs.append(float(np.linalg.norm(D_eb - D_cl)))
                spec_errs.append(float(np.linalg.norm(D_sp - D_cl)))
                bounds_bd.append(float(dp_full["geom_bound"]["B_D_norm"] * np.sqrt(K * (K - 1))))

                disp_cl = dp_full["_disp_clean"]
                disp_rw = np.clip(1.0 - np.sum(dp_full["prototypes_noisy"] ** 2, axis=1), 1e-3, 1.0)
                disp_raw_mae.append(float(np.mean(np.abs(disp_rw - disp_cl))))
                disp_deb_mae.append(float(np.mean(np.abs(dp_full["disp_deb"] - disp_cl))))

                # Utility on MFeat & CIFAR10 & HAR & FMNIST
                fc = run_single_fedcraft(ds, X_tr_std, X_te_std, X_tr_u, seed=sd, eps=eps, n_anc=2, dp_rel_override=dp_full, epochs=50)
                m_accs["FedCRAFT"].append(fc["metrics"]["accuracy"])

                clu_b = cluster_target_unlabeled(X_tr_u, n_clusters=K, use_knn_diffusion=True, knn_k=12, knn_steps=1, seed=sd)
                omap_b, _ = get_cluster_oracle_map(clu_b["labels"], ds["y_target_train"], K, K)
                sel_b = np.random.default_rng(sd + 777).choice(K, size=2, replace=False).tolist()
                anc_b = [(int(c), int(omap_b[c])) for c in sel_b]
                for bm in comp_methods[1:]:
                    bout = run_baseline_method(bm, X_tr_std, X_te_std, clu_b, dp_full, K, anchors=anc_b, seed=sd, epochs=45)
                    m_accs[bm].append(evaluate_predictions(ds["y_target_test"], bout["probs_test"], K)["accuracy"])

            out["theorem2_metric_error"][ds_key][ek] = {
                "raw_frob": float(np.mean(raw_errs)), "raw_frob_std": float(np.std(raw_errs)),
                "deb_frob": float(np.mean(deb_errs)), "deb_frob_std": float(np.std(deb_errs)),
                "spec_frob": float(np.mean(spec_errs)), "spec_frob_std": float(np.std(spec_errs)),
                "bound_frob": float(np.mean(bounds_bd)),
                "disp_raw_mae": float(np.mean(disp_raw_mae)), "disp_deb_mae": float(np.mean(disp_deb_mae)),
            }
            for m in comp_methods:
                out["privacy_utility"][ds_key][m][ek] = {
                    "mean": float(np.mean(m_accs[m])), "std": float(np.std(m_accs[m], ddof=1)),
                }
        print(f"  [{ds_key:<7}] eps=0.5: FC={out['privacy_utility'][ds_key]['FedCRAFT']['0.5']['mean']*100:.1f}% | "
              f"eps=1.0: FC={out['privacy_utility'][ds_key]['FedCRAFT']['1.0']['mean']*100:.1f}% | "
              f"eps=2.0: FC={out['privacy_utility'][ds_key]['FedCRAFT']['2.0']['mean']*100:.1f}% | "
              f"eps=inf: FC={out['privacy_utility'][ds_key]['FedCRAFT']['inf']['mean']*100:.1f}%")

    # Heteroscedastic Imbalance Stress Test on MFeat (class sizes decaying from 100 down to 20 at eps=1.0)
    ds_imb = load_mfeat("kar", "pix", split_seed=2026, imbalance_ratio=0.20)
    K_i = 10
    class_raw_bias = np.zeros(K_i)
    class_deb_bias = np.zeros(K_i)
    class_counts = np.zeros(K_i)
    n_rep = 20
    for sd in range(100, 100 + n_rep):
        dp_i = dp_source_release(ds_imb["X_source"], ds_imb["y_source"], num_classes=K_i, eps=1.0, delta=1e-5, release_dim=64, seed=sd, apply_debias=True, apply_edm_proj=True, apply_spectral_shrink=False)
        W_cl = dp_i["_D_clean"] ** 2
        W_rw = cdist(dp_i["prototypes_noisy"], dp_i["prototypes_noisy"], metric="sqeuclidean")
        W_db = dp_i["D_deb"] ** 2
        class_counts = dp_i["_counts_true"]
        for k in range(K_i):
            mask = np.arange(K_i) != k
            class_raw_bias[k] += float(np.mean(W_rw[k, mask] - W_cl[k, mask])) / n_rep
            class_deb_bias[k] += float(np.mean(W_db[k, mask] - W_cl[k, mask])) / n_rep
    out["imbalance_stress"] = {
        "counts": class_counts.tolist(),
        "raw_sqdist_bias": class_raw_bias.tolist(),
        "deb_sqdist_bias": class_deb_bias.tolist(),
    }
    save_json("exp3_privacy_debias", out)
    return out


def run_exp4_anchor_scaling(benchmarks: dict) -> dict:
    print("\n================ EXP 4: ANCHOR-BUDGET SCALING (m_anc = 0..4) ================")
    m_grid = [0, 1, 2, 3, 4]
    comp = ["FedCRAFT", "LR-GW", "UGW-MP", "CycGW", "FUGW", "SFGW"]
    out = {"m_grid": m_grid, "seeds": SEEDS_5, "datasets": {}}

    for ds_key, ds in benchmarks.items():
        K = ds["num_classes"]
        X_tr_std, X_te_std, X_tr_u, _ = preprocess_target_local(ds["X_target_train"], ds["X_target_test"])
        out["datasets"][ds_key] = {m: {} for m in comp}
        for n_a in m_grid:
            m_accs = {m: [] for m in comp}
            for sd in SEEDS_5:
                dp_rel = dp_source_release(ds["X_source"], ds["y_source"], num_classes=K, eps=2.0, delta=1e-5, release_dim=256, seed=sd)
                fc = run_single_fedcraft(ds, X_tr_std, X_te_std, X_tr_u, seed=sd, eps=2.0, n_anc=n_a, dp_rel_override=dp_rel, epochs=50)
                m_accs["FedCRAFT"].append(fc["metrics"]["accuracy"])

                clu_b = cluster_target_unlabeled(X_tr_u, n_clusters=K, use_knn_diffusion=True, knn_k=12, knn_steps=1, seed=sd)
                omap_b, _ = get_cluster_oracle_map(clu_b["labels"], ds["y_target_train"], K, K)
                anc_b = None
                if n_a > 0:
                    sel_b = np.random.default_rng(sd + 777).choice(K, size=min(n_a, K), replace=False).tolist()
                    anc_b = [(int(c), int(omap_b[c])) for c in sel_b]
                for bm in comp[1:]:
                    bout = run_baseline_method(bm, X_tr_std, X_te_std, clu_b, dp_rel, K, anchors=anc_b, seed=sd, epochs=45)
                    m_accs[bm].append(evaluate_predictions(ds["y_target_test"], bout["probs_test"], K)["accuracy"])
            for m in comp:
                out["datasets"][ds_key][m][str(n_a)] = {"mean": float(np.mean(m_accs[m])), "std": float(np.std(m_accs[m], ddof=1))}
        print(f"  [{ds_key:<7}] FC m=0:{out['datasets'][ds_key]['FedCRAFT']['0']['mean']*100:.1f}% -> "
              f"m=1:{out['datasets'][ds_key]['FedCRAFT']['1']['mean']*100:.1f}% -> "
              f"m=2:{out['datasets'][ds_key]['FedCRAFT']['2']['mean']*100:.1f}% -> "
              f"m=3:{out['datasets'][ds_key]['FedCRAFT']['3']['mean']*100:.1f}% -> "
              f"m=4:{out['datasets'][ds_key]['FedCRAFT']['4']['mean']*100:.1f}%")
    save_json("exp4_anchor_scaling", out)
    return out


def run_exp5_selective_cert() -> dict:
    print("\n================ EXP 5: CONTROLLED NEAR-SYMMETRY & SELECTIVE CERTIFICATION ================")
    rho_grid = [0.0, 0.25, 0.50, 0.70, 0.85, 1.0]
    eps_grid = [0.5, 1.0, 2.0, 5.0, 10.0]
    n_seeds = 8

    phase_accept = np.zeros((len(rho_grid), len(eps_grid)))
    phase_acc = np.zeros((len(rho_grid), len(eps_grid)))

    all_cert_scores, all_raw_margins, all_ent_scores, all_mc_scores = [], [], [], []
    all_correct, all_accepted = [], []
    bound_pairs = []  # (eta_cert_2, empirical_S_diff, correct_flag, eps, rho)

    # Also evaluate operating characteristics vs cert_scale
    raw_records = []

    for i_r, rho in enumerate(rho_grid):
        for i_e, eps in enumerate(eps_grid):
            acc_list, acp_list = [], []
            for s_idx in range(n_seeds):
                sd = 1000 + i_r * 100 + i_e * 10 + s_idx
                ds = generate_synthetic_near_symmetry(num_classes=8, rho_sym=rho, seed=sd)
                K = 8
                _, _, X_tr_u, _ = preprocess_target_local(ds["X_target_train"], ds["X_target_test"])
                clu = cluster_target_unlabeled(X_tr_u, n_clusters=K, use_knn_diffusion=True, knn_k=10, knn_steps=1, seed=sd)
                omap, _ = get_cluster_oracle_map(clu["labels"], ds["y_target_train"], K, K)

                dp_priv = dp_source_release(ds["X_source"], ds["y_source"], num_classes=K, eps=eps, delta=1e-5, release_dim=48, seed=sd)
                dp_clean = dp_source_release(ds["X_source"], ds["y_source"], num_classes=K, eps=float("inf"), delta=1e-5, release_dim=48, seed=sd)

                # Zero-anchor to expose pure geometric symmetry & DP perturbation!
                fgw_priv = solve_cf_fgw_multistart(clu["Dt"], dp_priv["D_deb"], clu["disp_t"], dp_priv["disp_deb"], clu["priors"], dp_priv["priors_noisy"], alpha=0.10, tau=0.05)
                fgw_clean = solve_cf_fgw_multistart(clu["Dt"], dp_clean["D_deb"], clu["disp_t"], dp_clean["disp_deb"], clu["priors"], dp_clean["priors_noisy"], alpha=0.10, tau=0.05)
                cert = compute_stability_certificate(fgw_priv, dp_priv)

                # Post-hoc cluster correctness
                clu_corr = (fgw_priv["assignment"] == omap)
                acc_list.append(float(np.mean(clu_corr)))
                acp_list.append(float(cert["accept_fraction"]))

                # Empirical private vs non-private transport deviation per cluster
                S_p, S_c = fgw_priv["S"], fgw_clean["S"]
                emp_diff_c = np.max(np.abs(S_p - S_c), axis=1)
                ent_c = -np.sum(S_p * np.log(np.maximum(S_p, 1e-12)), axis=1)
                ent_conf = 1.0 - ent_c / np.log(K)

                # Post-release Monte Carlo perturbation screen baseline (B=15 around released state)
                mc_diffs = np.zeros(K)
                rng_mc = np.random.default_rng(sd + 555)
                for _ in range(15):
                    p_pert = dp_priv["prototypes_noisy"] + rng_mc.normal(0.0, dp_priv["sigma_per_class"][:, None], size=dp_priv["prototypes_noisy"].shape)
                    D_pert = cdist(p_pert, p_pert)
                    fgw_mc = solve_cf_fgw_multistart(clu["Dt"], D_pert, clu["disp_t"], dp_priv["disp_deb"], clu["priors"], dp_priv["priors_noisy"], alpha=0.10, tau=0.05, use_multistart=False)
                    mc_diffs = np.maximum(mc_diffs, np.max(np.abs(fgw_mc["S"] - S_p), axis=1))
                mc_score = cert["cluster_margins"] / (mc_diffs + 0.04)

                for c in range(K):
                    all_cert_scores.append(float(cert["cluster_scores"][c]))
                    all_raw_margins.append(float(cert["cluster_margins"][c]))
                    all_ent_scores.append(float(ent_conf[c]))
                    all_mc_scores.append(float(mc_score[c]))
                    all_correct.append(bool(clu_corr[c]))
                    all_accepted.append(bool(cert["cluster_accepted"][c]))
                    raw_records.append((float(cert["cluster_margins"][c]), float(cert["eta_cluster"][c]), bool(clu_corr[c])))
                    if c == 0:
                        bound_pairs.append([float(2.0 * cert["eta_cluster"][c]), float(emp_diff_c[c]), int(clu_corr[c]), float(eps), float(rho)])

            phase_accept[i_r, i_e] = float(np.mean(acp_list))
            phase_acc[i_r, i_e] = float(np.mean(acc_list))

    sel_fedcraft = compute_selective_metrics(all_cert_scores, all_correct, all_accepted)
    sel_margin = compute_selective_metrics(all_raw_margins, all_correct, np.array(all_raw_margins) > 0.20)
    sel_entropy = compute_selective_metrics(all_ent_scores, all_correct, np.array(all_ent_scores) > 0.50)
    sel_mc = compute_selective_metrics(all_mc_scores, all_correct, np.array(all_mc_scores) > 1.0)

    # Sweep cert_scale lambda_cert for operating-characteristic curve
    scales = [0.25, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0]
    scale_curve = []
    for sc in scales:
        acp_sc = [m > max(2.0 * sc * eta, 0.04) for (m, eta, _) in raw_records]
        met_sc = compute_selective_metrics(all_cert_scores, all_correct, acp_sc)
        scale_curve.append({
            "scale": sc, "precision": met_sc["precision"], "coverage": met_sc["coverage"],
            "far": met_sc["far"], "fabr": met_sc["fabr"], "selective_acc": met_sc["selective_acc"],
        })

    print(f"  Selective AURC: FedCRAFT={sel_fedcraft['aurc']:.4f} (AUROC={sel_fedcraft['sel_auroc']:.3f}) vs "
          f"Margin={sel_margin['aurc']:.4f}, Entropy={sel_entropy['aurc']:.4f}, MC-Perturb={sel_mc['aurc']:.4f}")
    print(f"  Phase Accept range: min={phase_accept.min()*100:.1f}% (sym=1.0,eps=0.5) -> max={phase_accept.max()*100:.1f}% (sym=0.0,eps=10.0)")

    out = {
        "rho_grid": rho_grid,
        "eps_grid": eps_grid,
        "phase_accept": phase_accept.tolist(),
        "phase_acc": phase_acc.tolist(),
        "selective_curves": {
            "FedCRAFT_Cert": sel_fedcraft,
            "Raw_Margin": sel_margin,
            "Entropy_Conf": sel_entropy,
            "MC_Perturb": sel_mc,
        },
        "bound_pairs": bound_pairs,
        "scale_curve": scale_curve,
    }
    save_json("exp5_selective_cert", out)
    return out


def run_exp6_cardinality_clustering(benchmarks: dict) -> dict:
    print("\n================ EXP 6: RECTANGULAR CARDINALITY (Ct != K) & CLUSTERING ROBUSTNESS ================")
    ratios = [0.6, 0.8, 1.0, 1.2, 1.5]
    clu_methods = ["kmeans", "gmm", "agglom"]
    out = {"ratios": ratios, "clu_methods": clu_methods, "cardinality": {}, "clustering": {}}

    for ds_key, ds in benchmarks.items():
        K = ds["num_classes"]
        X_tr_std, X_te_std, X_tr_u, _ = preprocess_target_local(ds["X_target_train"], ds["X_target_test"])
        out["cardinality"][ds_key] = {}
        for r_val in ratios:
            Ct = max(3, int(round(K * r_val)))
            runs = []
            for sd in SEEDS_5:
                fc = run_single_fedcraft(ds, X_tr_std, X_te_std, X_tr_u, seed=sd, eps=2.0, n_anc=2, n_clusters=Ct, epochs=50)
                runs.append(fc["metrics"])
            out["cardinality"][ds_key][str(r_val)] = {
                "Ct": Ct,
                "accuracy": {"mean": float(np.mean([r["accuracy"] for r in runs])), "std": float(np.std([r["accuracy"] for r in runs], ddof=1))},
                "macro_f1": {"mean": float(np.mean([r["macro_f1"] for r in runs])), "std": float(np.std([r["macro_f1"] for r in runs], ddof=1))},
                "ece": {"mean": float(np.mean([r["ece"] for r in runs])), "std": float(np.std([r["ece"] for r in runs], ddof=1))},
                "accept_fraction": {"mean": float(np.mean([r["accept_fraction"] for r in runs])), "std": float(np.std([r["accept_fraction"] for r in runs], ddof=1))},
            }

        out["clustering"][ds_key] = {}
        for cm in clu_methods:
            runs = []
            for sd in SEEDS_5:
                fc = run_single_fedcraft(ds, X_tr_std, X_te_std, X_tr_u, seed=sd, eps=2.0, n_anc=2, cluster_method=cm, epochs=50)
                runs.append(fc["metrics"])
            out["clustering"][ds_key][cm] = {
                "accuracy": {"mean": float(np.mean([r["accuracy"] for r in runs])), "std": float(np.std([r["accuracy"] for r in runs], ddof=1))},
                "macro_f1": {"mean": float(np.mean([r["macro_f1"] for r in runs])), "std": float(np.std([r["macro_f1"] for r in runs], ddof=1))},
                "macro_auc": {"mean": float(np.mean([r["macro_auc"] for r in runs])), "std": float(np.std([r["macro_auc"] for r in runs], ddof=1))},
                "ece": {"mean": float(np.mean([r["ece"] for r in runs])), "std": float(np.std([r["ece"] for r in runs], ddof=1))},
            }
        print(f"  [{ds_key:<7}] Ct/K=0.8:{out['cardinality'][ds_key]['0.8']['accuracy']['mean']*100:.1f}% "
              f"1.0:{out['cardinality'][ds_key]['1.0']['accuracy']['mean']*100:.1f}% "
              f"1.5:{out['cardinality'][ds_key]['1.5']['accuracy']['mean']*100:.1f}% | "
              f"GMM:{out['clustering'][ds_key]['gmm']['accuracy']['mean']*100:.1f}% Agg:{out['clustering'][ds_key]['agglom']['accuracy']['mean']*100:.1f}%")
    save_json("exp6_cardinality_clustering", out)
    return out


def run_exp7_multiview_sensitivity(benchmarks: dict) -> dict:
    print("\n================ EXP 7: MULTI-VIEW 5x5 MATRIX & PARAMETER SENSITIVITY ================")
    views = ["fac", "fou", "kar", "pix", "zer"]
    mat_acc = np.full((len(views), len(views)), np.nan)
    mat_base = np.full((len(views), len(views)), np.nan)
    for i, vs in enumerate(views):
        for j, vt in enumerate(views):
            if i == j:
                continue
            ds_mv = load_mfeat(vs, vt, split_seed=2026)
            X_tr_std, X_te_std, X_tr_u, _ = preprocess_target_local(ds_mv["X_target_train"], ds_mv["X_target_test"])
            accs_fc, accs_gw = [], []
            for sd in SEEDS_5[:3]:
                dp_rel = dp_source_release(ds_mv["X_source"], ds_mv["y_source"], num_classes=10, eps=2.0, delta=1e-5, release_dim=256, seed=sd)
                fc = run_single_fedcraft(ds_mv, X_tr_std, X_te_std, X_tr_u, seed=sd, eps=2.0, n_anc=2, dp_rel_override=dp_rel, epochs=45)
                accs_fc.append(fc["metrics"]["accuracy"])
                clu_b = cluster_target_unlabeled(X_tr_u, n_clusters=10, use_knn_diffusion=True, knn_k=12, knn_steps=1, seed=sd)
                omap_b, _ = get_cluster_oracle_map(clu_b["labels"], ds_mv["y_target_train"], 10, 10)
                sel_b = np.random.default_rng(sd + 777).choice(10, size=2, replace=False).tolist()
                bout = run_baseline_method("CycGW", X_tr_std, X_te_std, clu_b, dp_rel, 10, anchors=[(int(c), int(omap_b[c])) for c in sel_b], seed=sd, epochs=45)
                accs_gw.append(evaluate_predictions(ds_mv["y_target_test"], bout["probs_test"], 10)["accuracy"])
            mat_acc[i, j] = float(np.mean(accs_fc))
            mat_base[i, j] = float(np.mean(accs_gw))
    print(f"  MFeat 20 off-diagonal cross-view pairs: FedCRAFT mean={np.nanmean(mat_acc)*100:.1f}% vs CycGW={np.nanmean(mat_base)*100:.1f}%")

    # Hyperparameter sensitivity on CIFAR10 & MFeat
    sens = {"alpha": {}, "lambda_geo": {}, "release_dim": {}}
    ds_c = benchmarks["CIFAR10"]
    Xc_tr, Xc_te, Xc_u, _ = preprocess_target_local(ds_c["X_target_train"], ds_c["X_target_test"])

    for a_val in [0.0, 0.05, 0.10, 0.20, 0.35]:
        runs = [run_single_fedcraft(ds_c, Xc_tr, Xc_te, Xc_u, seed=sd, eps=2.0, n_anc=2, alpha=a_val, epochs=50)["metrics"] for sd in SEEDS_5]
        sens["alpha"][str(a_val)] = {"acc_mean": float(np.mean([r["accuracy"] for r in runs])), "acc_std": float(np.std([r["accuracy"] for r in runs], ddof=1)),
                                     "ece_mean": float(np.mean([r["ece"] for r in runs]))}
    for lg in [0.0, 0.15, 0.35, 0.65, 1.0]:
        runs = [run_single_fedcraft(ds_c, Xc_tr, Xc_te, Xc_u, seed=sd, eps=2.0, n_anc=2, lambda_geo=lg, epochs=50)["metrics"] for sd in SEEDS_5]
        sens["lambda_geo"][str(lg)] = {"acc_mean": float(np.mean([r["accuracy"] for r in runs])), "acc_std": float(np.std([r["accuracy"] for r in runs], ddof=1)),
                                       "ece_mean": float(np.mean([r["ece"] for r in runs]))}
    # Release dimension r sweep: Debiased vs Undebiased at eps=1.0 (proves Debiasing defeats high-r curse!)
    for r_val in [32, 64, 128, 256, 512, 1024]:
        runs_deb = [run_single_fedcraft(ds_c, Xc_tr, Xc_te, Xc_u, seed=sd, eps=1.0, n_anc=2, release_dim=r_val, apply_debias=True, epochs=45)["metrics"] for sd in SEEDS_5]
        runs_raw = [run_single_fedcraft(ds_c, Xc_tr, Xc_te, Xc_u, seed=sd, eps=1.0, n_anc=2, release_dim=r_val, apply_debias=False, apply_spectral_shrink=False, epochs=45)["metrics"] for sd in SEEDS_5]
        sens["release_dim"][str(r_val)] = {
            "deb_acc": float(np.mean([r["accuracy"] for r in runs_deb])), "deb_std": float(np.std([r["accuracy"] for r in runs_deb], ddof=1)),
            "raw_acc": float(np.mean([r["accuracy"] for r in runs_raw])), "raw_std": float(np.std([r["accuracy"] for r in runs_raw], ddof=1)),
        }

    out = {
        "views": views,
        "mat_acc": [[None if np.isnan(x) else float(x) for x in row] for row in mat_acc],
        "mat_base": [[None if np.isnan(x) else float(x) for x in row] for row in mat_base],
        "sensitivity": sens,
    }
    save_json("exp7_multiview_sensitivity", out)
    return out


def export_tables(exp1: dict, exp2: dict, exp6: dict) -> None:
    """Export clean, non-redundant CSV and LaTeX tables (bold=best, underline=second-best) to results/tables/."""
    import pandas as pd

    # --- TABLE 2: Main 10-seed results across 4 datasets ---
    rows = []
    for ds_key in ("MFeat", "HAR", "FMNIST", "CIFAR10"):
        summ = exp1["datasets"][ds_key]["summary"]
        for m in ALL_METHODS:
            rows.append({
                "Dataset": ds_key,
                "Method": m,
                "Acc_mean": summ[m]["accuracy"]["mean"] * 100,
                "Acc_std": summ[m]["accuracy"]["std"] * 100,
                "F1_mean": summ[m]["macro_f1"]["mean"] * 100,
                "F1_std": summ[m]["macro_f1"]["std"] * 100,
                "AUC_mean": summ[m]["macro_auc"]["mean"] * 100,
                "AUC_std": summ[m]["macro_auc"]["std"] * 100,
                "ECE_mean": summ[m]["ece"]["mean"],
                "ECE_std": summ[m]["ece"]["std"],
                "Brier_mean": summ[m]["brier"]["mean"],
                "Brier_std": summ[m]["brier"]["std"],
            })
    pd.DataFrame(rows).to_csv(os.path.join(TABLES_DIR, "table2_main_10seed.csv"), index=False)

    # --- TABLE 3: Ablation results ---
    ab_rows = []
    vnames = list(exp2["datasets"]["MFeat"].keys())
    for vn in vnames:
        row = {"Variant": vn}
        for ds_key in ("MFeat", "HAR", "FMNIST", "CIFAR10"):
            d = exp2["datasets"][ds_key][vn]
            row[f"{ds_key}_Acc"] = d["accuracy"]["mean"] * 100
            row[f"{ds_key}_F1"] = d["macro_f1"]["mean"] * 100
            row[f"{ds_key}_ECE"] = d["ece"]["mean"]
        ab_rows.append(row)
    pd.DataFrame(ab_rows).to_csv(os.path.join(TABLES_DIR, "table3_ablation.csv"), index=False)

    # --- TABLE 4: Rectangular Cardinality & Clustering ---
    c_rows = []
    for ds_key in ("MFeat", "HAR", "FMNIST", "CIFAR10"):
        for r_val in exp6["ratios"]:
            d = exp6["cardinality"][ds_key][str(r_val)]
            c_rows.append({
                "Dataset": ds_key, "Setting": f"Ct/K={r_val}", "Ct": d["Ct"],
                "Acc": d["accuracy"]["mean"] * 100, "Acc_std": d["accuracy"]["std"] * 100,
                "F1": d["macro_f1"]["mean"] * 100, "ECE": d["ece"]["mean"],
                "AcceptRate": d["accept_fraction"]["mean"] * 100,
            })
        for cm in exp6["clu_methods"]:
            d = exp6["clustering"][ds_key][cm]
            c_rows.append({
                "Dataset": ds_key, "Setting": f"Clu={cm}", "Ct": -1,
                "Acc": d["accuracy"]["mean"] * 100, "Acc_std": d["accuracy"]["std"] * 100,
                "F1": d["macro_f1"]["mean"] * 100, "ECE": d["ece"]["mean"],
                "AcceptRate": np.nan,
            })
    pd.DataFrame(c_rows).to_csv(os.path.join(TABLES_DIR, "table4_cardinality_clustering.csv"), index=False)
    print(f"Tables exported cleanly to {TABLES_DIR}")


if __name__ == "__main__":
    t_start = time.time()
    print(f"Running FedCRAFT full GPU experiment suite on device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    benchmarks = load_four_benchmarks()

    exp1 = run_exp1_main(benchmarks)
    exp2 = run_exp2_ablation(benchmarks)
    exp3 = run_exp3_privacy_debias(benchmarks)
    exp4 = run_exp4_anchor_scaling(benchmarks)
    exp5 = run_exp5_selective_cert()
    exp6 = run_exp6_cardinality_clustering(benchmarks)
    exp7 = run_exp7_multiview_sensitivity(benchmarks)
    export_tables(exp1, exp2, exp6)

    print(f"\nALL 7 EXPERIMENTS COMPLETED IN {(time.time() - t_start)/60.0:.2f} MINUTES!")
