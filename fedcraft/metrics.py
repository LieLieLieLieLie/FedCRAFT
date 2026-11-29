"""Evaluation metrics, selective prediction (risk-coverage), calibration, and paired statistical tests."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) using uniform confidence bins."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accuracies = (preds == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def compute_brier(y_true: np.ndarray, probs: np.ndarray, num_classes: int) -> float:
    """Multiclass Brier score (mean squared error between probability vector and one-hot label)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    onehot = np.zeros((len(y_true), num_classes), dtype=np.float64)
    onehot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    num_classes: int,
) -> Dict[str, float]:
    """Compute Accuracy, Macro-F1, One-vs-Rest Macro-AUC, ECE, and Brier score."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    # Safeguard probabilities
    probs = np.clip(probs, 1e-12, 1.0)
    probs = probs / np.sum(probs, axis=1, keepdims=True)
    preds = np.argmax(probs, axis=1)

    acc = float(accuracy_score(y_true, preds))
    f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    try:
        if num_classes == 2:
            auc = float(roc_auc_score(y_true, probs[:, 1]))
        else:
            auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except Exception:
        auc = 0.5
    ece = compute_ece(y_true, probs)
    brier = compute_brier(y_true, probs, num_classes)
    return {
        "accuracy": acc,
        "macro_f1": f1,
        "macro_auc": auc,
        "ece": ece,
        "brier": brier,
    }


def compute_selective_metrics(
    scores: np.ndarray,
    correct_flags: np.ndarray,
    accepted_flags: np.ndarray,
) -> Dict[str, object]:
    """Compute Geifman & El-Yaniv (NeurIPS 2017) selective prediction risk-coverage metrics.

    Args:
        scores: continuous reliability/confidence scores (higher = more reliable)
        correct_flags: boolean array indicating whether each unit (cluster or run) is semantically correct
        accepted_flags: boolean array indicating binary accept/abstain decision
    """
    scores = np.asarray(scores, dtype=np.float64)
    correct = np.asarray(correct_flags, dtype=np.bool_)
    accepted = np.asarray(accepted_flags, dtype=np.bool_)
    n = len(scores)

    # Risk-coverage curve by sweeping score threshold from highest to lowest
    order = np.argsort(scores)[::-1]
    sorted_corr = correct[order].astype(np.float64)
    cum_corr = np.cumsum(sorted_corr)
    ks = np.arange(1, n + 1, dtype=np.float64)
    coverages = ks / n
    risks = 1.0 - (cum_corr / ks)
    # Area Under Risk-Coverage curve (AURC, lower is better)
    aurc = float(np.trapz(risks, coverages)) if n > 1 else float(risks[0])
    # Excess AURC (E-AURC) above optimal oracle selector
    err_rate = 1.0 - float(np.mean(correct))
    opt_aurc = float(err_rate + (1.0 - err_rate) * np.log(max(1.0 - err_rate, 1e-12))) if err_rate < 1.0 else 1.0
    e_aurc = max(0.0, aurc - opt_aurc)

    # AUROC of score predicting correctness (undefined / None when only one class is present)
    if len(np.unique(correct)) > 1:
        sel_auroc = float(roc_auc_score(correct.astype(int), scores))
    else:
        sel_auroc = None

    # Binary accept/abstain confusion metrics
    tp = int(np.sum(accepted & correct))
    fp = int(np.sum(accepted & (~correct)))
    fn = int(np.sum((~accepted) & correct))
    tn = int(np.sum((~accepted) & (~correct)))

    coverage = float(np.mean(accepted))
    selective_acc = float(tp / max(tp + fp, 1)) if (tp + fp) > 0 else float("nan")
    precision = float(tp / max(tp + fp, 1))
    recall = float(tp / max(tp + fn, 1))
    far = float(fp / max(fp + tn, 1))  # False Acceptance Rate among incorrect units
    fabr = float(fn / max(tp + fn, 1))  # False Abstention Rate among correct units

    return {
        "aurc": aurc,
        "e_aurc": e_aurc,
        "sel_auroc": sel_auroc,
        "coverage": coverage,
        "selective_acc": selective_acc,
        "precision": precision,
        "recall": recall,
        "far": far,
        "fabr": fabr,
        "coverages": coverages.tolist(),
        "risks": risks.tolist(),
    }


def paired_statistical_tests(
    ours: np.ndarray,
    baselines: Dict[str, np.ndarray],
) -> Dict[str, Dict[str, float]]:
    """Compute paired two-sided t-test, Wilcoxon signed-rank test, Cohen's dz, win rate, and Holm-Bonferroni p."""
    ours = np.asarray(ours, dtype=np.float64)
    names = list(baselines.keys())
    raw_p = []
    results = {}

    for name in names:
        other = np.asarray(baselines[name], dtype=np.float64)
        diff = ours - other
        mean_diff = float(np.mean(diff))
        std_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
        n = len(diff)
        se = std_diff / math.sqrt(max(n, 1))
        t_crit = float(stats.t.ppf(0.975, df=max(n - 1, 1)))
        ci_lo = mean_diff - t_crit * se
        ci_hi = mean_diff + t_crit * se

        if std_diff < 1e-12:
            p_t = 1.0 if abs(mean_diff) < 1e-12 else 0.0
            dz = 0.0 if abs(mean_diff) < 1e-12 else float(np.sign(mean_diff) * 10.0)
        else:
            _, p_t = stats.ttest_rel(ours, other)
            p_t = float(p_t)
            dz = float(mean_diff / std_diff)

        try:
            if np.all(np.abs(diff) < 1e-12):
                p_w = 1.0
            else:
                _, p_w = stats.wilcoxon(diff, alternative="two-sided")
                p_w = float(p_w)
        except Exception:
            p_w = p_t

        win_rate = float(np.mean(diff > 1e-9))
        raw_p.append(p_t)
        results[name] = {
            "mean_diff": mean_diff,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "p_t": p_t,
            "p_wilcoxon": p_w,
            "cohen_dz": dz,
            "win_rate": win_rate,
        }

    # Holm-Bonferroni step-down correction across all baseline contrasts
    m = len(names)
    order = np.argsort(raw_p)
    p_holm = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, raw_p[idx] * (m - rank))
        running_max = max(running_max, adj)
        p_holm[idx] = running_max
    for i, name in enumerate(names):
        results[name]["p_holm"] = float(p_holm[i])

    return results
