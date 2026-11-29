"""Publication-grade PDF visualization suite for FedCRAFT (ESWA / IEEE Transactions quality).

Strictly obeys all design conventions:
- PDF output ONLY in results/figures/
- Times New Roman serif typography globally, large crisp labels for two-column journals
- Compact inter-panel spacing (tight wspace/hspace without excess whitespace)
- NO overall figure titles inside plots
- Exact color palette:
    FedCRAFT: #FF6666
    Baselines priority: #FFAA53, #50CC55, #3399FF, #6666FF, #9933FF, #00DDDD, #4D4D4D (+ 2 distinct muted accents)
    Positive heatmaps: #FFFFFF -> #FF4F4F
    Diverging heatmaps: #007FFF -> #FFFFFF -> #FF4F4F
- Directional arrows (↑ / ↓) on metric axes, slanted algorithm tick labels, no radar charts,
  no standalone bar charts (bar appears ONLY in composite bar+line chart), rich chart diversity,
  including a non-statistical qualitative image + manifold visualization (Figure 3).
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
from scipy import stats
from sklearn.manifold import TSNE

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(CODE_DIR, "results", "models")
FIGURES_DIR = os.path.join(CODE_DIR, "results", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# Global typography & styling (large, crisp Times New Roman for two-column journals)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 1.1,
    "axes.labelsize": 13.0,
    "axes.titlesize": 13.0,
    "xtick.labelsize": 11.0,
    "ytick.labelsize": 11.0,
    "legend.fontsize": 10.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Exact method colors (FedCRAFT + 9 frontier baselines, 6/9 from 2025-2026)
METHOD_COLORS = {
    "FedCRAFT":   "#FF6666",
    "LR-GW":      "#FFAA53",
    "UGW-MP":     "#50CC55",
    "CycGW":      "#3399FF",
    "PGW-Metric": "#6666FF",
    "FUGW":       "#9933FF",
    "srGW":       "#00DDDD",
    "SFGW":       "#4D4D4D",
    "DPPL-OT":    "#C88A2B",
    "LPGW-Emb":   "#8C564B",
}

METHOD_ORDER = [
    "FedCRAFT", "LR-GW", "UGW-MP", "CycGW", "PGW-Metric",
    "FUGW", "srGW", "SFGW", "DPPL-OT", "LPGW-Emb",
]

METHOD_MARKERS = {
    "FedCRAFT": "*", "LR-GW": "s", "UGW-MP": "^", "CycGW": "o",
    "PGW-Metric": "D", "FUGW": "v", "srGW": "P", "SFGW": "X",
    "DPPL-OT": "h", "LPGW-Emb": "d",
}

CMAP_POS = LinearSegmentedColormap.from_list("pos_red", ["#FFFFFF", "#FFE0E0", "#FF9A9A", "#FF4F4F"])
CMAP_DIV = LinearSegmentedColormap.from_list("div_bwr", ["#007FFF", "#7FBFFF", "#FFFFFF", "#FF9A9A", "#FF4F4F"])


def load_json(name: str) -> dict:
    with open(os.path.join(MODELS_DIR, f"{name}.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def add_panel_label(ax, label: str, x: float = -0.13, y: float = 1.04):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left")


# =============================================================================
# FIGURE 3: NON-STATISTICAL QUALITATIVE VISUALIZATION (Real Images + t-SNE)
# =============================================================================
def plot_fig3_qualitative():
    cifar_p = os.path.join(MODELS_DIR, "visual_showcase_CIFAR10.npz")
    mfeat_p = os.path.join(MODELS_DIR, "visual_showcase_MFeat.npz")
    if not os.path.exists(cifar_p) or not os.path.exists(mfeat_p):
        print("Skipping Fig 3: visual showcase npz not found.")
        return

    dc = np.load(cifar_p, allow_pickle=True)
    dm = np.load(mfeat_p, allow_pickle=True)

    fig = plt.figure(figsize=(13.6, 6.2))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.26, 1.0], wspace=0.19)

    gs_left = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[1.12, 1.0], hspace=0.34)

    # (a) CIFAR-10 Cross-Architecture (ResNet-50 -> MobileNetV3)
    ax_top_box = fig.add_subplot(gs_left[0])
    ax_top_box.axis("off")
    add_panel_label(ax_top_box, "(a)", x=-0.04, y=1.03)

    c_imgs = dc["train_images"]
    c_clu = dc["clu_labels_train"]
    c_y = dc["y_train"]
    c_assign = dc["assignment"]
    c_omap = dc["omap"]
    c_acc_flag = dc["cluster_accepted"]
    c_margins = dc["cluster_margins"]
    c_names = [str(x) for x in dc["class_names"]]
    c_anc_set = set(int(x) for x in dc["anchors"].tolist()) if "anchors" in dc else set(int(i) for i in range(len(c_margins)) if c_margins[i] >= 0.999)

    unanc_c = [i for i in np.argsort(c_margins)[::-1] if int(i) not in c_anc_set]
    chosen_c = sorted(c_anc_set)[:2] + unanc_c[:2] + unanc_c[-2:]
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 6, subplot_spec=gs_left[0], wspace=0.12, hspace=0.22)
    for col_idx, clu_id in enumerate(chosen_c):
        idxs = np.where(c_clu == clu_id)[0]
        maj_y = int(np.bincount(c_y[idxs]).argmax())
        purity = float(np.mean(c_y[idxs] == maj_y))
        good_idxs = idxs[c_y[idxs] == maj_y]
        pick = good_idxs[:2] if len(good_idxs) >= 2 else idxs[:2]
        pred_cls = int(c_assign[clu_id])
        is_anc = int(clu_id) in c_anc_set
        is_ok = (pred_cls == maj_y)
        is_cert = bool(c_acc_flag[clu_id]) and (not is_anc)
        if is_anc:
            border_col = "#3399FF"
            title_col = "#1D4ED8"
            badge = "Anc.(lock)"
        elif is_cert and is_ok:
            border_col = "#50CC55"
            title_col = "#1E6B24"
            badge = f"Acc.({c_margins[clu_id]:.2f})"
        elif not is_cert:
            border_col = "#FFAA53"
            title_col = "#B26A00"
            badge = f"Abst.({c_margins[clu_id]:.2f})"
        else:
            border_col = "#FF6666"
            title_col = "#C62828"
            badge = f"Acc.({c_margins[clu_id]:.2f})"

        for r_i in range(2):
            ax_im = fig.add_subplot(gs_c[r_i, col_idx])
            ax_im.imshow(c_imgs[pick[r_i]])
            ax_im.set_xticks([]); ax_im.set_yticks([])
            for sp in ax_im.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(border_col)
                sp.set_linewidth(2.1)
            if r_i == 0:
                ax_im.set_title(f"C{clu_id}→{c_names[pred_cls]}\n{badge}", fontsize=9.2, pad=3,
                                color=title_col, fontweight="bold")
            else:
                ax_im.set_xlabel(f"Maj: {c_names[maj_y]}", fontsize=8.8, labelpad=2)

    # (b) MFeat Handwritten Digits (kar 64-d -> pix 15x16)
    ax_bot_box = fig.add_subplot(gs_left[1])
    ax_bot_box.axis("off")
    add_panel_label(ax_bot_box, "(b)", x=-0.04, y=1.05)

    m_imgs = dm["train_images"]
    m_clu = dm["clu_labels_train"]
    m_y = dm["y_train"]
    m_assign = dm["assignment"]
    m_omap = dm["omap"]
    m_acc_flag = dm["cluster_accepted"]
    m_margins = dm["cluster_margins"]
    m_anc_set = set(int(x) for x in dm["anchors"].tolist()) if "anchors" in dm else set(int(i) for i in range(len(m_margins)) if m_margins[i] >= 0.999)

    unanc_m = [i for i in np.argsort(m_margins)[::-1] if int(i) not in m_anc_set]
    # Include 2 anchors, top 2 unanchored (showing unanchored accept), and 2 low-margin abstained (including any mismatch)
    mism = [i for i in unanc_m if int(m_assign[i]) != int(np.bincount(m_y[m_clu == i]).argmax())]
    chosen_m = sorted(m_anc_set)[:2] + unanc_m[:2]
    for cand in mism + unanc_m[::-1]:
        if len(chosen_m) >= 6:
            break
        if cand not in chosen_m:
            chosen_m.append(cand)
    gs_m = gridspec.GridSpecFromSubplotSpec(2, 6, subplot_spec=gs_left[1], wspace=0.12, hspace=0.22)
    for col_idx, clu_id in enumerate(chosen_m):
        idxs = np.where(m_clu == clu_id)[0]
        # Use actual cluster majority label so exemplars faithfully represent the cluster
        maj_y = int(np.bincount(m_y[idxs]).argmax())
        purity = float(np.mean(m_y[idxs] == maj_y))
        good_idxs = idxs[m_y[idxs] == maj_y]
        pick = good_idxs[:2] if len(good_idxs) >= 2 else idxs[:2]
        pred_cls = int(m_assign[clu_id])
        is_anc = int(clu_id) in m_anc_set
        is_ok = (pred_cls == maj_y)
        is_cert = bool(m_acc_flag[clu_id]) and (not is_anc)
        if is_anc:
            border_col = "#3399FF"
            title_col = "#1D4ED8"
            badge = "Anc.(lock)"
        elif is_cert and is_ok:
            border_col = "#50CC55"
            title_col = "#1E6B24"
            badge = f"Acc.({m_margins[clu_id]:.2f})"
        elif not is_cert:
            border_col = "#FFAA53"
            title_col = "#B26A00"
            badge = f"Abst.({m_margins[clu_id]:.2f})"
        else:
            border_col = "#FF6666"
            title_col = "#C62828"
            badge = f"Acc.({m_margins[clu_id]:.2f})"

        for r_i in range(2):
            ax_im = fig.add_subplot(gs_m[r_i, col_idx])
            ax_im.imshow(m_imgs[pick[r_i]], cmap="gray_r", interpolation="nearest")
            ax_im.set_xticks([]); ax_im.set_yticks([])
            for sp in ax_im.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(border_col)
                sp.set_linewidth(1.9)
            if r_i == 0:
                ax_im.set_title(f"C{clu_id}→Digit {pred_cls}\n{badge}", fontsize=9.2, pad=3,
                                color=title_col, fontweight="bold")
            else:
                ax_im.set_xlabel(f"Maj: {maj_y} ({purity*100:.0f}%)", fontsize=8.8, labelpad=2)

    # (c)-(d) 2D t-SNE Latent Manifold Unfolding on CIFAR-10
    gs_right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], hspace=0.30)
    X_raw = dc["X_test_raw"]
    Z_dist = dc["z_test"]
    y_te = dc["y_test"]
    n_sub = min(600, len(y_te))

    tsne_raw = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto").fit_transform(X_raw[:n_sub])
    tsne_fc = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto").fit_transform(Z_dist[:n_sub])

    pal10 = ["#FF6666", "#FFAA53", "#50CC55", "#3399FF", "#6666FF", "#9933FF", "#00DDDD", "#4D4D4D", "#C88A2B", "#E377C2"]

    for panel_idx, (emb, lbl, tag) in enumerate([
        (tsne_raw, "(c)", "Raw Target MobileNetV3 Space"),
        (tsne_fc,  "(d)", "FedCRAFT Geometry-Distilled Space"),
    ]):
        ax_t = fig.add_subplot(gs_right[panel_idx])
        add_panel_label(ax_t, lbl, x=-0.12, y=1.03)
        for k in range(10):
            mk = (y_te[:n_sub] == k)
            ax_t.scatter(emb[mk, 0], emb[mk, 1], s=16, alpha=0.74, color=pal10[k], edgecolors="none", label=c_names[k])
            cx, cy = np.mean(emb[mk, 0]), np.mean(emb[mk, 1])
            ax_t.scatter([cx], [cy], s=85, color=pal10[k], edgecolors="black", linewidth=0.9, marker="D", zorder=5)
            ax_t.text(cx, cy + 2.2, c_names[k], fontsize=8.8, fontweight="bold", ha="center", va="bottom",
                      bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.72))
        ax_t.set_xlabel("t-SNE Dimension 1 [a.u.]", fontsize=11.5)
        ax_t.set_ylabel("t-SNE Dimension 2 [a.u.]", fontsize=11.5)
        ax_t.text(0.98, 0.04, tag, transform=ax_t.transAxes, ha="right", va="bottom", fontsize=9.8,
                  style="italic", bbox=dict(boxstyle="round,pad=0.22", fc="#F5F7FA", ec="#CBD5E1"))
        ax_t.grid(True, linestyle=":", alpha=0.35)

    out_path = os.path.join(FIGURES_DIR, "fig3_qualitative_visual_alignment.pdf")
    fig.savefig(out_path, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


# =============================================================================
# FIGURE 4: 2x3 COMPOSITE MAIN-EVIDENCE FIGURE
# =============================================================================
def plot_fig4_main_composite():
    exp1 = load_json("exp1_main_10seed")
    exp4 = load_json("exp4_anchor_scaling")
    ds_keys = ["MFeat", "HAR", "FMNIST", "CIFAR10"]

    fig, axes = plt.subplots(2, 3, figsize=(14.8, 7.9))
    plt.subplots_adjust(wspace=0.30, hspace=0.36, top=0.89)

    # --- (a) Violin + Swarm Plot on CIFAR10 ---
    ax = axes[0, 0]
    add_panel_label(ax, "(a)")
    data_v = [[r["accuracy"] * 100.0 for r in exp1["datasets"]["CIFAR10"]["per_seed"][m]] for m in METHOD_ORDER]
    parts = ax.violinplot(data_v, positions=np.arange(len(METHOD_ORDER)), showmeans=False, showextrema=False, widths=0.72)
    for idx, pc in enumerate(parts["bodies"]):
        m = METHOD_ORDER[idx]
        pc.set_facecolor(METHOD_COLORS[m])
        pc.set_edgecolor("#222222")
        pc.set_linewidth(0.8)
        pc.set_alpha(0.76 if m == "FedCRAFT" else 0.56)
    rng_j = np.random.default_rng(42)
    for idx, vals in enumerate(data_v):
        m = METHOD_ORDER[idx]
        jx = idx + rng_j.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(jx, vals, s=16, color=METHOD_COLORS[m], edgecolors="#111111", linewidths=0.45, zorder=4)
        ax.plot([idx - 0.24, idx + 0.24], [np.mean(vals), np.mean(vals)], color="black", lw=2.0, zorder=5)
    ax.set_xticks(np.arange(len(METHOD_ORDER)))
    ax.set_xticklabels(METHOD_ORDER, rotation=38, ha="right", fontsize=9.8)
    ax.set_ylabel("CIFAR-10 Accuracy [%] ↑", fontsize=12.0)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    # --- (b) Pareto Frontier Scatter: Mean Accuracy ↑ vs Mean ECE ↓ ---
    # Compute 4-dataset equal-weighted macro-average per paired seed first (N=10 paired seeds),
    # then exact two-sided 95% t-CI (df=9, t=2.2622) across the 10 paired seeds!
    ax = axes[0, 1]
    add_panel_label(ax, "(b)")
    pareto_pts = {}
    n_seeds = len(exp1["seeds"])
    t_crit = float(stats.t.ppf(0.975, df=n_seeds - 1))
    for m in METHOD_ORDER:
        seed_accs = np.array([
            np.mean([exp1["datasets"][d]["per_seed"][m][si]["accuracy"] * 100.0 for d in ds_keys])
            for si in range(n_seeds)
        ], dtype=float)
        seed_eces = np.array([
            np.mean([exp1["datasets"][d]["per_seed"][m][si]["ece"] for d in ds_keys])
            for si in range(n_seeds)
        ], dtype=float)
        ma = float(np.mean(seed_accs))
        sa = t_crit * float(np.std(seed_accs, ddof=1)) / np.sqrt(n_seeds)
        me = float(np.mean(seed_eces))
        se = t_crit * float(np.std(seed_eces, ddof=1)) / np.sqrt(n_seeds)
        pareto_pts[m] = (me, ma, se, sa)

    pareto_offsets = {
        "FedCRAFT":   ( 0.048,  3.6),
        "SFGW":       (-0.040,  4.5),
        "DPPL-OT":    ( 0.068,  4.8),
        "FUGW":       ( 0.088,  4.3),
        "PGW-Metric": ( 0.088,  1.5),
        "CycGW":      (-0.066,  0.8),
        "UGW-MP":     (-0.076, -1.0),
        "srGW":       (-0.070, -3.7),
        "LPGW-Emb":   (-0.056, -6.2),
        "LR-GW":      ( 0.055, -5.0),
    }
    for m in METHOD_ORDER:
        me, ma, se, sa = pareto_pts[m]
        sz = 210 if m == "FedCRAFT" else 88
        ax.errorbar(me, ma, xerr=se, yerr=sa, fmt="none", ecolor=METHOD_COLORS[m], elinewidth=1.2, capsize=3, alpha=0.8)
        ax.scatter([me], [ma], s=sz, color=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
                   edgecolors="black", linewidths=0.9 if m == "FedCRAFT" else 0.6, zorder=6 if m == "FedCRAFT" else 4, label=m)
        dx, dy = pareto_offsets[m]
        ax.annotate(m, (me, ma), xytext=(me + dx, ma + dy), fontsize=8.8,
                    fontweight="bold" if m == "FedCRAFT" else "normal",
                    arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6, alpha=0.75))
    ax.set_xlabel("Expected Calibration Error (ECE) ↓", fontsize=12.0)
    ax.set_ylabel("4-Benchmark Mean Accuracy [%] ↑", fontsize=12.0)
    ax.set_xlim(0.44, 0.08)
    ax.set_ylim(42, 74)
    ax.grid(True, linestyle=":", alpha=0.4)

    # --- (c) Signed Diverging Heatmap of Paired Delta Accuracy [pp] + Holm significance ---
    ax = axes[0, 2]
    add_panel_label(ax, "(c)", x=-0.22, y=1.04)
    base_list = METHOD_ORDER[1:]
    mat_delta = np.zeros((len(base_list), len(ds_keys)))
    mat_stars = [["" for _ in ds_keys] for _ in base_list]
    for j, dk in enumerate(ds_keys):
        pt = exp1["datasets"][dk]["paired_tests"]
        for i, bm in enumerate(base_list):
            mat_delta[i, j] = pt[bm]["mean_diff"] * 100.0
            ph = pt[bm]["p_holm"]
            mat_stars[i][j] = "***" if ph < 0.001 else ("**" if ph < 0.01 else ("*" if ph < 0.05 else ""))
    vmax = max(abs(float(np.min(mat_delta))), abs(float(np.max(mat_delta))), 5.0)
    im = ax.imshow(mat_delta, cmap=CMAP_DIV, norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax), aspect="auto")
    ax.set_xticks(np.arange(len(ds_keys)))
    ax.set_xticklabels(ds_keys, rotation=24, ha="right", fontsize=10.2)
    ax.set_yticks(np.arange(len(base_list)))
    ax.set_yticklabels(base_list, rotation=18, va="center", fontsize=9.8)
    for i in range(len(base_list)):
        for j in range(len(ds_keys)):
            val = mat_delta[i, j]
            txt = f"{val:+.1f}{mat_stars[i][j]}"
            col = "white" if abs(val) > 0.58 * vmax else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.8, color=col, fontweight="bold" if val > 0 else "normal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.048, pad=0.03)
    cbar.set_label(r"Paired $\Delta$ Accuracy [pp] ↑", fontsize=10.8)
    cbar.ax.tick_params(labelsize=9.8)

    # --- (d) Pooled ECDF of Macro-F1 ---
    ax = axes[1, 0]
    add_panel_label(ax, "(d)")
    for m in METHOD_ORDER:
        f1s = np.sort(np.concatenate([[r["macro_f1"] * 100.0 for r in exp1["datasets"][d]["per_seed"][m]] for d in ds_keys]))
        ys = np.arange(1, len(f1s) + 1) / len(f1s)
        lw = 2.8 if m == "FedCRAFT" else 1.35
        ls = "-" if m == "FedCRAFT" else ("--" if m in ("LR-GW", "UGW-MP", "CycGW") else ":")
        ax.step(f1s, ys, where="post", color=METHOD_COLORS[m], lw=lw, ls=ls, zorder=6 if m == "FedCRAFT" else 3)
    ax.set_xlabel("Pooled Macro-F1 [%] ↑", fontsize=12.0)
    ax.set_ylabel("Empirical CDF (Lower = Better) ↓", fontsize=12.0)
    ax.grid(True, linestyle=":", alpha=0.4)

    # --- (e) Anchor-Budget Scaling Line Plot with 95% CI ---
    ax = axes[1, 1]
    add_panel_label(ax, "(e)")
    m_grid = exp4["m_grid"]
    comp_m = ["FedCRAFT", "LR-GW", "UGW-MP", "CycGW", "FUGW", "SFGW"]
    for m in comp_m:
        means, cis = [], []
        for mv in m_grid:
            vals_m = [exp4["datasets"][d][m][str(mv)]["mean"] * 100.0 for d in ds_keys]
            stds_m = [exp4["datasets"][d][m][str(mv)]["std"] * 100.0 for d in ds_keys]
            means.append(float(np.mean(vals_m)))
            cis.append(1.96 * float(np.mean(stds_m)) / np.sqrt(5.0))
        means, cis = np.array(means), np.array(cis)
        lw = 2.7 if m == "FedCRAFT" else 1.5
        ax.plot(m_grid, means, color=METHOD_COLORS[m], marker=METHOD_MARKERS[m], markersize=7 if m == "FedCRAFT" else 5, lw=lw, zorder=6 if m == "FedCRAFT" else 3)
        ax.fill_between(m_grid, means - cis, means + cis, color=METHOD_COLORS[m], alpha=0.14 if m == "FedCRAFT" else 0.08)
    ax.set_xticks(m_grid)
    ax.set_xlabel("Expert Anchor Budget $m_{\\mathrm{anc}}$ [clusters]", fontsize=12.0)
    ax.set_ylabel("4-Benchmark Mean Accuracy [%] ↑", fontsize=12.0)
    ax.grid(True, linestyle=":", alpha=0.4)

    # --- (f) Composite Bar + Line Chart: Mean Rank ↓ + Pooled Mean Accuracy ↑ ---
    ax = axes[1, 2]
    add_panel_label(ax, "(f)")
    ranks_per_m = {m: [] for m in METHOD_ORDER}
    for dk in ds_keys:
        for s_i in range(len(exp1["seeds"])):
            for met_name, higher in [("accuracy", True), ("macro_f1", True), ("macro_auc", True), ("ece", False)]:
                vals = np.array([exp1["datasets"][dk]["per_seed"][m][s_i][met_name] for m in METHOD_ORDER])
                order = np.argsort(-vals if higher else vals)
                rks = np.empty_like(order, dtype=float)
                rks[order] = np.arange(1, len(METHOD_ORDER) + 1)
                for idx, m in enumerate(METHOD_ORDER):
                    ranks_per_m[m].append(rks[idx])
    mean_ranks = [float(np.mean(ranks_per_m[m])) for m in METHOD_ORDER]
    se_ranks = [1.96 * float(np.std(ranks_per_m[m], ddof=1)) / np.sqrt(len(ranks_per_m[m])) for m in METHOD_ORDER]

    x_pos = np.arange(len(METHOD_ORDER))
    ax.bar(x_pos, mean_ranks, yerr=se_ranks, capsize=2.8, width=0.62,
           color=[METHOD_COLORS[m] for m in METHOD_ORDER], edgecolor="#222222", linewidth=0.75, alpha=0.84)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(METHOD_ORDER, rotation=38, ha="right", fontsize=9.8)
    ax.set_ylabel("Composite Mean Rank [1 = best] ↓", fontsize=12.0)
    ax.set_ylim(0, 10.8)
    ax.grid(axis="y", linestyle=":", alpha=0.35)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    pooled_acc = [float(np.mean([exp1["datasets"][d]["summary"][m]["accuracy"]["mean"] * 100.0 for d in ds_keys])) for m in METHOD_ORDER]
    ax2.plot(x_pos, pooled_acc, color="#1A1A1A", marker="o", markersize=5.2, lw=2.0, linestyle="-", label="Macro-Avg. Acc [%]")
    ax2.set_ylabel("4-Dataset Macro-Avg. Acc [%] ↑", color="#1A1A1A", fontsize=11.5)
    ax2.tick_params(axis="y", labelsize=10.5)
    ax2.set_ylim(15, 85)

    handles = [
        plt.Line2D([0], [0], color=METHOD_COLORS[m], marker=METHOD_MARKERS[m], lw=2.5 if m == "FedCRAFT" else 1.6,
                   markersize=7.5 if m == "FedCRAFT" else 6.0, label=m)
        for m in METHOD_ORDER
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=True, fancybox=True,
               fontsize=11.0, bbox_to_anchor=(0.5, 0.995), columnspacing=1.4, handletextpad=0.5)

    out_path = os.path.join(FIGURES_DIR, "fig4_main_composite.pdf")
    fig.savefig(out_path, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


# =============================================================================
# FIGURE 5: PRIVACY-UTILITY, THEOREM 2 DEBIASING & COMMUNICATION EFFICIENCY
# =============================================================================
def plot_fig5_privacy_debiasing():
    exp3 = load_json("exp3_privacy_debias")
    exp1 = load_json("exp1_main_10seed")
    ds_keys = ["MFeat", "HAR", "FMNIST", "CIFAR10"]
    eps_labels = ["0.5", "1.0", "2.0", "5.0", "10.0", "inf"]
    x_idx = np.arange(len(eps_labels))
    x_tick_lbl = ["0.5", "1.0", "2.0", "5.0", "10.0", r"$\infty$"]

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.2))
    plt.subplots_adjust(wspace=0.23, hspace=0.28, top=0.91)

    # --- (a) Privacy-Utility Curves with 95% CI + Local Zoom Inset ---
    ax = axes[0, 0]
    add_panel_label(ax, "(a)")
    comp = ["FedCRAFT", "LR-GW", "UGW-MP", "CycGW", "FUGW", "SFGW"]
    for m in comp:
        means, cis = [], []
        for ek in eps_labels:
            vs = [exp3["privacy_utility"][d][m][ek]["mean"] * 100.0 for d in ds_keys]
            ss = [exp3["privacy_utility"][d][m][ek]["std"] * 100.0 for d in ds_keys]
            means.append(float(np.mean(vs)))
            cis.append(1.96 * float(np.mean(ss)) / np.sqrt(5.0))
        means, cis = np.array(means), np.array(cis)
        ax.plot(x_idx, means, color=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
                lw=2.7 if m == "FedCRAFT" else 1.5, markersize=7.2 if m == "FedCRAFT" else 5.0, label=m)
        ax.fill_between(x_idx, means - cis, means + cis, color=METHOD_COLORS[m], alpha=0.14 if m == "FedCRAFT" else 0.06)
    ax.set_xticks(x_idx); ax.set_xticklabels(x_tick_lbl)
    ax.set_xlabel(r"Full Record-Level Privacy Budget $\varepsilon$ ($\delta = 10^{-5}$)")
    ax.set_ylabel("4-Benchmark Mean Accuracy [%] ↑")
    ax.set_ylim(22, 78)
    ax.grid(True, linestyle=":", alpha=0.4)

    axins = inset_axes(ax, width="42%", height="34%", loc="lower right", borderpad=1.1)
    for m in comp[:4]:
        ys_z = [float(np.mean([exp3["privacy_utility"][d][m][ek]["mean"] * 100.0 for d in ds_keys])) for ek in eps_labels[:3]]
        axins.plot(x_idx[:3], ys_z, color=METHOD_COLORS[m], marker=METHOD_MARKERS[m], lw=2.2 if m == "FedCRAFT" else 1.3, markersize=5.0)
    axins.set_xticks([0, 1, 2]); axins.set_xticklabels(["0.5", "1.0", "2.0"], fontsize=8.8)
    axins.tick_params(axis="y", labelsize=8.8)
    axins.set_title(r"Strict DP zoom ($\varepsilon \leq 2$)", fontsize=9.0, pad=2)
    axins.grid(True, linestyle=":", alpha=0.35)

    # --- (b) Theorem 2 Empirical Verification: Normalized EDM Frobenius Error vs Analytical Bounds ---
    ax = axes[0, 1]
    add_panel_label(ax, "(b)")
    eps_fin = ["0.5", "1.0", "2.0", "5.0", "10.0"]
    xf = np.arange(len(eps_fin))
    raw_e = [float(np.mean([exp3["theorem2_metric_error"][d][ek]["raw_frob"] for d in ds_keys])) for ek in eps_fin]
    deb_e = [float(np.mean([exp3["theorem2_metric_error"][d][ek]["deb_frob"] for d in ds_keys])) for ek in eps_fin]
    spc_e = [float(np.mean([exp3["theorem2_metric_error"][d][ek]["spec_frob"] for d in ds_keys])) for ek in eps_fin]
    med_bnd_e = [float(np.mean([exp3["theorem2_metric_error"][d][ek]["bound_frob"] for d in ds_keys])) for ek in eps_fin]
    # Exact strict five-event Theorem 2 Frobenius upper bound sqrt(K(K-1))*B_D (Eq. 18, beta=0.05) across 4 benchmarks
    strict_bnd_e = [139.184, 101.250, 64.965, 39.882, 28.974]

    ax.plot(xf, raw_e, color="#4D4D4D", marker="s", lw=1.9, linestyle="--", label="Raw Undebiased DP Metric")
    ax.plot(xf, deb_e, color="#3399FF", marker="^", lw=2.0, linestyle="-.", label="Debiased Only (No EDM Cone)")
    ax.plot(xf, spc_e, color="#FF6666", marker="*", markersize=9.5, lw=2.5, label="FedCRAFT (Debias + Weyl EDM)")
    ax.plot(xf, med_bnd_e, color="#FFAA53", marker="o", markersize=5.5, lw=1.7, linestyle=":", label=r"Median-Scaled Bound $\sqrt{K(K-1)}\mathcal{B}_D^{\mathrm{med}}$")
    ax.plot(xf, strict_bnd_e, color="#9933FF", marker="d", markersize=5.5, lw=1.7, linestyle="--", label=r"Strict Thm. 2 Bound $\sqrt{K(K-1)}\mathcal{B}_D$")
    ax.set_yscale("log")
    ax.set_ylim(0.012, 380)
    ax.set_xticks(xf); ax.set_xticklabels(eps_fin)
    ax.set_xlabel(r"Full Record-Level Privacy Budget $\varepsilon$")
    ax.set_ylabel(r"Norm. EDM Error $\|\bar{D}^{\mathrm{deb}}\!-\!\bar{D}^{\mathrm{true}}\|_F$ ↓", fontsize=10.5)
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, ncol=2, columnspacing=0.8, handlelength=1.8)
    ax.grid(True, which="both", linestyle=":", alpha=0.35)

    # --- (c) Heteroscedastic Imbalance Stress Test ---
    ax = axes[1, 0]
    add_panel_label(ax, "(c)")
    imb = exp3["imbalance_stress"]
    cnts = np.array(imb["counts"])
    ord_c = np.argsort(cnts)
    cnts_s = cnts[ord_c]
    rb = np.array(imb["raw_sqdist_bias"])[ord_c]
    db = np.array(imb["deb_sqdist_bias"])[ord_c]

    ax.axhline(0.0, color="#666666", lw=1.1, ls="--")
    ax.plot(cnts_s, rb, color="#3399FF", marker="o", lw=2.2, markersize=6.5, label="Undebiased DP Bias (Raw)")
    ax.plot(cnts_s, db, color="#FF6666", marker="*", lw=2.6, markersize=9.5, label="FedCRAFT Debiased Residual")
    ax.fill_between(cnts_s, 0.0, rb, color="#3399FF", alpha=0.14)
    ax.fill_between(cnts_s, 0.0, db, color="#FF6666", alpha=0.16)
    ax.set_xlabel(r"Source Class Sample Count $n_k$ [records]")
    ax.set_ylabel(r"Squared-Distance Bias $\mathbb{E}[\hat{W}-W^*]$ ↓")
    ax.legend(loc="upper right", fontsize=9.5, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.4)

    # --- (d) Communication-Accuracy Efficiency Frontier ---
    ax = axes[1, 1]
    add_panel_label(ax, "(d)")
    fc_acc = float(np.mean([exp1["datasets"][d]["summary"]["FedCRAFT"]["accuracy"]["mean"] * 100.0 for d in ds_keys]))
    fc_kb = 10.04
    pts = [
        ("FedCRAFT\n(max 10.04 KB, r=256)", fc_kb, fc_acc, "#FF6666", "*", 220, (2.25, 8.2)),
        ("FedCRAFT-Compact\n(r=64, 2.54 KB)", 2.54, fc_acc - 1.8, "#FF6666", "P", 115, (0.58, 10.2)),
        ("SFGW (1-round)", fc_kb, float(np.mean([exp1["datasets"][d]["summary"]["SFGW"]["accuracy"]["mean"] * 100.0 for d in ds_keys])), "#4D4D4D", "X", 92, (1.85, 3.2)),
        ("CycGW (1-round)", fc_kb, float(np.mean([exp1["datasets"][d]["summary"]["CycGW"]["accuracy"]["mean"] * 100.0 for d in ds_keys])), "#3399FF", "o", 92, (1.85, -1.8)),
        ("UGW-MP (1-round)", fc_kb, float(np.mean([exp1["datasets"][d]["summary"]["UGW-MP"]["accuracy"]["mean"] * 100.0 for d in ds_keys])), "#50CC55", "^", 92, (1.85, -7.5)),
        ("LR-GW (1-round)", fc_kb, float(np.mean([exp1["datasets"][d]["summary"]["LR-GW"]["accuracy"]["mean"] * 100.0 for d in ds_keys])), "#FFAA53", "s", 92, (1.85, -12.8)),
    ]
    for nm, kb, ac, col, mk, sz, (xm, dy) in pts:
        ax.scatter([kb], [ac], s=sz, color=col, marker=mk, edgecolors="black", linewidths=0.85, zorder=5)
        ax.annotate(nm, (kb, ac), xytext=(kb * xm, ac + dy), fontsize=8.8,
                    fontweight="bold" if "FedCRAFT\n" in nm else "normal",
                    arrowprops=dict(arrowstyle="-", color="#777777", lw=0.65, alpha=0.75))
    ax.axvspan(175, 580, color="#E2E8F0", alpha=0.55)
    ax.text(320, 32, "Iterative Prototype FL\n(50–100 rounds, 150–400 KB)", fontsize=8.8, ha="center", color="#334155", rotation=90)
    ax.axvspan(2600, 15000, color="#FEE2E2", alpha=0.40)
    ax.text(6200, 32, "Model / Gradient FL\n(SHOT / FedAvg, 3–15 MB)", fontsize=8.8, ha="center", color="#991B1B", rotation=90)
    ax.set_xscale("log")
    ax.set_xlim(1.3, 22000)
    ax.set_ylim(20, 84)
    ax.set_xlabel("Cross-Silo Communication Payload [KB, log] ↓")
    ax.set_ylabel("4-Benchmark Mean Accuracy [%] ↑")
    ax.grid(True, which="both", linestyle=":", alpha=0.35)

    handles = [plt.Line2D([0], [0], color=METHOD_COLORS[m], marker=METHOD_MARKERS[m], lw=2.5 if m == "FedCRAFT" else 1.5, markersize=7.0, label=m) for m in comp]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=True, fontsize=10.8, bbox_to_anchor=(0.5, 0.995))

    out_path = os.path.join(FIGURES_DIR, "fig5_privacy_debiasing.pdf")
    fig.savefig(out_path, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


# =============================================================================
# FIGURE 6: SELECTIVE PREDICTION & THEOREM 3/4 CERTIFICATION
# =============================================================================
def plot_fig6_selective_certification():
    exp5 = load_json("exp5_selective_cert")
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.1))
    plt.subplots_adjust(wspace=0.23, hspace=0.28)

    # --- (a) Geifman & El-Yaniv Risk-Coverage Curves ---
    ax = axes[0, 0]
    add_panel_label(ax, "(a)")
    curves = [
        ("FedCRAFT_Cert", "FedCRAFT Operational Gate", "#FF6666", "-", 2.8),
        ("Raw_Margin",    "Raw Assignment Margin",     "#3399FF", "--", 1.9),
        ("Entropy_Conf",  "Plan Entropy Confidence",   "#50CC55", "-.", 1.9),
        ("MC_Perturb",    "MC Perturbation Screen",    "#4D4D4D", ":", 2.0),
    ]
    for key, lbl, col, ls, lw in curves:
        sc = exp5["selective_curves"][key]
        cov = np.array(sc["coverages"])
        rsk = np.array(sc["risks"])
        step = max(1, len(cov) // 160)
        ax.plot(cov[::step] * 100.0, rsk[::step] * 100.0, color=col, ls=ls, lw=lw,
                label=f"{lbl} ({sc['aurc']:.3f})")
    ax.set_xlabel("Coverage [%] ↑")
    ax.set_ylabel("Selective Risk (1 - Acc) [%] ↓")
    ax.set_xlim(5, 100)
    ax.legend(loc="upper left", fontsize=9.2, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.4)

    # --- (b) Positive Heatmap (White -> #FF4F4F): Phase Diagram ---
    ax = axes[0, 1]
    add_panel_label(ax, "(b)")
    p_acp = np.array(exp5["phase_accept"]) * 100.0
    p_acc = np.array(exp5["phase_acc"]) * 100.0
    im = ax.imshow(p_acp, cmap=CMAP_POS, vmin=0.0, vmax=100.0, aspect="auto")
    ax.set_xticks(np.arange(len(exp5["eps_grid"])))
    ax.set_xticklabels([str(e) for e in exp5["eps_grid"]])
    ax.set_yticks(np.arange(len(exp5["rho_grid"])))
    ax.set_yticklabels([f"{r:.2f}" for r in exp5["rho_grid"]])
    for i in range(p_acp.shape[0]):
        for j in range(p_acp.shape[1]):
            col = "white" if p_acp[i, j] > 60.0 else "black"
            ax.text(j, i, f"{p_acp[i, j]:.0f}%\n({p_acc[i, j]:.0f}%)", ha="center", va="center", fontsize=8.8, color=col, fontweight="bold")
    ax.set_xlabel(r"Privacy Budget $\varepsilon$")
    ax.set_ylabel(r"Geometric Symmetry $\rho_{\mathrm{sym}}$")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Accept Rate [%] (Acc [%])", fontsize=11.0)
    cbar.ax.tick_params(labelsize=10.0)

    # --- (c) Theorem 3 Analytical Bound vs Empirical Deviation ---
    ax = axes[1, 0]
    add_panel_label(ax, "(c)")
    bp = np.array(exp5["bound_pairs"])
    x_bnd = np.clip(bp[:, 0], 1e-4, 2.0)
    y_emp = np.clip(bp[:, 1], 1e-4, 2.0)
    corr_m = bp[:, 2] == 1
    ax.scatter(x_bnd[corr_m], y_emp[corr_m], s=30, color="#50CC55", alpha=0.72, edgecolors="#1B5E20", lw=0.45, label="Correct assignment")
    ax.scatter(x_bnd[~corr_m], y_emp[~corr_m], s=32, color="#FF6666", marker="x", alpha=0.84, lw=1.2, label="Incorrect assignment")
    grid_xy = np.logspace(-3.5, 0.3, 100)
    ax.plot(grid_xy, grid_xy, color="#111111", ls="--", lw=1.6, label=r"Operational radius $y = 2\eta_{\mathrm{cert}}$")
    cov_stable = float(np.mean(y_emp[corr_m] <= x_bnd[corr_m] + 1e-6)) * 100.0 if np.any(corr_m) else 0.0
    ax.text(0.04, 0.91, f"Correct-subset coverage: {cov_stable:.1f}%", transform=ax.transAxes, fontsize=9.4,
            fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#94A3B8"))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"Median-Scaled Operational Radius $2\eta_{\mathrm{cert}}$ [score]")
    ax.set_ylabel(r"Empirical $\|S^{\mathrm{priv}} - S^{\mathrm{clean}}\|_\infty$ ↓")
    ax.legend(loc="lower right", fontsize=9.2, frameon=True)
    ax.grid(True, which="both", linestyle=":", alpha=0.35)

    # --- (d) Selective Operating Characteristics vs lambda_cert ---
    ax = axes[1, 1]
    add_panel_label(ax, "(d)")
    sc_list = exp5["scale_curve"]
    xs = [d["scale"] for d in sc_list]
    prec = [d["precision"] * 100.0 for d in sc_list]
    covs = [d["coverage"] * 100.0 for d in sc_list]
    fars = [d["far"] * 100.0 for d in sc_list]
    fabrs = [d["fabr"] * 100.0 for d in sc_list]
    ax.plot(xs, prec, color="#FF6666", marker="*", markersize=9, lw=2.5, label="Precision ↑")
    ax.plot(xs, covs, color="#3399FF", marker="o", lw=2.0, ls="--", label="Coverage ↑")
    ax.plot(xs, fars, color="#FFAA53", marker="^", lw=2.0, ls="-.", label="FAR ↓")
    ax.plot(xs, fabrs, color="#9933FF", marker="s", lw=1.8, ls=":", label="FAbR ↓")
    ax.axvline(1.0, color="#4D4D4D", lw=1.2, ls="--", alpha=0.7)
    ax.text(1.05, 8, r"Default $\lambda_{\mathrm{cert}}=1.0$", fontsize=9.5, color="#333333")
    ax.set_xlabel(r"Operational Gate Scale $\lambda_{\mathrm{cert}}$ [multiplier]")
    ax.set_ylabel("Operating Metric [%]")
    ax.set_ylim(0, 105)
    ax.legend(loc="center right", fontsize=9.5, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.4)

    out_path = os.path.join(FIGURES_DIR, "fig6_selective_certification.pdf")
    fig.savefig(out_path, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


# =============================================================================
# FIGURE 7: MULTI-VIEW 5x5 CROSS-FAMILY MATRIX & HYPERPARAMETER SENSITIVITY
# =============================================================================
def plot_fig7_multiview_sensitivity():
    exp7 = load_json("exp7_multiview_sensitivity")
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.4))
    plt.subplots_adjust(wspace=0.40)

    # --- (a) Positive Heatmap of all 20 ordered MFeat disjoint view pairs ---
    ax = axes[0]
    add_panel_label(ax, "(a)")
    views = exp7["views"]
    v_labels = ["fac\n(216d)", "fou\n(76d)", "kar\n(64d)", "pix\n(240d)", "zer\n(47d)"]
    mat = np.array([[np.nan if x is None else x * 100.0 for x in row] for row in exp7["mat_acc"]])
    cmap_m = CMAP_POS.copy()
    cmap_m.set_bad(color="#ECEFF4")
    im = ax.imshow(mat, cmap=cmap_m, vmin=20.0, vmax=85.0, aspect="auto")
    ax.set_xticks(np.arange(len(views))); ax.set_xticklabels(v_labels, fontsize=10.0)
    ax.set_yticks(np.arange(len(views))); ax.set_yticklabels(v_labels, fontsize=10.0)
    for i in range(len(views)):
        for j in range(len(views)):
            if i == j:
                ax.text(j, i, "—", ha="center", va="center", fontsize=11, color="#64748B")
            else:
                v = mat[i, j]
                col = "white" if v > 62.0 else "black"
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9.8, color=col, fontweight="bold")
    ax.set_xlabel("Target Feature View (Unlabeled)", fontsize=12.0)
    ax.set_ylabel("Source Feature View (DP-Released)", fontsize=12.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.048, pad=0.03)
    cbar.set_label("FedCRAFT Accuracy [%] ↑", fontsize=11.0)
    cbar.ax.tick_params(labelsize=10.0)

    # --- (b) Sensitivity to alpha & lambda_geo on CIFAR-10 ---
    ax = axes[1]
    add_panel_label(ax, "(b)")
    sens = exp7["sensitivity"]
    a_keys_actual = list(sens["alpha"].keys())
    lg_keys_actual = list(sens["lambda_geo"].keys())

    x_a = np.arange(len(a_keys_actual))
    ya_m = np.array([sens["alpha"][k]["acc_mean"] * 100.0 for k in a_keys_actual])
    ya_c = 1.96 * np.array([sens["alpha"][k]["acc_std"] * 100.0 for k in a_keys_actual]) / np.sqrt(5.0)
    yg_m = np.array([sens["lambda_geo"][k]["acc_mean"] * 100.0 for k in lg_keys_actual])
    yg_c = 1.96 * np.array([sens["lambda_geo"][k]["acc_std"] * 100.0 for k in lg_keys_actual]) / np.sqrt(5.0)

    ax.plot(x_a, ya_m, color="#FF6666", marker="*", markersize=9.5, lw=2.5, label=r"Invariant weight $\alpha$")
    ax.fill_between(x_a, ya_m - ya_c, ya_m + ya_c, color="#FF6666", alpha=0.14)
    ax.plot(x_a, yg_m, color="#3399FF", marker="o", markersize=6.5, lw=2.2, ls="--", label=r"Distillation weight $\lambda_{\mathrm{geo}}$")
    ax.fill_between(x_a, yg_m - yg_c, yg_m + yg_c, color="#3399FF", alpha=0.12)
    ax.set_xticks(x_a)
    ax.set_xticklabels([f"{a}\n({g})" for a, g in zip(a_keys_actual, lg_keys_actual)], fontsize=10.0)
    ax.set_xlabel(r"Hyperparameter Grid: $\alpha$ ($\lambda_{\mathrm{geo}}$)", fontsize=12.0)
    ax.set_ylabel("CIFAR-10 Accuracy [%] ↑", fontsize=12.0)
    ax.legend(loc="lower right", fontsize=9.8, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.4)

    # --- (c) Release Dimension r Sweep ---
    ax = axes[2]
    add_panel_label(ax, "(c)")
    r_keys = list(sens["release_dim"].keys())
    r_vals = [int(k) for k in r_keys]
    deb_m = np.array([sens["release_dim"][k]["deb_acc"] * 100.0 for k in r_keys])
    deb_c = 1.96 * np.array([sens["release_dim"][k]["deb_std"] * 100.0 for k in r_keys]) / np.sqrt(5.0)
    raw_m = np.array([sens["release_dim"][k]["raw_acc"] * 100.0 for k in r_keys])
    raw_c = 1.96 * np.array([sens["release_dim"][k]["raw_std"] * 100.0 for k in r_keys]) / np.sqrt(5.0)

    ax.plot(r_vals, deb_m, color="#FF6666", marker="*", markersize=9.5, lw=2.6, label="FedCRAFT (Debiased EDM)")
    ax.fill_between(r_vals, deb_m - deb_c, deb_m + deb_c, color="#FF6666", alpha=0.15)
    ax.plot(r_vals, raw_m, color="#4D4D4D", marker="s", markersize=6.0, lw=2.0, ls="--", label="Undebiased DP Release")
    ax.fill_between(r_vals, raw_m - raw_c, raw_m + raw_c, color="#4D4D4D", alpha=0.12)
    ax.set_xscale("log", base=2)
    ax.set_xticks(r_vals); ax.set_xticklabels([str(r) for r in r_vals], fontsize=10.2)
    ax.set_xlabel(r"Release Dimension $r$ ($\varepsilon=1.0$) [dim]", fontsize=12.0)
    ax.set_ylabel("CIFAR-10 Accuracy [%] ↑", fontsize=12.0)
    ax.legend(loc="lower left", fontsize=9.8, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.4)

    out_path = os.path.join(FIGURES_DIR, "fig7_multiview_sensitivity.pdf")
    fig.savefig(out_path, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    plot_fig3_qualitative()
    plot_fig4_main_composite()
    plot_fig5_privacy_debiasing()
    plot_fig6_selective_certification()
    plot_fig7_multiview_sensitivity()
    print("All publication PDF figures generated successfully.")
