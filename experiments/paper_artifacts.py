"""
Paper tables (booktabs) and the detection-vs-UAE figure, generated from the analysis outputs.

Run after ranking_analysis, calibration_analysis and shift_detection have written their CSVs:

    python -m experiments.paper_artifacts

Writes:
    OODDetectorsAreUAE/tables/tab_uae_ranking.tex          accuracy-estimation ranks (natural shifts)
    OODDetectorsAreUAE/tables/tab_detection_vs_uae.tex     per-statistic detection AUROC and UAE MAE
    OODDetectorsAreUAE/tables/tab_detection_uae_corr.tex   AUROC-vs-MAE association statistics
    OODDetectorsAreUAE/tables/tab_calibration.tex          calibration on natural shifts
    OODDetectorsAreUAE/figures/detection_vs_uae.pdf        scatter + per-block correlations

Synthetic shifts are calibration data only. Detection AUROC and UAE MAE are both measured on the
natural (organic) shift folds.
"""
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr, wilcoxon

from experiments.ranking_analysis import natural_eval_rows

FIG = "figures"
OUT_TAB = "OODDetectorsAreUAE/tables"
OUT_FIG = "OODDetectorsAreUAE/figures"

METHOD_TEX = {
    "Ours-dr95 (nested sel.)": "Ours (DR)",
    "Ours-mean (nested sel.)": "Ours (mean score)",
    "Ours-dr95 (uncalibrated)": "Ours (flag rate, uncalibrated)",
    "NuclearNorm": "Nuclear Norm",
    "LabelShiftL1": "Label-marginal $L_1$",
    "COT": "COT-ER",
    "COT (native)": "COT",
    "MaNo": "MaNo",
    "MaNo (Taylor)": "MaNo (Taylor)$^\\ddagger$",
    "Dispersion": "Dispersion",
    "Reg-ATC": "ATC-ER",
    "ATC-MC": "ATC-MC",
    "ATC-NE": "ATC-NE",
    "MDE": "MDE",
    "DoC": "DoC",
    "AC": "AC",
}
STAT_TEX = {"MSP (= AC, DoC)": "MSP / AC, DoC", "ATC (soft rate)": "ATC soft rate",
            "UniformCE": "Uniform-CE", "NuclearNorm": "Nuclear Norm"}
# Which literature a statistic was proposed in. MSP is the standard OOD-detection baseline
# (Hendrycks & Gimpel) and is also the score AC and DoC average for UAE; predictive entropy is
# likewise an OOD baseline and the score ATC-NE thresholds.
ORIGIN = {
    "kNN": "OOD detector", "ViM": "OOD detector", "ReAct": "OOD detector",
    "Mahalanobis": "OOD detector", "Energy": "OOD detector", "GradNorm": "OOD detector",
    "UniformCE": "OOD detector",
    "MSP (= AC, DoC)": "Both", "Entropy": "Both",
    "ATC (soft rate)": "UAE method", "MDE": "UAE method",
    "NuclearNorm": "UAE method", "COT": "UAE method", "MaNo": "UAE method", "MaNo (Taylor)": "UAE method", "Dispersion": "UAE method",
}
SIGNAL = {
    "kNN": "feature distance", "Mahalanobis": "feature distance", "ViM": "feature + logit",
    "ReAct": "clipped logit", "Energy": "logit", "GradNorm": "gradient", "UniformCE": "logit",
    "MSP (= AC, DoC)": "confidence", "Entropy": "confidence", "ATC (soft rate)": "confidence",
    "MDE": "logit (batch)", "NuclearNorm": "prediction matrix", "COT": "prediction matrix",
    "MaNo": "normalized logits", "MaNo (Taylor)": "normalized logits", "Dispersion": "feature clusters",
}
ORIGIN_LABEL = {"OOD detector": "OOD detector", "UAE method": "UAE method",
                "Both": "Both (OOD baseline and UAE score)"}
# Validated categorical slots 1-3 (all-pairs pass, light surface); marker shape is the
# secondary encoding.
FAMILY_STYLE = {
    "OOD detector": ("#2a78d6", "o"),
    "UAE method": ("#eb6834", "s"),
    "Both": ("#1baf7a", "^"),
}
FAMILY = ORIGIN
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _fmt_p(p):
    return "<0.001" if p < 1e-3 else f"{p:.3f}"


def _tex_p(p):
    return "$<$0.001" if p < 1e-3 else f"{p:.3f}"


def _write(path, body):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(body)
    print(f"wrote {path}")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def detection_vs_uae_frame():
    """Per (Dataset, Model, statistic): detection AUROC and UAE MAE, both over the natural-shift folds."""
    det = natural_eval_rows(pd.read_csv(f"{FIG}/shift_detection_rows.csv"))
    auroc = det.groupby(["Dataset", "Model", "Method"])["AUROC"].mean()

    d = pd.read_csv(f"{FIG}/ranking_detector_rows.csv")
    # our estimator (detection rate, 95% ind_val threshold) with each detector held fixed
    d = d[d["Method"] == "Ours-dr95"].copy()
    d["Method"] = d["feature_name"].replace({"MSP": "MSP (= AC, DoC)"})
    uae = natural_eval_rows(d)

    keys = ["Dataset", "Model", "Method"]
    out = pd.concat([auroc, uae.groupby(keys)["MAE"].mean().rename("MAE")],
                    axis=1).dropna(subset=["AUROC", "MAE"]).reset_index()
    return out


def association_stats(j):
    rows = []
    for label, col in [("Natural shifts", "MAE")]:
        jj = j.dropna(subset=[col])
        within = np.array([spearmanr(g["AUROC"], g[col])[0]
                           for _, g in jj.groupby(["Dataset", "Model"]) if len(g) > 2])
        rho, p = spearmanr(jj["AUROC"], jj[col])
        rows.append({"scope": label, "median_rho": np.median(within),
                     "q25": np.percentile(within, 25), "q75": np.percentile(within, 75),
                     "n_neg": int((within < 0).sum()), "n_blocks": len(within),
                     "wilcoxon_p": wilcoxon(within).pvalue, "pooled_rho": rho, "pooled_p": p,
                     "n": len(jj), "within": within})
    return rows


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
def table_detection_vs_uae(j):
    per = j.groupby("Method")[["AUROC", "MAE"]].mean()
    per = per.sort_values("AUROC", ascending=False)
    per["r_auc"] = per["AUROC"].rank(ascending=False).astype(int)
    per["r_mae"] = per["MAE"].rank().astype(int)
    rho, p = spearmanr(per["AUROC"], per["MAE"])
    tau = kendalltau(per["AUROC"], per["MAE"])[0]
    best_auc, best_mae = per["AUROC"].max(), per["MAE"].min()
    lines = []
    fam_prev = None
    for name, r in per.iterrows():
        a = f"{r['AUROC']:.3f}"
        e = f"{r['MAE']:.3f}"
        a = rf"\textbf{{{a}}}" if r["AUROC"] == best_auc else a
        e = rf"\textbf{{{e}}}" if r["MAE"] == best_mae else e
        lines.append(f"{STAT_TEX.get(name, name)} & {ORIGIN.get(name, '')} & {SIGNAL.get(name, '')} & "
                     f"{a} & {int(r['r_auc'])} & {e} & {int(r['r_mae'])} \\\\")
    body = rf"""\begin{{table}}[t]
\centering
\caption{{Per-datum OOD detection and unsupervised accuracy estimation for the same detector.
Detection AUROC separates individual inputs of a natural shift from individual in-distribution test inputs,
with each score oriented a priori as in our detection rate.
UAE MAE is the error of our estimator (detection rate, linear map calibrated on synthetic shifts) with that
detector held fixed, on the same natural shifts. MSP is the standard OOD
baseline and also the score that AC and DoC average for UAE. Means over
{j[['Dataset', 'Model']].drop_duplicates().shape[0]} dataset--architecture blocks; ranks are 1 = best.
Across statistics, Spearman $\rho={rho:.2f}$ ($p={_fmt_p(p)}$), Kendall $\tau={tau:.2f}$.}}
\label{{tab:detection_vs_uae}}
\small
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lllcrcc}}
\toprule
 & & & \multicolumn{{2}}{{c}}{{Shift detection}} & \multicolumn{{2}}{{c}}{{UAE}} \\
\cmidrule(lr){{4-5}}\cmidrule(lr){{6-7}}
Statistic & Proposed as & Signal & AUROC $\uparrow$ & Rank & MAE $\downarrow$ & Rank \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}}}
\end{{table}}
"""
    _write(f"{OUT_TAB}/tab_detection_vs_uae.tex", body)
    return per, rho, p, tau


def table_association(stats):
    lines = [f"{s['scope']} & {s['median_rho']:.2f} & [{s['q25']:.2f}, {s['q75']:.2f}] & "
             f"{s['n_neg']}/{s['n_blocks']} & {_tex_p(s['wilcoxon_p'])} & {s['pooled_rho']:.2f} & "
             f"{_tex_p(s['pooled_p'])} \\\\" for s in stats]
    body = rf"""\begin{{table}}[t]
\centering
\caption{{Association between a statistic's shift-detection AUROC and its UAE error, both measured on
natural shifts (synthetic shifts only calibrate the UAE maps). Within-block:
Spearman $\rho$ across statistics inside each dataset--architecture block; negative values mean
better detectors are better accuracy estimators. The Wilcoxon signed-rank test asks whether the
block-level $\rho$ are centred on zero. Pooled: Spearman $\rho$ over all (block, statistic) pairs,
which mixes between-dataset differences.}}
\label{{tab:detection_uae_corr}}
\small
\begin{{tabular}}{{lcccccc}}
\toprule
 & \multicolumn{{4}}{{c}}{{Within block}} & \multicolumn{{2}}{{c}}{{Pooled}} \\
\cmidrule(lr){{2-5}}\cmidrule(lr){{6-7}}
UAE error on & Median $\rho$ & IQR & $\rho<0$ & Wilcoxon $p$ & $\rho$ & $p$ \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    _write(f"{OUT_TAB}/tab_detection_uae_corr.tex", body)


def table_uae_ranking():
    s = pd.read_csv(f"{FIG}/ranking_methods_summary.csv", index_col=0)
    s = s[s["scope"] == "Organic"].sort_values("avg_rank")
    o = pd.read_csv(f"{FIG}/ranking_methods_omnibus.csv").set_index("scope").loc["Organic"]
    w = pd.read_csv(f"{FIG}/ranking_methods_organic_wilcoxon_holm.csv")
    ours = "Ours-dr95 (nested sel.)"
    w = w[w["p_holm_control"].notna()]
    p_ctrl = {(r["method_2"] if r["method_1"] == ours else r["method_1"]): r["p_holm_control"] for _, r in w.iterrows()}
    best = {"avg_rank": s["avg_rank"].min(), "mean_MAE": s["mean_MAE"].min()}

    def cell(v, c, fmt):
        t = fmt.format(v)
        return rf"\textbf{{{t}}}" if np.isclose(v, best[c]) else t

    lines = []
    for m, r in s.iterrows():
        p = p_ctrl.get(m)
        pt = "--" if p is None else (_tex_p(p) + ("$^*$" if p < 0.05 else ""))
        lines.append(f"{METHOD_TEX.get(m, m)} & {cell(r['avg_rank'], 'avg_rank', '{:.2f}')} & "
                     f"{cell(r['mean_MAE'], 'mean_MAE', '{:.3f}')} & {int(r['wins'])} & {pt} \\\\")
    n = int(o["n_blocks"])
    body = rf"""\begin{{table}}[t]
\centering
\caption{{Unsupervised accuracy estimation on natural shifts: average rank of each method across {n}
dataset--architecture blocks (1 = lowest MAE) and mean MAE over the blocks. Synthetic shifts serve only
as calibration data (linear map, detector selection); our estimator selects the detector whose
linear map has the highest $R^2$ on the synthetic calibration shifts. Friedman test $p{'<0.001' if o['friedman_p'] < 1e-3 else '=' + format(o['friedman_p'], '.3f')}$,
Kendall's $W={o['kendalls_W']:.2f}$ (rank agreement across blocks). Wins = blocks in which the method has
the lowest MAE. $p$: two-sided Wilcoxon signed-rank test against Ours (DR) over blocks, Holm-corrected
over the comparisons with Ours ($^*$: $p<0.05$).}}
\label{{tab:uae_ranking}}
\small
\begin{{tabular}}{{lcccc}}
\toprule
Method & Avg. rank $\downarrow$ & MAE $\downarrow$ & Wins & $p_{{\mathrm{{Holm}}}}$ vs.\ ours \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    _write(f"{OUT_TAB}/tab_uae_ranking.tex", body)


def table_calibration():
    n = pd.read_csv(f"{FIG}/calibration_organic_pooled.csv", index_col=0)
    n = n.sort_values("binned_CE")
    lines = []
    for m, r in n.iterrows():
        lines.append(f"{METHOD_TEX.get(m, m)} & {r['bias']:+.3f} & {r['slope']:.2f} & {r['R2']:.2f} & "
                     f"{r['binned_CE']:.3f} & {100 * r['missed_rate']:.0f}\\% \\\\")
    body = rf"""\begin{{table}}[t]
\centering
\caption{{Calibration of predicted against observed accuracy on natural shifts
({int(n['n'].iloc[0])} folds per method, {int(n['n_large'].iloc[0])} accuracy drops larger than 0.2).
Bias: mean of predicted minus observed accuracy (positive values overstate accuracy). Slope and $R^2$:
least-squares fit of predicted on observed accuracy (slope 1 is ideal; slopes below 1 compress large
accuracy drops toward InD accuracy). Binned CE: calibration error over observed-accuracy bins of width
0.1. Missed: share of accuracy drops larger than 0.2 whose accuracy is overestimated by more than 0.1,
the failure that hides degradation from a monitor.}}
\label{{tab:calibration}}
\small
\begin{{tabular}}{{lccccc}}
\toprule
Method & Bias & Slope & $R^2$ & Binned CE & Missed \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    _write(f"{OUT_TAB}/tab_calibration.tex", body)


# ----------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------
def figure_detection_vs_uae(j, per, rho, p, stats):
    matplotlib.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                                "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT})
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [2.3, 1]})

    # (a) per-statistic means, per-block points faint behind them
    for fam, (col, mk) in FAMILY_STYLE.items():
        blk = j[j["Method"].map(FAMILY) == fam]
        ax.scatter(blk["AUROC"], blk["MAE"], s=10, marker=mk, color=col, alpha=0.18, lw=0, zorder=1)
    for name, r in per.iterrows():
        col, mk = FAMILY_STYLE[FAMILY.get(name, "OOD detector")]
        ax.scatter(r["AUROC"], r["MAE"], s=46, marker=mk, color=col, edgecolor="white", lw=1.2, zorder=3)
    coef = np.polyfit(per["AUROC"], per["MAE"], 1)
    xs = np.linspace(per["AUROC"].min() - 0.02, per["AUROC"].max() + 0.02, 50)
    ax.plot(xs, np.polyval(coef, xs), color=MUTED, lw=1, ls="--", zorder=2)
    # Label positions in data coordinates (x, y, ha), with thin leader lines; placed for the natural-shift
    # positions of the statistic means so that labels do not overlap. Statistics without an entry get a small offset.
    label_at = {"GradNorm": (0.572, 0.200, "center"), "ReAct": (0.64, 0.160, "center"),
                "UniformCE": (0.645, 0.214, "right"), "Energy": (0.70, 0.190, "left"),
                "Entropy": (0.665, 0.236, "right"), "MSP (= AC, DoC)": (0.705, 0.236, "left"),
                "Mahalanobis": (0.73, 0.140, "right"), "ViM": (0.772, 0.180, "left"),
                "kNN": (0.778, 0.125, "left")}
    for name, r in per.iterrows():
        if name in label_at:
            x, y, ha = label_at[name]
            ax.annotate(STAT_TEX.get(name, name), (r["AUROC"], r["MAE"]), xytext=(x, y), textcoords="data",
                        fontsize=7, color=TEXT, ha=ha, va="center",
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=1, shrinkB=3))
        else:
            ax.annotate(STAT_TEX.get(name, name), (r["AUROC"], r["MAE"]), xytext=(5, 3),
                        textcoords="offset points", fontsize=7, color=TEXT)
    ax.set_xlabel("Per-datum OOD detection AUROC (natural shifts) →")
    ax.set_ylabel("UAE MAE (natural shifts) ↓")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    hi = max(per["MAE"].max(), 0.2) * 1.15
    ax.set_ylim(0, min(hi, j["MAE"].quantile(0.97) * 1.05))
    ax.set_title(f"(a) Statistic means; faint: per block\nacross statistics Spearman ρ = {rho:.2f} "
                 f"(p = {_fmt_p(p)})", fontsize=8, loc="left")
    handles = [plt.Line2D([], [], marker=mk, ls="", color=col, markeredgecolor="white", markersize=6,
                          label=ORIGIN_LABEL[fam]) for fam, (col, mk) in FAMILY_STYLE.items()
               if (per.index.map(FAMILY) == fam).any()]
    ax.legend(handles=handles, frameon=False, fontsize=6.5, loc="lower left")

    # (b) within-block Spearman rho, per UAE scope
    labels = [s["scope"] for s in stats]
    rng = np.random.default_rng(0)
    for i, s in enumerate(stats):
        w = s["within"]
        ax2.scatter(np.full(len(w), i) + rng.uniform(-0.12, 0.12, len(w)), w, s=12, color="#2a78d6",
                    alpha=0.6, lw=0)
        ax2.hlines(s["median_rho"], i - 0.25, i + 0.25, color=TEXT, lw=1.6)
        ax2.annotate(f"{s['n_neg']}/{s['n_blocks']} < 0\np {'< 0.001' if s['wilcoxon_p'] < 1e-3 else '= ' + _fmt_p(s['wilcoxon_p'])}",
                     (i, 1.0), ha="center", va="top", fontsize=6.5, color=MUTED)
    ax2.axhline(0, color=MUTED, lw=0.8)
    ax2.set_xticks(range(len(labels)))
    ax2.set_xticklabels(labels)
    ax2.set_xlim(-0.6, len(labels) - 0.4)
    ax2.set_ylim(-1.05, 1.05)
    ax2.set_ylabel("Within-block Spearman ρ")
    ax2.set_xlabel("UAE error measured on")
    ax2.grid(axis="y", color=GRID, lw=0.6)
    ax2.set_axisbelow(True)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    ax2.set_title("(b) Per block (bar: median)", fontsize=8, loc="left")
    fig.tight_layout()
    os.makedirs(OUT_FIG, exist_ok=True)
    fig.savefig(f"{OUT_FIG}/detection_vs_uae.pdf", bbox_inches="tight")
    fig.savefig(f"{FIG}/detection_vs_uae.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT_FIG}/detection_vs_uae.pdf")


def run():
    j = detection_vs_uae_frame()
    j.to_csv(f"{FIG}/detection_vs_uae_joined.csv", index=False)
    stats = association_stats(j)
    per, rho, p, tau = table_detection_vs_uae(j)
    table_association(stats)
    # The ranking table of the paper (all detectors + UAE methods) is written by experiments/detector_vs_uae.py.
    table_calibration()
    figure_detection_vs_uae(j, per, rho, p, stats)


if __name__ == "__main__":
    matplotlib.use("Agg")
    run()
