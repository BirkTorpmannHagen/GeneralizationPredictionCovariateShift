"""
Remaining paper figures and tables for OODDetectorsAreUAE/, from the cached per-sample scores and
the outputs of ranking_analysis / calibration_analysis / shift_detection.

    python -m experiments.paper_figures

Protocol (identical to ranking_analysis): synthetic shifts are calibration data only; the regression
is fit on all synthetic calibration families; our detector is chosen by leave-one-family-out on those
families; the detection rate uses the InD 0.95-quantile threshold; evaluation covers the natural
(organic) shift folds only (no synthetic folds, no ind_test). The DR-vs-accuracy and signed-rho
figures characterise the synthetic calibration data, not estimator accuracy.
"""
import os
import pickle

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression

from experiments.ablations import dr_calibration
from experiments.accuracy_prediction import pre_predictions
from experiments.calibration_analysis import _calib_metrics, with_accuracy
from experiments.ranking_analysis import (CLASSIFICATION, CLASSIFIERS, SEGMENTORS, _inner_loso_mae,
                                          EXCLUDED_NATURAL_FOLDS, _nested_selection_rows, select_detector, _perfold_tables, cd_diagram,
                                          natural_eval_rows,
                                          valid_candidates, rank_matrix)
from utils import DSD_LUT, DSD_PRINT_LUT, FEATURE_COLUMN_ALIAS, load_data

FIG = "figures"
PAPER = "OODDetectorsAreUAE"
CACHE = f"{FIG}/perfold_tables.pkl"
# The polyp segmentation benchmark is not part of the paper (only ours and PRE apply there, and the detection-rate
# signal is unreliable); set to True to include it in the per-benchmark table and figures again.
INCLUDE_POLYP = False
DATASETS_ALL = CLASSIFICATION + (["Polyp"] if INCLUDE_POLYP else [])
DS_TEX = {"CCT": "CCT", "OfficeHome": "OfficeHome", "Office31": "Office31", "NICO": "NICO",
          "Camelyon17": "Camelyon17", "IWildCam": "iWildCam", "ImageNet": "ImageNet", "Polyp": "Polyp"}
METHOD_TEX = {
    "Ours-dr95 (nested sel.)": "Ours (DR)", "Ours-mean (nested sel.)": "Ours (mean score)",
    "Ours-dr95 (uncalibrated)": "Ours (flag rate, uncalibrated)",
    "NuclearNorm": "Nuclear Norm", "LabelShiftL1": "Label-marginal $L_1$", "COT": "COT-ER",
    "COT (native)": "COT", "MaNo": "MaNo", "Dispersion": "Dispersion",
    "Reg-ATC": "ATC-ER", "ATC-MC": "ATC-MC",
    "ATC-NE": "ATC-NE", "MDE": "MDE", "DoC": "DoC", "AC": "AC", "PRE": "PRE", "PRE-0": "PRE-0",
}
METHOD_PLAIN = {k: v.replace("$L_1$", "L1") for k, v in METHOD_TEX.items()}
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # validated, adjacent pairs
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1))]
MARKERS = ["o", "s", "^", "D", "v"]
FAMILY = {"kNN": 0, "ViM": 0, "ReAct": 0, "Mahalanobis": 0, "Energy": 1, "GradNorm": 1,
          "UniformCE": 1, "Entropy": 2, "MSP": 2}
FAMILY_NAME = ["Feature distance / hybrid", "Logit score", "Confidence"]
FAMILY_MARK = ["o", "s", "^"]


def _style():
    matplotlib.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                                "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
                                "axes.spines.top": False, "axes.spines.right": False})


def _grid(ax, axis="both"):
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def _write(path, body):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(body)
    print("wrote", path)


def _save(fig, name):
    os.makedirs(f"{PAPER}/figures", exist_ok=True)
    fig.savefig(f"{PAPER}/figures/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{FIG}/{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"{PAPER}/figures/{name}.pdf")


def _facets(n, panel_w=1.8, panel_h=1.75, sharex=False, sharey=False):
    """Column-wrapped facet grid: <= 3 panels in one row, otherwise two rows with the shorter
    bottom row centred (4 -> 2+2, 6 -> 3+3, 7 -> 4+3). Returns (fig, axes, first_col) where
    first_col[i] says whether panel i starts a row (gets the y-label)."""
    ncol = n if n <= 3 else int(np.ceil(n / 2))
    nrow = int(np.ceil(n / ncol))
    fig = plt.figure(figsize=(panel_w * ncol, panel_h * nrow + 0.35))
    gs = fig.add_gridspec(nrow, 2 * ncol)
    axes, first_col = [], []
    for i in range(n):
        r, c = divmod(i, ncol)
        in_row = min(ncol, n - r * ncol)
        off = ncol - in_row  # centre a short last row (in half-column units)
        kw = {}
        if axes and sharex:
            kw["sharex"] = axes[0]
        if axes and sharey:
            kw["sharey"] = axes[0]
        axes.append(fig.add_subplot(gs[r, off + 2 * c: off + 2 * c + 2], **kw))
        first_col.append(c == 0)
    if sharey:
        for ax, fc in zip(axes, first_col):
            if not fc:
                ax.tick_params(labelleft=False)
    return fig, axes, first_col


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def tables():
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            t = pickle.load(f)
    else:
        t = _perfold_tables(CLASSIFICATION, CLASSIFIERS)
        t.update(_perfold_tables(["Polyp"], SEGMENTORS))
        with open(CACHE, "wb") as f:
            pickle.dump(t, f)
    return {k: v for k, v in t.items() if k[0] in DATASETS_ALL}


def method_rows(t):
    """All methods' per-fold rows on every dataset, Polyp included (ours + PRE only there)."""
    rows = pd.read_csv(f"{FIG}/ranking_method_rows.csv")
    polyp = {k: v for k, v in t.items() if k[0] == "Polyp"}
    extra = [_nested_selection_rows(polyp, agg) for agg in ("dr95", "mean")]
    pre = pre_predictions()
    pre = pre[pre["Method"] == "PRE"]
    pre["feature_name"] = pre["feature_name"].replace({"Entropy": "UniformCE"})
    rows = pd.concat([rows] + extra + [pre], ignore_index=True)
    return natural_eval_rows(rows[rows["Dataset"].isin(DATASETS_ALL)])


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
MODEL_TEX = {"resnet": "ResNet-101", "vit": "ViT-B/16"}


def table_mae_per_dataset(rows):
    """Per-benchmark MAE on natural shifts, reported separately for each architecture."""
    order = ["Ours-dr95 (nested sel.)", "Ours-mean (nested sel.)", "MaNo", "Dispersion", "NuclearNorm", "COT", "LabelShiftL1",
             "Reg-ATC", "ATC-MC", "MDE", "DoC", "AC", "PRE"]
    order = [m for m in order if m in rows["Method"].unique()]
    blk = rows.groupby(["Model", "Method", "Dataset"])["MAE"].mean().unstack()
    lines, pivs = [], {}
    for model in CLASSIFIERS:
        piv = blk.loc[model].reindex(index=order, columns=DATASETS_ALL).dropna(how="all")
        pivs[model] = piv
        best = piv.min(axis=0)
        mean = piv[CLASSIFICATION].mean(axis=1)
        mean[piv[CLASSIFICATION].isna().any(axis=1)] = np.nan
        lines.append(rf"\midrule\multicolumn{{{len(DATASETS_ALL) + 2}}}{{l}}{{\textit{{{MODEL_TEX.get(model, model)}}}}} \\")
        for m in piv.index:
            cells = []
            for d in DATASETS_ALL:
                v = piv.loc[m, d]
                cells.append("--" if pd.isna(v) else (rf"\textbf{{{v:.3f}}}" if np.isclose(v, best[d]) else f"{v:.3f}"))
            c = mean[m]
            cells.append("--" if pd.isna(c) else (rf"\textbf{{{c:.3f}}}" if np.isclose(c, mean.min()) else f"{c:.3f}"))
            lines.append(f"{METHOD_TEX[m]} & " + " & ".join(cells) + r" \\")
    head = " & ".join(DS_TEX[d] for d in DATASETS_ALL)
    body = rf"""\begin{{tabular}}{{l{'c' * len(DATASETS_ALL)}c}}
\toprule
 & {head} & Mean \\
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
"""
    _write(f"{PAPER}/tables/mae_per_dataset.tex", body)
    return pivs


def table_pairwise():
    w = pd.read_csv(f"{FIG}/ranking_methods_organic_wilcoxon_holm.csv")
    ours = "Ours-dr95 (nested sel.)"
    w = w[(w["method_1"] == ours) | (w["method_2"] == ours)].copy()
    out = []
    for _, r in w.iterrows():
        flip = r["method_2"] == ours
        other = r["method_1"] if flip else r["method_2"]
        mo, mx = (r["mean_mae_2"], r["mean_mae_1"]) if flip else (r["mean_mae_1"], r["mean_mae_2"])
        wo, wx = (r["wins_2"], r["wins_1"]) if flip else (r["wins_1"], r["wins_2"])
        p = r["p_holm_control"] if "p_holm_control" in r and pd.notna(r["p_holm_control"]) else r["p_holm"]
        out.append((other, mo, mx, int(wo), int(wx), p))
    out.sort(key=lambda x: x[2])
    lines = [f"{METHOD_TEX.get(o, o)} & {mx:.3f} & {mo - mx:+.3f} & {wo}/{wo + wx} & "
             f"{'$<$0.001' if p < 1e-3 else f'{p:.3f}'}{'$^*$' if p < 0.05 else ''} \\\\"
             for o, mo, mx, wo, wx, p in out]
    body = rf"""\begin{{tabular}}{{lcccc}}
\toprule
Comparison method & MAE & $\Delta$MAE (ours $-$ method) & Ours wins & $p_{{\mathrm{{Holm}}}}$ \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
"""
    _write(f"{PAPER}/tables/pairwise_tests.tex", body)


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def fig_dr_vs_acc(t):
    """Calibration-data characterisation, one row per architecture and one panel per dataset. Each panel shows the
    detector that our estimator selects for that (dataset, architecture) on the synthetic calibration shifts (not the
    best combination): synthetic calibration folds grey, natural shifts highlighted.
    (accuracy = InD-val accuracy - gap, so rho(DR, acc) = -rho(DR, gap).)"""
    _style()
    n = len(DATASETS_ALL)
    fig, axes = plt.subplots(len(CLASSIFIERS), n, figsize=(1.0 * n, 1.25 * len(CLASSIFIERS) + 0.3), squeeze=False)
    for i, m in enumerate(CLASSIFIERS):
        for k, ds in enumerate(DATASETS_ALL):
            ax = axes[i, k]
            cands = valid_candidates({det: pf for (d, mm, det, agg), pf in t.items() if (d, mm, agg) == (ds, m, "dr95")},
                                     "dr95")
            pools = {det: pf[(pf["category"] == "Synthetic") & (pf["shift_type"] != "ind")] for det, pf in cands.items()}
            det = select_detector(pools)
            pf = cands[det]
            ind_acc = float((pf["Accuracy"] + pf["gap"]).median())
            pf = pf[pf["fold"] != "ind_val"].assign(acc=lambda d: ind_acc - d["gap"])
            syn = pf[(pf["category"] == "Synthetic") & (pf["shift_type"] != "ind")]
            org = pf[(pf["category"] == "Organic") & ~pf["fold"].isin(("ind_test",) + EXCLUDED_NATURAL_FOLDS)]
            rho = spearmanr(syn["stat"], syn["acc"])[0]
            ax.scatter(syn["stat"], syn["acc"], s=3, color="#9a9890", alpha=0.6, lw=0, label="synthetic (calibration)")
            ax.scatter(org["stat"], org["acc"], s=16, marker="D", color="#2a78d6", edgecolor="white", lw=0.6,
                       label="natural", zorder=3)
            ax.set_title((f"{DS_TEX[ds]}\n" if i == 0 else "") + f"{DSD_PRINT_LUT.get(det, det).replace('Mahalanobis', 'Mahal.')}, ρ={rho:.2f}",
                         fontsize=6.5, pad=3)
            ax.tick_params(labelsize=5.5, length=2, pad=1)
            if i == len(CLASSIFIERS) - 1:
                ax.set_xlabel("Detection rate", fontsize=6.5, labelpad=1)
            if k == 0:
                ax.set_ylabel(f"{MODEL_TEX.get(m, m)}\nAccuracy", fontsize=6.5, labelpad=1)
            _grid(ax)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.03),
               markerscale=1.5)
    fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.4, rect=(0, 0.04, 1, 1))
    _save(fig, "dr_vs_acc")


def fig_signed_rho(t):
    """Calibration-data characterisation: Spearman rho between DR and accuracy over the synthetic calibration folds
    of each (dataset, architecture, detector)."""
    _style()
    recs = []
    for (d, m, det, agg), pf in t.items():
        if agg != "dr95":
            continue
        pf = pf[(pf["category"] == "Synthetic") & (pf["shift_type"] != "ind")]
        if pf["stat"].nunique() > 1:
            recs.append({"Dataset": d, "Model": m, "det": DSD_PRINT_LUT.get(det, det),
                         "rho": -spearmanr(pf["stat"], pf["gap"])[0]})  # rho(DR, accuracy)
    r = pd.DataFrame(recs).dropna()
    r.to_csv(f"{FIG}/signed_rho_dr95.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 2.4))
    rng = np.random.default_rng(0)
    for i, ds in enumerate(DATASETS_ALL):
        g = r[r["Dataset"] == ds]
        for fam in range(3):
            gg = g[g["det"].map(FAMILY) == fam]
            ax.scatter(i + rng.uniform(-0.22, 0.22, len(gg)), gg["rho"], s=16, marker=FAMILY_MARK[fam],
                       color=SERIES[fam], edgecolor="white", lw=0.5, label=FAMILY_NAME[fam] if i == 0 else None)
        ax.hlines(g["rho"].median(), i - 0.3, i + 0.3, color=TEXT, lw=1.5)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(DATASETS_ALL)))
    ax.set_xticklabels([DS_TEX[d] for d in DATASETS_ALL])
    ax.set_ylabel("Spearman ρ (DR vs. accuracy)\nsynthetic calibration folds")
    ax.set_ylim(-1.05, 1.05)
    _grid(ax, "y")
    ax.legend(frameon=False, fontsize=6.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    _save(fig, "signed_rho")
    return r


def fig_error_per_acc(rows):
    """Absolute error of our DR estimator on each natural-shift fold against the fold's observed accuracy, next to
    the naive estimate (InD accuracy, error = |gap|)."""
    _style()
    ours = with_accuracy(rows[rows["Method"] == "Ours-dr95 (nested sel.)"])
    fig, axes, first_col = _facets(len(DATASETS_ALL), panel_w=1.9, panel_h=1.8, sharey=True)
    for ax, ds in zip(axes, DATASETS_ALL):
        g = ours[ours["Dataset"] == ds].sort_values("observed_acc")
        for x, e, n in zip(g["observed_acc"], g["MAE"], g["observed_gap"].abs()):
            ax.plot([x, x], [e, n], color=GRID, lw=0.8, zorder=1)
        ax.scatter(g["observed_acc"], g["observed_gap"].abs(), s=16, facecolor="white", edgecolor=MUTED, lw=0.8,
                   label="naive (InD accuracy)", zorder=2)
        ax.scatter(g["observed_acc"], g["MAE"], s=16, color="#2a78d6", edgecolor="white", lw=0.5,
                   label="Ours (DR)", zorder=3)
        ax.set_title(DS_TEX[ds], fontsize=8)
        ax.set_xlabel("Observed accuracy")
        _grid(ax)
    for ax, fc in zip(axes, first_col):
        if fc:
            ax.set_ylabel("Absolute error")
    axes[0].set_ylim(0, None)
    axes[0].legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.tight_layout()
    _save(fig, "error_per_acc")


def seq_length(t, lengths=(4, 8, 16, 32, 64, 128, 256, 512), n_seq=30, seed=0):
    """MAE of our DR estimator on sequences of n samples drawn from each natural-shift fold (real per-sample detector
    verdicts and correctness; regression fitted on all synthetic calibration families, detector as in the protocol)."""
    rng = np.random.default_rng(seed)
    out = []
    for ds in CLASSIFICATION:
        for m in CLASSIFIERS:
            cands = valid_candidates({det: pf for (d, mm, det, agg), pf in t.items() if (d, mm, agg) == (ds, m, "dr95")}, "dr95")
            pools = {det: pf[(pf["category"] == "Synthetic")] for det, pf in cands.items()}
            if not pools:
                continue
            fams = set().union(*[set(p["shift_type"]) for p in pools.values()])
            det = select_detector({d: p[p["shift_type"] != "ind"] for d, p in pools.items()})
            tr = pools[det]
            reg = LinearRegression().fit(tr[["stat"]].values, tr["gap"].values)
            raw = load_data(ds, det, samples=1, model=m, shift="")
            if raw.empty:  # incomplete collection (see utils.load_data)
                continue
            raw = raw[raw["feature_name"] == FEATURE_COLUMN_ALIAS.get(det, det)]
            hi, thr = dr_calibration(raw, 0.95)
            raw = raw.assign(v=((raw["feature"] > thr) if hi else (raw["feature"] < thr)).astype(float))
            ind_acc = raw[raw["fold"] == "ind_val"]["correct_prediction"].mean()
            organic = set(cands[det].loc[cands[det]["category"] == "Organic", "fold"]) - set(EXCLUDED_NATURAL_FOLDS)
            folds = [f for f in raw["fold"].unique() if f not in ("train", "ind_val", "ind_test")
                     and f in organic and f.split("_")[0] not in fams]
            for f in folds:
                g = raw[raw["fold"] == f]
                v, c = g["v"].to_numpy(), g["correct_prediction"].to_numpy(float)
                for n in lengths:
                    idx = rng.integers(0, len(v), size=(n_seq, n))
                    pred = np.clip(ind_acc - reg.predict(v[idx].mean(1).reshape(-1, 1)), 0.0, 1.0)
                    err = np.abs(pred - c[idx].mean(1))
                    out.append({"Dataset": ds, "Model": m, "fold": f, "n": n, "category": "Organic",
                                "MAE": err.mean(), "MAE_sd": err.std()})
    s = pd.DataFrame(out)
    s.to_csv(f"{FIG}/seq_length_rows.csv", index=False)
    return s


def fig_seq_length(s):
    _style()
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for k, (cat, lab) in enumerate([("Organic", "natural shifts")]):
        g = s[s["category"] == cat].groupby("n")
        mu, sd = g["MAE"].mean(), g["MAE_sd"].mean()
        ax.errorbar(mu.index, mu.values, yerr=sd.values, color=SERIES[k], marker=MARKERS[k], ms=4,
                    lw=1.4, capsize=2, label=lab, ls=LINESTYLES[k])
    allm = s.groupby("n")["MAE"].mean()
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Sequence length n")
    ax.set_ylabel("MAE")
    _grid(ax)
    ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    _save(fig, "seq_length")
    return allm


def fig_cd_methods():
    scores = pd.read_csv(f"{FIG}/ranking_methods_organic_block_scores.csv", index_col=[0, 1])
    pw = pd.read_csv(f"{FIG}/ranking_methods_organic_wilcoxon_holm.csv")
    om = pd.read_csv(f"{FIG}/ranking_methods_omnibus.csv").set_index("scope")
    ren = {k: METHOD_PLAIN.get(k, k) for k in scores.columns}
    scores = scores.rename(columns=ren)
    pw = pw.assign(method_1=pw["method_1"].map(lambda x: ren.get(x, x)),
                   method_2=pw["method_2"].map(lambda x: ren.get(x, x)))
    from experiments.ranking_analysis import nemenyi_cd
    ranks = rank_matrix(scores).mean().sort_values()
    os.makedirs(f"{PAPER}/figures", exist_ok=True)
    cd_diagram(ranks, nemenyi_cd(scores.shape[1], scores.shape[0]), pw,
               f"Natural shifts, {scores.shape[0]} dataset–architecture blocks; "
               f"Friedman p = {om.loc['Organic', 'friedman_p']:.1g}, "
               f"Kendall's W = {om.loc['Organic', 'kendalls_W']:.2f}", f"{PAPER}/figures/cd_methods.pdf")
    print("wrote", f"{PAPER}/figures/cd_methods.pdf")


def fig_calibration(rows):
    _style()
    methods = ["Ours-dr95 (nested sel.)", "NuclearNorm", "LabelShiftL1", "Reg-ATC", "ATC-MC", "MDE"]
    rows = with_accuracy(rows[rows["Dataset"].isin(CLASSIFICATION)])
    fig, axes, first_col = _facets(len(methods), panel_w=2.1, panel_h=2.1, sharex=True, sharey=True)
    lim = (0.0, 1.02)
    for ax, m in zip(axes, methods):
        g = rows[rows["Method"] == m]
        ax.scatter(g["observed_acc"], g["predicted_acc"], s=16, marker="D", color="#2a78d6",
                   edgecolor="white", lw=0.5, label="natural shifts", zorder=3)
        ax.plot(lim, lim, color=TEXT, lw=0.8, ls="--")
        met = _calib_metrics(g)
        ax.set_title(f"{METHOD_PLAIN[m]}\nslope {met['slope']:.2f}, bias {met['bias']:+.3f}", fontsize=7.5)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("Observed accuracy")
        _grid(ax)
    for ax, fc in zip(axes, first_col):
        if fc:
            ax.set_ylabel("Predicted accuracy")
    axes[0].legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.tight_layout()
    _save(fig, "calibration")


def run():
    t = tables()
    rows = method_rows(t)
    rows.to_csv(f"{FIG}/paper_method_rows.csv", index=False)
    # per-dataset MAE tables of the paper are written by experiments/detector_vs_uae.per_benchmark_tables()
    table_pairwise()
    fig_dr_vs_acc(t)
    r = fig_signed_rho(t)
    print("signed rho: median per dataset", r.groupby("Dataset")["rho"].median().round(2).to_dict(),
          "share wrong-sign (positive)", round((r["rho"] > 0).mean(), 3), "n", len(r))
    print("wrong-sign by detector:", r[r["rho"] > 0]["det"].value_counts().to_dict())
    fig_error_per_acc(rows)
    fig_cd_methods()
    fig_calibration(rows)
    s = seq_length(t)
    allm = fig_seq_length(s)
    print("seq length MAE:", allm.round(3).to_dict())
    if INCLUDE_POLYP:
        pol = rows[rows["Dataset"] == "Polyp"]
        print("Polyp MAE by method/category:\n", pol.groupby(["Method", "category"])["MAE"].mean().round(3))
        print("Polyp calib (ours):", _calib_metrics(pol[pol["Method"] == "Ours-dr95 (nested sel.)"]).round(3).to_dict())


if __name__ == "__main__":
    matplotlib.use("Agg")
    run()
