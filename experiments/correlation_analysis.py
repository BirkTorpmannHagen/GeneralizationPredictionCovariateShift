"""Correlation scores (as reported in the UAE literature) and the easy/hard class contrast of the label-shift test.

    python -m experiments.correlation_analysis

Inputs: figures/ranking_method_rows.csv (main protocol, written by ranking_analysis) and
figures/label_shift_rows.csv (label-shift stress test, written by label_shift).

Synthetic shifts are calibration data only; every quantity below is evaluated on natural (organic) shift folds.

1. Fold-level correlation. Per method: Spearman rho and R^2 (squared Pearson r, i.e. the R^2 of a linear fit) between
   predicted and observed accuracy, pooled over the natural-shift folds of all (Dataset, Model) blocks (a block has
   only 2-5 natural folds, too few for a per-block correlation). Accuracy, not gap, is correlated, so that the
   different InD accuracies of the blocks are part of what has to be predicted.
2. Batch-level tracking. Within a natural-shift fold, the Pearson correlation between predicted and true accuracy across the
   class-biased batches of that fold (label_shift's track_r), averaged per method.
3. Easy/hard contrast. The "easy" and "hard" schemes draw batches only from the 25% easiest / hardest classes (ranked
   by in-distribution accuracy). For each method, the share of the true easy-to-hard accuracy difference it predicts:
       tracking ratio = (predicted gap_hard - predicted gap_easy) / (true gap_hard - true gap_easy)
   1 = the method follows class-driven accuracy changes; 0 = label-blind. predicted gap = true gap - bias.

Writes figures/correlation_*.csv, OODDetectorsAreUAE/tables/tab_correlation.tex, tab_easy_hard.tex and
OODDetectorsAreUAE/figures/easy_hard.pdf.
"""
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

FIG = "figures"
OUT_TAB = "OODDetectorsAreUAE/tables"
OUT_FIG = "OODDetectorsAreUAE/figures"
MAIN = ["Ours-dr95 (nested sel.)", "Ours-mean (nested sel.)", "ATC-MC", "Reg-ATC", "DoC", "AC", "MDE", "NuclearNorm",
        "COT", "MaNo", "MaNo (Taylor)", "Dispersion"]
LS = ["Ours (DR)", "Ours (mean)", "ATC-MC", "ATC (regressed)", "DoC", "AC", "MDE", "NuclearNorm", "COT", "MaNo",
      "MaNo (Taylor)", "Dispersion"]
TEX = {"Ours-dr95 (nested sel.)": "Ours (DR)", "Ours-dr95 (uncalibrated)": "Ours (flag rate, uncalibrated)", "Ours-mean (nested sel.)": "Ours (mean score)", "Ours (DR)": "Ours (DR)",
       "Ours (mean)": "Ours (mean score)", "Reg-ATC": "ATC (regressed)", "ATC (regressed)": "ATC (regressed)",
       "NuclearNorm": "Nuclear Norm", "MaNo (Taylor)": "MaNo (Taylor)$^\\ddagger$"}
BIASED = ["dir1", "dir01", "k5", "k2", "k1", "hard", "easy"]


def _write(path, body):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(body)


def pooled_correlation(rows):
    """Per method: Spearman rho and R^2 between predicted and observed accuracy over the natural-shift folds of all
    blocks."""
    from experiments.calibration_analysis import with_accuracy
    from experiments.ranking_analysis import natural_eval_rows
    rows = with_accuracy(natural_eval_rows(rows).dropna(subset=["predicted_gap", "observed_gap"]))
    recs = []
    for meth, g in rows.groupby("Method"):
        if len(g) < 4 or g["predicted_acc"].std() < 1e-12:
            continue
        r = np.corrcoef(g["predicted_acc"], g["observed_acc"])[0, 1]
        recs.append({"Method": meth, "n_folds": len(g),
                     "spearman": float(spearmanr(g["predicted_acc"], g["observed_acc"])[0]), "R2": float(r * r),
                     "MAE": float(g["MAE"].mean())})
    return pd.DataFrame(recs)


def fold_level_correlation(rows=None):
    rows = pd.read_csv(f"{FIG}/ranking_method_rows.csv") if rows is None else rows
    return pooled_correlation(rows[rows["Method"].isin(MAIN)])


def natural_label_shift_rows(ls=None):
    """label_shift rows restricted to natural-shift folds (synthetic folds and ind_test are not evaluated)."""
    ls = pd.read_csv(f"{FIG}/label_shift_rows.csv") if ls is None else ls
    from experiments.ranking_analysis import EXCLUDED_NATURAL_FOLDS
    return ls[(ls["category"] == "Organic") & ~ls["fold"].isin(EXCLUDED_NATURAL_FOLDS)]


def batch_level_tracking(ls=None):
    ls = natural_label_shift_rows(ls)
    x = ls[ls["scheme"].isin(BIASED) & ls["Method"].isin(LS)]
    return x.groupby(["Dataset", "Model", "Method"])["track_r"].mean().rename("track_r").reset_index()


def easy_hard(ls=None):
    ls = natural_label_shift_rows(ls)
    x = ls[ls["scheme"].isin(["easy", "hard"]) & ls["Method"].isin(LS)].copy()
    x["pred_gap"] = x["true_gap"] - x["bias"]
    g = x.groupby(["Dataset", "Model", "Method", "scheme"])[["true_gap", "pred_gap", "MAE"]].mean().unstack("scheme")
    out = pd.DataFrame({
        "true_easy": g[("true_gap", "easy")], "true_hard": g[("true_gap", "hard")],
        "pred_easy": g[("pred_gap", "easy")], "pred_hard": g[("pred_gap", "hard")],
        "MAE_easy": g[("MAE", "easy")], "MAE_hard": g[("MAE", "hard")]}).reset_index()
    out["true_diff"] = out["true_hard"] - out["true_easy"]
    out["pred_diff"] = out["pred_hard"] - out["pred_easy"]
    out["tracking_ratio"] = out["pred_diff"] / out["true_diff"]
    return out


def table_correlation(fc, bt):
    agg = fc.set_index("Method")[["spearman", "R2"]].copy()
    tr = bt.groupby("Method")["track_r"].mean().rename({"Ours (DR)": "Ours-dr95 (nested sel.)",
                                                         "Ours (mean)": "Ours-mean (nested sel.)",
                                                         "ATC (regressed)": "Reg-ATC"})
    agg["track_r"] = tr
    agg = agg.reindex([m for m in MAIN if m in agg.index])
    best = {c: agg[c].max() for c in agg.columns}
    lines = []
    for m, r in agg.iterrows():
        cells = [rf"\textbf{{{v:.2f}}}" if np.isclose(v, best[c]) else f"{v:.2f}" for c, v in r.items()]
        lines.append(f"{TEX.get(m, m)} & " + " & ".join(cells) + r" \\")
    _write(f"{OUT_TAB}/tab_correlation.tex",
           "\\begin{tabular}{lccc}\n\\toprule\n"
           "Method & Spearman $\\rho$ & $R^2$ & Batch $r$ (class-biased) \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    return agg


def table_easy_hard(eh):
    t = eh.groupby(["Dataset", "Method"])["tracking_ratio"].mean().unstack()
    cols = [m for m in ["Ours (DR)", "Ours (mean)", "ATC-MC", "NuclearNorm", "COT", "MaNo (Taylor)"] if m in t.columns]
    t = t[cols]
    true = eh.groupby("Dataset")["true_diff"].mean()
    lines = [f"{ds} & {true[ds]:.2f} & " + " & ".join(f"{v:.2f}" for v in r.values) + r" \\" for ds, r in t.iterrows()]
    _write(f"{OUT_TAB}/tab_easy_hard.tex",
           "\\begin{tabular}{lc" + "c" * len(cols) + "}\n\\toprule\n"
           "Dataset & True gap diff. & " + " & ".join(TEX.get(c, c) for c in cols) + " \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    return t


def figure_easy_hard(eh):
    show = ["Ours (DR)", "Ours (mean)", "ATC-MC", "NuclearNorm", "COT", "MaNo (Taylor)"]
    dsets = sorted(eh["Dataset"].unique())
    g = eh.groupby(["Dataset", "Method"])[["true_easy", "true_hard", "pred_easy", "pred_hard"]].mean()
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, len(dsets), figsize=(2.2 * len(dsets), 2.9), sharey=True)
    for ax, ds in zip(np.atleast_1d(axes), dsets):
        y = np.arange(len(show) + 1)
        tr = g.loc[(ds, "Ours (DR)")]
        ax.plot([tr["true_easy"], tr["true_hard"]], [y[-1]] * 2, color="#0b0b0b", lw=2)
        ax.scatter([tr["true_easy"]], [y[-1]], c="#1baf7a", s=22, zorder=3)
        ax.scatter([tr["true_hard"]], [y[-1]], c="#eb6834", s=22, zorder=3)
        for k, m in enumerate(show):
            if (ds, m) not in g.index:
                continue
            r = g.loc[(ds, m)]
            ax.plot([r["pred_easy"], r["pred_hard"]], [y[k]] * 2, color="#9a9994", lw=1.4)
            ax.scatter([r["pred_easy"]], [y[k]], c="#1baf7a", s=16, zorder=3)
            ax.scatter([r["pred_hard"]], [y[k]], c="#eb6834", s=16, zorder=3)
        ax.set_title(ds, fontsize=8)
        ax.set_yticks(y)
        ax.set_yticklabels([TEX.get(m, m).replace("$^\\ddagger$", "") for m in show] + ["True"])
        ax.set_xlabel("accuracy gap")
        ax.grid(axis="x", color="#e4e3df", lw=0.6)
    fig.suptitle("Easy (green) vs hard (orange) class batches: predicted vs true accuracy gap", fontsize=8)
    fig.tight_layout()
    os.makedirs(OUT_FIG, exist_ok=True)
    fig.savefig(f"{OUT_FIG}/easy_hard.pdf", bbox_inches="tight")
    fig.savefig(f"{FIG}/easy_hard.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def run():
    fc = fold_level_correlation()
    bt = batch_level_tracking()
    eh = easy_hard()
    fc.to_csv(f"{FIG}/correlation_fold_level.csv", index=False)
    bt.to_csv(f"{FIG}/correlation_batch_level.csv", index=False)
    eh.to_csv(f"{FIG}/correlation_easy_hard.csv", index=False)
    agg = table_correlation(fc, bt)
    print(agg.round(3).to_string())
    print(table_easy_hard(eh).round(2).to_string())
    figure_easy_hard(eh)
    print(f"wrote {OUT_TAB}/tab_correlation.tex, {OUT_TAB}/tab_easy_hard.tex, {OUT_FIG}/easy_hard.pdf")


if __name__ == "__main__":
    matplotlib.use("Agg")
    run()
