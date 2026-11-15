"""Headline tables and the oracle-alignment figure.

    python -m experiments.headline_tables

Inputs: figures/ranking_method_rows.csv (main protocol) and figures/label_shift_rows.csv (label-bias stress test).

Table 1 (main protocol), per method, over the 14 (Dataset, Model) blocks:
    MAE over all held-out folds and over the organic folds (ind_test excluded); bias = mean(predicted - true accuracy);
    Spearman rho and R^2 between predicted and true accuracy over each block's folds; average rank of the block MAE.
    Each MAE cell is marked against Ours (DR) by a two-sided Wilcoxon signed-rank test over blocks, Holm-corrected over
    the comparisons with Ours (Demsar 2006): (+) significantly worse than Ours, (-) significantly better.
Table 2 (label bias), over the class-biased schemes (Dirichlet, k-class, hard/easy classes):
    MAE; bias; excess bias = bias - bias of the label-blind oracle (the oracle predicts each fold's true accuracy, so its
    bias is the part of the error caused by the class mix alone; a method aligned with the oracle has excess bias 0);
    batch-level r (tracking across batches within a fold); average rank; Wilcoxon vs Ours (DR) as above.
Figure (oracle alignment): per (block, scheme), method bias against oracle bias. A label-blind, unbiased estimator lies
    on y = x. A method with a constant offset lies on a parallel line; where the class-mix effect is large (iWildCam),
    an offset of the opposite sign cancels it and the error looks small for the wrong reason.

Writes OODDetectorsAreUAE/tables/tab_headline.tex, tab_headline_labelbias.tex, figures/headline_*.csv and
OODDetectorsAreUAE/figures/oracle_alignment.pdf.
"""
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments.ranking_analysis import wilcoxon_holm

FIG = "figures"
OUT_TAB = "OODDetectorsAreUAE/tables"
OUT_FIG = "OODDetectorsAreUAE/figures"
OURS_MAIN, OURS_LS = "Ours-dr95 (nested sel.)", "Ours (DR)"
MAIN = ["Ours-dr95 (nested sel.)", "Ours-mean (nested sel.)", "ATC-MC", "Reg-ATC", "AC", "DoC", "MDE", "NuclearNorm",
        "COT", "MaNo", "MaNo (Taylor)", "Dispersion"]
LS = ["Ours (DR)", "Ours (mean)", "ATC-MC", "ATC (regressed)", "AC", "DoC", "MDE", "NuclearNorm", "COT", "MaNo",
      "MaNo (Taylor)", "Dispersion"]
TEX = {"Ours-dr95 (nested sel.)": "Ours (DR)", "Ours-mean (nested sel.)": "Ours (mean score)", "Ours (DR)": "Ours (DR)",
       "Ours (mean)": "Ours (mean score)", "Reg-ATC": "ATC (regressed)", "ATC (regressed)": "ATC (regressed)",
       "NuclearNorm": "Nuclear Norm", "MaNo (Taylor)": "MaNo (Taylor)$^\\ddagger$"}
BIASED = ["dir1", "dir01", "k5", "k2", "k1", "hard", "easy"]
ALPHA = 0.05


def _write(path, body):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(body)


def _tests(block_scores, control):
    """{method: '+' / '-' / ''}: significantly worse / better than the control (Holm over comparisons with it)."""
    pw = wilcoxon_holm(block_scores.dropna(axis=1), ALPHA, control=control)
    pw = pw[pw["p_holm_control"].notna()]
    mark = {}
    for _, r in pw.iterrows():
        other = r["method_2"] if r["method_1"] == control else r["method_1"]
        mean_other = r["mean_mae_2"] if r["method_1"] == control else r["mean_mae_1"]
        mean_ctrl = r["mean_mae_1"] if r["method_1"] == control else r["mean_mae_2"]
        mark[other] = ("" if r["p_holm_control"] >= ALPHA else ("+" if mean_other > mean_ctrl else "-"))
    return mark


def _cell(v, mark, best):
    s = f"{v:.3f}"
    if np.isclose(v, best):
        s = rf"\textbf{{{s}}}"
    return s + {"+": r"$^{+}$", "-": r"$^{-}$"}.get(mark, "")


def main_table(rows=None):
    rows = pd.read_csv(f"{FIG}/ranking_method_rows.csv") if rows is None else rows
    rows = rows[rows["Method"].isin(MAIN) & ~rows["fold"].isin(["train", "ind_val"])].copy()
    rows["bias"] = rows["observed_gap"] - rows["predicted_gap"]          # predicted - true accuracy
    org = rows[(rows["category"] == "Organic") & (rows["fold"] != "ind_test")]
    blk_all = rows.groupby(["Dataset", "Model", "Method"])["MAE"].mean().unstack()[MAIN]
    blk_org = org.groupby(["Dataset", "Model", "Method"])["MAE"].mean().unstack()[MAIN]
    corr = []
    for (ds, m, meth), g in rows.groupby(["Dataset", "Model", "Method"]):
        if len(g) >= 4 and g["predicted_gap"].std() > 1e-12:
            r = np.corrcoef(g["predicted_gap"], g["observed_gap"])[0, 1]
            corr.append({"Method": meth, "spearman": spearmanr(g["predicted_gap"], g["observed_gap"])[0], "R2": r * r})
    corr = pd.DataFrame(corr).groupby("Method")[["spearman", "R2"]].mean()
    t = pd.DataFrame({
        "MAE_all": blk_all.mean(), "MAE_organic": blk_org.mean(),
        "bias": rows.groupby("Method")["bias"].mean(), "abs_bias": rows.groupby(["Dataset", "Model", "Method"])["bias"].mean().abs().groupby("Method").mean(),
        "spearman": corr["spearman"], "R2": corr["R2"],
        "rank_all": blk_all.rank(axis=1).mean(), "rank_organic": blk_org.rank(axis=1).mean()}).reindex(MAIN)
    mk_all, mk_org = _tests(blk_all, OURS_MAIN), _tests(blk_org, OURS_MAIN)
    t["test_all"] = [mk_all.get(m, "") for m in t.index]
    t["test_organic"] = [mk_org.get(m, "") for m in t.index]
    lines = []
    for m, r in t.iterrows():
        cells = [_cell(r["MAE_all"], r["test_all"], t["MAE_all"].min()),
                 _cell(r["MAE_organic"], r["test_organic"], t["MAE_organic"].min()),
                 (rf"\textbf{{{r['bias']:+.3f}}}" if np.isclose(abs(r["bias"]), t["bias"].abs().min()) else f"{r['bias']:+.3f}"),
                 (rf"\textbf{{{r['spearman']:.2f}}}" if np.isclose(r["spearman"], t["spearman"].max()) else f"{r['spearman']:.2f}"),
                 (rf"\textbf{{{r['R2']:.2f}}}" if np.isclose(r["R2"], t["R2"].max()) else f"{r['R2']:.2f}"),
                 (rf"\textbf{{{r['rank_all']:.1f}}}" if np.isclose(r["rank_all"], t["rank_all"].min()) else f"{r['rank_all']:.1f}"),
                 (rf"\textbf{{{r['rank_organic']:.1f}}}" if np.isclose(r["rank_organic"], t["rank_organic"].min()) else f"{r['rank_organic']:.1f}")]
        sep = "\\midrule\n" if m == "ATC-MC" else ""
        lines.append(f"{sep}{TEX.get(m, m)} & " + " & ".join(cells) + r" \\")
    _write(f"{OUT_TAB}/tab_headline.tex",
           "\\begin{tabular}{lccccccc}\n\\toprule\n"
           " & \\multicolumn{2}{c}{MAE $\\downarrow$} & Bias & Spearman & & \\multicolumn{2}{c}{Avg. rank $\\downarrow$} \\\\\n"
           "\\cmidrule(lr){2-3}\\cmidrule(lr){7-8}\n"
           "Method & All folds & Organic & (pred.$-$true) & $\\rho\\uparrow$ & $R^2\\uparrow$ & All & Organic \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    return t


ORACLE = "Oracle (fold accuracy)"


def label_bias_table(ls=None):
    """Methods are ranked and tested against Ours (DR). The label-blind oracle is a reference row with its MAE only
    (not ranked, not tested)."""
    ls = pd.read_csv(f"{FIG}/label_shift_rows.csv") if ls is None else ls
    x = ls[ls["scheme"].isin(BIASED)]
    orc = x[x["Method"] == ORACLE].groupby(["Dataset", "Model", "fold", "scheme"])["bias"].mean().rename("oracle_bias")
    oracle_mae = x[x["Method"] == ORACLE].groupby(["Dataset", "Model"])["MAE"].mean().mean()
    x = x[x["Method"].isin(LS)].join(orc, on=["Dataset", "Model", "fold", "scheme"])
    x["excess_bias"] = x["bias"] - x["oracle_bias"]
    blk = x.groupby(["Dataset", "Model", "Method"])["MAE"].mean().unstack()[LS]
    t = pd.DataFrame({
        "MAE": blk.mean(), "bias": x.groupby("Method")["bias"].mean(),
        "excess_bias": x.groupby("Method")["excess_bias"].mean(),
        "abs_excess_bias": x.groupby(["Dataset", "Model", "Method"])["excess_bias"].mean().abs().groupby("Method").mean(),
        "track_r": x.groupby("Method")["track_r"].mean(), "rank": blk.rank(axis=1).mean()}).reindex(LS)
    mk = _tests(blk, OURS_LS)
    t["test"] = [mk.get(m, "") for m in t.index]
    lines = []
    for m, r in t.iterrows():
        cells = [_cell(r["MAE"], r["test"], t["MAE"].min()), f"{r['bias']:+.3f}",
                 (rf"\textbf{{{r['abs_excess_bias']:.3f}}}" if np.isclose(r["abs_excess_bias"], t["abs_excess_bias"].min()) else f"{r['abs_excess_bias']:.3f}"),
                 (rf"\textbf{{{r['track_r']:.2f}}}" if np.isclose(r["track_r"], t["track_r"].max()) else f"{r['track_r']:.2f}"),
                 (rf"\textbf{{{r['rank']:.1f}}}" if np.isclose(r["rank"], t["rank"].min()) else f"{r['rank']:.1f}")]
        sep = "\\midrule\n" if m == "ATC-MC" else ""
        lines.append(f"{sep}{TEX.get(m, m)} & " + " & ".join(cells) + r" \\")
    lines.append(f"\\midrule\nLabel-blind oracle & {oracle_mae:.3f} & & & & \\\\")
    _write(f"{OUT_TAB}/tab_headline_labelbias.tex",
           "\\begin{tabular}{lccccc}\n\\toprule\n"
           "Method & MAE $\\downarrow$ & Bias & $|$Bias $-$ oracle bias$|$ $\\downarrow$ & Batch $r\\uparrow$ & Avg. rank $\\downarrow$ \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    t.loc["Label-blind oracle (reference)", "MAE"] = oracle_mae
    return t, x


def oracle_alignment_figure(x):
    show = ["Ours (DR)", "ATC-MC", "NuclearNorm", "COT", "MaNo (Taylor)", "Dispersion"]
    b = x.groupby(["Dataset", "Model", "scheme", "Method"])[["bias", "oracle_bias", "MAE"]].mean().reset_index()
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, len(show), figsize=(2.3 * len(show), 2.5), sharex=True, sharey=True)
    lim = (-0.6, 0.55)
    for ax, m in zip(axes, show):
        g = b[b["Method"] == m]
        iw = g["Dataset"] == "IWildCam"
        ax.axhline(0, color="#e4e3df", lw=0.8)
        ax.plot(lim, lim, color="#0b0b0b", lw=0.8, ls="--")
        ax.scatter(g.loc[~iw, "oracle_bias"], g.loc[~iw, "bias"], s=9, c="#2a78d6", alpha=0.55, label="other datasets")
        ax.scatter(g.loc[iw, "oracle_bias"], g.loc[iw, "bias"], s=16, c="#eb6834", alpha=0.85, label="iWildCam")
        off = (g["bias"] - g["oracle_bias"]).mean()
        name = TEX.get(m, m).replace("$^\\ddagger$", "")
        ax.set_title(f"{name}\nmean offset from oracle {off:+.2f}", fontsize=8)
        ax.set_xlim(*lim); ax.set_ylim(*lim)
        ax.set_xlabel("oracle bias (class-mix effect)")
    axes[0].set_ylabel("method bias (pred. $-$ true)")
    axes[0].legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.tight_layout()
    os.makedirs(OUT_FIG, exist_ok=True)
    fig.savefig(f"{OUT_FIG}/oracle_alignment.pdf", bbox_inches="tight")
    fig.savefig(f"{FIG}/oracle_alignment.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def run():
    t1 = main_table()
    t1.to_csv(f"{FIG}/headline_main.csv")
    t2, x = label_bias_table()
    t2.to_csv(f"{FIG}/headline_labelbias.csv")
    oracle_alignment_figure(x)
    pd.set_option("display.width", 220)
    print(t1.round(3).to_string()); print(t2.round(3).to_string())
    print(f"wrote {OUT_TAB}/tab_headline.tex, {OUT_TAB}/tab_headline_labelbias.tex, {OUT_FIG}/oracle_alignment.pdf")


if __name__ == "__main__":
    matplotlib.use("Agg")
    run()
