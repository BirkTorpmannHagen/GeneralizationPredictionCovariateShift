"""
Main accuracy-estimation table of the paper (tab:uae_ranking): every OOD detector and UAE method on batches of natural
shifts, under three class mixes and three batch sizes, and its counterpart on clean data (tab:clean_ranking), the same
batches drawn from the in-distribution test fold.

Columns
    Original class mix   batches of 100, 25, 10 inputs with the class mix of the fold
    Dirichlet alpha=1    batches of 100, 25, 10 inputs with class weights drawn from Dirichlet(1)
    Single class         batches of 100, 25, 10 inputs of one class
    Delta                label-shift sensitivity on single-class batches, with markers from detector_vs_uae

Small-batch rows come from scripts/run_batch_size_v2.py (the label-shift pipeline with the batch size swept over
10, 25, 50, 100 and the class mixes iid, dir1, k1) -> figures/batch_size_v2_rows.csv. Natural shifts only. The MAE of
a method is the mean over its batches per fold, averaged over the folds of a block and then over the 14 blocks;
posteriors are the Bayesian bootstrap over blocks. In every column the best detector and the best UAE method are
underlined.

    PYTHONPATH=. python -m experiments.small_batches          # tab_uae_ranking
    PYTHONPATH=. python -m experiments.small_batches clean    # tab_clean_ranking
"""
import numpy as np
import pandas as pd

from experiments.ranking_analysis import EXCLUDED_NATURAL_FOLDS   # ImageNet-A, as everywhere else in the paper

from experiments import detector_vs_uae as dv

ROWS = "figures/batch_size_v2_rows.csv"
ORACLE = "Oracle (fold accuracy)"
B = dv.B
SIZES = [100, 25, 10]
SCHEMES = [("iid", "Original class mix"), ("dir1", r"Dirichlet $\alpha{=}1$"), ("k1", "Single class")]
# Bottom rows: kNN against these. Fixed before the results were seen, one per kind of UAE method: transport (COTT, COT),
# per-sample confidence (ATC-NE), confidence with a distance check (ATC-Dist, which reads the same kNN distance as the
# kNN estimator), transport with label-shift correction (COTT-MLLS), and a batch-level statistic (Nuclear Norm).
FIXED = ["COTT", "COT (native)", "ATC-NE", "ATC-Dist", "COTT-MLLS", "NuclearNorm"]
# raw names of the label-shift pipeline -> names of the ranking table ("COT" is the equal-resource variant, COT-ER)
RAW = {"ATC (regressed)": "Reg-ATC"}


def _name(m):
    return m[3:] if m.startswith("DR:") else RAW.get(m, m)


def small_batch_blocks(target="MAE", category="Organic"):
    """{(scheme, batch size): blocks x methods} of block-mean MAE on natural shifts (category "Organic") or on the
    in-distribution test fold (category "InD")."""
    r = pd.read_csv(ROWS)
    r = r[(r["category"] == category) & ~r["fold"].isin(EXCLUDED_NATURAL_FOLDS)]
    r = r.assign(Method=r["Method"].map(_name))
    blk = r.groupby(["scheme", "batch_size"] + B + ["fold", "Method"])[target].mean() \
        .groupby(["scheme", "batch_size"] + B + ["Method"]).mean().unstack("Method")
    return {k: g.droplevel([0, 1]) for k, g in blk.groupby(level=[0, 1])}


def p_lower(blk, m, ref, seed=0):
    d = (blk[m] - blk[ref]).dropna().to_numpy()
    w = np.random.default_rng(seed).dirichlet(np.ones(len(d)), dv.N_DRAWS)
    return float((w @ d < 0).mean())


def results_table(clean=False):
    """clean=False: tab_uae_ranking (natural shifts). clean=True: tab_clean_ranking, the same table for batches drawn
    from the in-distribution test fold, with the rows in the order of the natural-shift table."""
    fam = dv.combined_rows().groupby("Method")["family"].first()
    plain = dv.unbiased_units().groupby(level=B).mean()
    natural = small_batch_blocks()
    sb = small_batch_blocks(category="InD") if clean else natural
    cols = [((s, n), sb[(s, n)]) for s, _ in SCHEMES for n in SIZES]
    methods = [m for m in plain.columns
               if m not in (dv.SELECTED, dv.SELECTED_UAE) and all(m in b.columns and b[m].notna().all() for _, b in cols)]
    first = natural[cols[0][0]]   # rows ordered by MAE on natural shifts, original class mix, largest batch size
    det = sorted([m for m in methods if fam.get(m) == "OOD"], key=lambda m: first[m].mean())
    uae = sorted([m for m in methods if fam.get(m) == "UAE"], key=lambda m: first[m].mean())
    # last column: per-block error averaged over the nine configurations (same blocks in every column)
    keep = det + uae + [ORACLE]
    cols.append((("mean", None), sum(b[keep] for _, b in cols) / len(cols)))

    # in every column, the best detector and the best UAE method (underlined)
    refs, bdet, mae, best = [], [], [], []
    for _, b in cols:
        b = b[det + uae]
        ref, bd = b[uae].mean().idxmin(), b[det].mean().idxmin()
        refs.append(ref)
        bdet.append(bd)
        mae.append(b.mean())
        best.append(b.mean().min())


    def cell(i, m):
        v = mae[i][m]
        s = f"{v:.3f}"
        if m in (refs[i], bdet[i]):
            s = rf"\underline{{{s}}}"
        if np.isclose(v, best[i]):
            s = rf"\textbf{{{s}}}"
        return s

    T = lambda m: dv.TEX.get(m, m)
    row = lambda m: f"{T(m)} & " + " & ".join(cell(i, m) for i in range(len(cols))) + r" \\"
    oracle = [f"{b[ORACLE].mean():.3f}" for _, b in cols]
    lines = [r"Label-blind oracle & " + " & ".join(oracle) + r" \\", r"\midrule"]
    lines += [row(m) for m in det] + [r"\midrule"] + [row(m) for m in uae] + [r"\midrule"]
    # kNN against fixed UAE methods (not selected per column)
    for ref in [r for r in FIXED if r in uae]:
        pf = [p_lower(b[det + uae], "kNN", ref) for _, b in cols]
        lines.append(rf"$P_{{\text{{kNN}}<\text{{{T(ref)}}}}}$ & " +
                     " & ".join(f"{p:.2f}" for p in pf) + r" \\")
    # kNN against the UAE method with the lowest MAE of the column. That method is picked among all UAE methods on the
    # evaluation data itself, so this probability is biased against kNN; it is the conservative reading of the column.
    pb = [p_lower(b[det + uae], "kNN", refs[i]) for i, (_, b) in enumerate(cols)]
    lines.append(r"$P_{\text{kNN}<\text{best UAE}}$ & " + " & ".join(f"{p:.2f}" for p in pb) + r" \\")

    n_blocks, n_folds = len(plain), len(dv.unbiased_units())
    caption = rf"""\caption{{Accuracy estimation on natural shifts: \gls{{ood}} detectors used as estimators with the detector held fixed
(top) and \gls{{uae}} methods (bottom). \gls{{mae}} against the accuracy of the evaluated inputs, averaged over the
{n_folds} natural-shift folds within each of the {n_blocks} dataset--architecture blocks and then over the blocks.
Batches of 100, 25, and 10 inputs drawn from each fold with its original class mix,
with class weights drawn from a Dirichlet distribution with $\alpha=1$, and from a single class
(\Cref{{app:small_batches}}). The label-blind oracle predicts the accuracy of the whole fold and shows the error that the
variation of accuracy between batches alone causes. Mean: average over the nine configurations. Lowest \gls{{mae}}
in bold; lowest \gls{{mae}} among the detectors and among the \gls{{uae}} methods underlined. Bottom rows: posterior
probability that kNN has a lower \gls{{mae}} than the method named (Bayesian bootstrap over blocks); best \gls{{uae}}:
the \gls{{uae}} method with the lowest \gls{{mae}} of the column, which is selected on the evaluation data and thus
favoured by the comparison. -ER: equal-resource variant; -MLLS, -BBSE: transport to the class mix estimated by the
label-shift estimator named (\Cref{{app:baselines}}).}}
\label{{tab:uae_ranking}}"""
    if clean:
        caption = rf"""\caption{{Accuracy estimation on clean data: the estimators of \Cref{{tab:uae_ranking}}, with unchanged
calibration, on batches drawn in the same way from the in-distribution test fold, on which no covariate shift has occurred.
\gls{{mae}} against the accuracy of the evaluated inputs, averaged over the batches of a block and then over the {n_blocks}
dataset--architecture blocks. Columns, label-blind
oracle, markings, and bottom rows as in \Cref{{tab:uae_ranking}}, with the rows in the same order.}}
\label{{tab:clean_ranking}}"""
    body = rf"""\begin{{table*}}[t]
\centering
{caption}
\vspace{{3pt}}\footnotesize\setlength{{\tabcolsep}}{{4pt}}\renewcommand{{\arraystretch}}{{0.9}}
\begin{{tabular}}{{l{'c' * (len(cols) - 1)}|c}}
\toprule
 & {" & ".join(rf"\multicolumn{{3}}{{c}}{{{t}}}" for _, t in SCHEMES)} & \\
{"".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(SCHEMES)))}
Inputs & {" & ".join(str(n) for _ in SCHEMES for n in SIZES)} & Mean \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    with open(f"{dv.PAPER}/tables/{'tab_clean_ranking' if clean else 'tab_uae_ranking'}.tex", "w") as fh:
        fh.write(body)
    return pd.DataFrame(mae, index=[str(c) for c, _ in cols]).T, list(zip(bdet, refs))


def fold_level():
    """Error against the accuracy of the fold a batch is drawn from (removes the variation between batches)."""
    sb = small_batch_blocks("MAE_fold")
    return pd.DataFrame({n: sb[("iid", n)].mean() for n in SIZES})


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["clean"]:   # counterpart of the main table on the in-distribution test fold
        mae, pairs = results_table(clean=True)
        print(mae.round(3).to_string())
        print("best detector, best UAE:", pairs)
        sys.exit()
    mae, pairs = results_table()
    print(mae.round(3).to_string())
    print("best detector, best UAE:", pairs)
    print(fold_level().round(3).loc[["kNN", "COTT", "COT (native)", "COT", "ATC-NE", "NuclearNorm"]].to_string())


# ----------------------------------------------------------------------------
# Sensitivity to the class mix and to the batch size (figure in the label-shift section)
# ----------------------------------------------------------------------------
N_REP = 30   # batches per fold, class mix and batch size (scripts/run_batch_size_v2.py)
DETECTORS = ["kNN", "ViM", "Mahalanobis", "Energy", "ReAct", "GradNorm", "UniformCE", "Entropy", "MSP"]
# per-sample averages; nonlinear functions of per-sample averages; batch-level statistics
GROUPS = {"Per-sample (UAE)": ["ATC-NE", "ATC-MC", "ATC-Dist", "ATC-DistCS", "AC", "DoC", "Reg-ATC"],
          "Nonlinear in per-sample averages": ["MaNo", "MDE"],
          "Batch-level": ["COTT", "COT (native)", "COT", "MLLS", "BBSE", "COT-MLLS", "COTT-MLLS", "COT-BBSE", "COTT-BBSE", "NuclearNorm", "Dispersion", "LabelShiftL1",
                          "GdScore"]}
# statistics passed through a linear map that is fitted at the batch size they are evaluated at
REFIT = ["NuclearNorm", "COT", "Reg-ATC", "LabelShiftL1", "MaNo", "Dispersion", "MDE", "GdScore"]
AXES = {"class": (("k1", 100), ("iid", 100)), "batch": (("iid", 10), ("iid", 100))}


def _spread(mu, mad):
    """Standard deviation of a normal variable with mean mu and mean absolute value mad."""
    from scipy.optimize import brentq
    from scipy.stats import norm
    if mad <= abs(mu) + 1e-9:
        return 0.0
    f = lambda s: s * np.sqrt(2 / np.pi) * np.exp(-mu ** 2 / (2 * s * s)) + mu * (1 - 2 * norm.cdf(-mu / s)) - mad
    return brentq(f, 1e-9, 5)


def sensitivity_blocks():
    """{axis: (sensitivity, noise floor)} as blocks x methods.

    The sensitivity to a change of configuration is the change in the mean signed error of a method,
    |mean e (changed) - mean e (original mix, 100 inputs)|, averaged over the folds of a block. It is zero for an
    estimator whose error does not change.
      class  e = estimate - accuracy of the batch, since the class mix changes the accuracy of a batch. A label-blind
             estimator (the oracle, which predicts the accuracy of the fold) scores the change in true accuracy.
      batch  e = estimate - accuracy of the fold the batch is drawn from (bias minus that of the label-blind oracle),
             since the expected accuracy of a batch does not depend on its size; this removes the sampling noise of
             the accuracy of small batches.
    The noise floor is the value that sampling 30 batches alone gives an estimator whose expected error does not
    change, from the spread of e across batches (recovered from mean e and mean |e| under a normal approximation)."""
    r = pd.read_csv(ROWS)
    r = r[(r["category"] == "Organic") & ~r["fold"].isin(EXCLUDED_NATURAL_FOLDS)].assign(Method=lambda x: x["Method"].map(_name))
    k = B + ["fold", "scheme", "batch_size"]
    o = r[r["Method"] == ORACLE].set_index(k)["bias"].rename("oracle_bias")
    r = r.join(o, on=k)
    target = {"class": (r["bias"], r["MAE"]), "batch": (r["bias"] - r["oracle_bias"], r["MAE_fold"])}
    out = {}
    for ax, (new, ref) in AXES.items():
        mu, mad = target[ax]
        g = pd.DataFrame({"mu": mu, "sd": [_spread(a, b) for a, b in zip(mu, mad)]}, index=r.index)
        g = pd.concat([r[k + ["Method"]], g], axis=1).set_index(k + ["Method"])
        a, b = g.xs(new, level=("scheme", "batch_size")), g.xs(ref, level=("scheme", "batch_size"))
        d = pd.DataFrame({"s": (a["mu"] - b["mu"]).abs(),
                          "floor": np.sqrt((a["sd"] ** 2 + b["sd"] ** 2) / N_REP) * np.sqrt(2 / np.pi)})
        blk = d.groupby(level=B + ["Method"]).mean()
        out[ax] = (blk["s"].unstack("Method"), blk["floor"].unstack("Method"))
    return out


def p_less_sensitive(s, m, ref, rope=0.01, seed=0):
    """P(sensitivity of m is lower than that of ref by more than rope), Bayesian bootstrap over blocks."""
    d = (s[m] - s[ref]).dropna().to_numpy()
    w = np.random.default_rng(seed).dirichlet(np.ones(len(d)), dv.N_DRAWS)
    return float((w @ d < -rope).mean())


def sensitivity_figure():
    import matplotlib.pyplot as plt
    from experiments.paper_figures import _save
    sb = sensitivity_blocks()
    S = pd.DataFrame({ax: sb[ax][0].mean() for ax in AXES})
    F = pd.DataFrame({ax: sb[ax][1].mean() for ax in AXES})
    groups = {"OOD detectors": DETECTORS, **GROUPS}
    # validated all-pairs (normal and colour-deficient vision); also used by error_sources.paper_figure
    colors = dict(zip(groups, ["#2a78d6", "#1baf7a", "#a12a6a", "#eb6834"]))
    marks = dict(zip(groups, ["o", "s", "D", "^"]))
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    fl = F.loc[[m for ms in groups.values() for m in ms]]
    fx, fy = fl["batch"].median(), fl["class"].median()
    ax.axvline(fx, color="#9a9890", lw=0.9, ls="--", zorder=1)
    ax.axhline(fy, color="#9a9890", lw=0.9, ls="--", zorder=1)
    blind = S.loc[ORACLE, "class"]   # a label-blind estimator changes its error by the change in true accuracy
    ax.axhline(blind, color="#3d3b36", lw=0.9, ls=":", zorder=1)
    for gname, ms in groups.items():
        for m in ms:
            open_ = m in REFIT
            ax.scatter(S.loc[m, "batch"], S.loc[m, "class"], s=30, marker=marks[gname], zorder=3, linewidths=1.2,
                       facecolor="white" if open_ else colors[gname], edgecolor=colors[gname])
    # one label per point or per group of coinciding points
    labels = [("Entropy", "9 OOD detectors", 0, 11, "center"), ("ATC-NE", "ATC-NE, ATC-MC, AC, DoC", 7, -4, "left"),
              ("Reg-ATC", "ATC-ER", 6, -2, "left"), ("MaNo", "MaNo, MDE", 7, 2, "left"),
              ("COTT", "COT, COTT", -7, 0, "right"), ("Dispersion", "Dispersion", 6, 0, "left"),
              ("NuclearNorm", "Nuclear Norm", -7, 0, "right"), ("COT", "COT-ER", -6, 0, "right"),
              ("LabelShiftL1", "Label-marginal $L_1$", 0, 10, "center")]
    for m, text, dx, dy, ha in labels:
        ax.annotate(text, (S.loc[m, "batch"], S.loc[m, "class"]), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=8.5, color="#3d3b36")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.01, 0.25)
    ax.set_ylim(0.012, 0.5)
    from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    ax.xaxis.set_major_locator(FixedLocator([0.01, 0.02, 0.05, 0.1, 0.2]))
    ax.yaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5]))
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(fmt)
        a.set_minor_locator(NullLocator())
    ax.set_xlabel("Change in error, batches of 10 vs. 100 inputs")
    ax.set_ylabel("Change in error,\nsingle class vs. original class mix")
    ax.grid(color="#e4e3df", lw=0.6)
    handles = [plt.Line2D([], [], ls="", marker=marks[g], color=colors[g], label=g, ms=5) for g in groups]
    handles.append(plt.Line2D([], [], ls="", marker="o", mfc="white", mec="#6b6963", label="Map refitted per batch size",
                              ms=5))
    handles.append(plt.Line2D([], [], ls=":", color="#3d3b36", lw=0.9, label="Label-blind estimator"))
    handles.append(plt.Line2D([], [], ls="--", color="#9a9890", lw=0.9, label="Noise floor (median)"))
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3,
              columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout()
    _save(fig, "sensitivity")
    return S, F, sb


def sensitivity_summary(sb=None):
    sb = sensitivity_blocks() if sb is None else sb
    rows = {}
    for ax in AXES:
        s = sb[ax][0]
        rows[ax] = {f"P<{ref}:{m}": round(p_less_sensitive(s, m, ref), 3) for ref in ("COTT", "ATC-NE") for m in DETECTORS}
    return pd.DataFrame(rows)
