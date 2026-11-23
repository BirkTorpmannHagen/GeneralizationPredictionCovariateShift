"""
OOD-detector-based estimators against UAE methods, without picking a winner.

Our estimator selects one detector per (dataset, architecture). To make sure that the comparison with UAE methods is
not driven by this selection, every OOD detector is ranked here as an accuracy estimator in its own right (detection
rate, linear map fitted on the synthetic shifts, detector held fixed) next to every UAE method, on the natural shifts.

  ranking table      average rank and MAE over the (dataset, architecture) blocks for all nine detector-based
                     estimators, the selected-detector estimator and all UAE methods, with each method's sensitivity
                     to label shift (how far its estimate moves on single-class batches beyond the true accuracy).
  best-of-family     per dataset and architecture, the best detector-based estimator against the best UAE method.
                     Both are chosen with the natural-shift labels, so this is a symmetric upper bound for each family,
                     not a deployable procedure.

Outputs figures/detector_vs_uae_ranking.csv, figures/detector_vs_uae_best.csv and the two LaTeX tables.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments.ranking_analysis import (CLASSIFIERS, OURS, block_scores, friedman_tests, natural_eval_rows,
                                          rank_matrix)

FIG = "figures"
PAPER = "OODDetectorsAreUAE"
B = ["Dataset", "Model"]
SELECTED = "Selected detector"
SELECTED_UAE = "Selected UAE statistic"
# UAE statistics that are mapped to accuracy by a linear map on the synthetic shifts (and can thus be selected by R^2)
# "COT" and "Reg-ATC" are the equal-resource (ER) variants of COT and ATC: the published statistic passed through the same
# linear map on the synthetic shifts as our estimator. "COT (native)" and "ATC-MC"/"ATC-NE" are the methods as published.
UAE_CALIBRATED = ["NuclearNorm", "COT", "LabelShiftL1", "MaNo", "Dispersion", "MDE", "Reg-ATC"]
UAE = ["ATC-MC", "ATC-NE", "Reg-ATC", "AC", "DoC", "NuclearNorm", "COT", "COT (native)", "COTT", "LabelShiftL1", "MaNo",
       "Dispersion", "MDE"]
TEX = {"Reg-ATC": "ATC-ER", "COT": "COT-ER", "COT (native)": "COT", "NuclearNorm": "Nuclear Norm", "LabelShiftL1": "Label-marginal $L_1$",
       "MaNo (Taylor)": "MaNo (Taylor)$^\\ddagger$", "UniformCE": "Uniform-CE", SELECTED: "Highest $R^2$ on synthetic shifts", SELECTED_UAE: "Highest $R^2$ on synthetic shifts"}
# label-shift rows use slightly different method names
LS_NAME = {"Reg-ATC": "ATC (regressed)", SELECTED: "Ours (DR)"}
MODEL_TEX = {"resnet": "ResNet-101", "vit": "ViT-B/16"}
DS_TEX = {"IWildCam": "iWildCam"}


def uae_r2(cache=f"{FIG}/uae_synthetic_r2.csv"):
    """R^2 of the linear map statistic -> accuracy drop on the synthetic shifts, per (dataset, architecture) and
    calibrated UAE statistic: the same label-free criterion by which our estimator selects its detector."""
    import os
    if os.path.exists(cache):
        return pd.read_csv(cache, index_col=[0, 1])
    from experiments.ablations import _perfold_stat, mde_statistic
    from experiments.accuracy_prediction import (_atc_threshold, _is_synthetic_shift_type,
                                                 _parse_shift_type_from_fold)
    from experiments.ranking_analysis import CLASSIFICATION, _fit_r2
    from utils import load_data
    out = {}
    s = pd.read_csv(f"{FIG}/softmax_stats.csv")
    if "dispersion" not in s.columns and "dispersion_proj" in s.columns:
        s["dispersion"] = s["dispersion_proj"]
    cols = {"NuclearNorm": "nuclear_norm", "COT": "cot_err", "LabelShiftL1": "label_shift_l1", "MaNo": "mano",
            "MaNo (Taylor)": "mano_taylor", "Dispersion": "dispersion"}
    for (ds, m), g in s.groupby(B):
        ind = g[g["fold"] == "ind_val"]
        if ind.empty:
            continue
        g = g.assign(gap=float(ind["true_acc"].mean()) - g["true_acc"],
                     st=g["fold"].map(_parse_shift_type_from_fold))
        syn = g[g["st"].map(_is_synthetic_shift_type)]
        for method, col in cols.items():
            if col in syn.columns and syn[col].notna().any():
                out[(ds, m, method)] = _fit_r2(syn.rename(columns={col: "stat"})[["stat", "gap"]].dropna())
    for ds in CLASSIFICATION:
        for m in CLASSIFIERS:
            e = load_data(ds, "energy", batch_size=1, samples=1, model=m, shift="")
            if not e.empty:
                pf = _perfold_stat({(ds, m, "energy"): e}, ds, m, "energy", lambda f: mde_statistic(f["feature"].values))
                out[(ds, m, "MDE")] = _fit_r2(pf[(pf["category"] == "Synthetic") & (pf["shift_type"] != "ind")])
            r = load_data(ds, "msp", batch_size=1, samples=1, model=m, shift="")
            if not r.empty:
                iv = r[r["fold"] == "ind_val"]
                tau = _atc_threshold(iv["feature"].values, iv["correct_prediction"].values)
                pf = _perfold_stat({(ds, m, "softmax"): r}, ds, m, "softmax",
                                   lambda f, t=tau: float((f["feature"].values < t).mean()))
                out[(ds, m, "Reg-ATC")] = _fit_r2(pf[(pf["category"] == "Synthetic") & (pf["shift_type"] != "ind")])
    r2 = pd.Series(out).unstack()
    r2.index.names = B
    r2.to_csv(cache)
    return r2


def selected_uae():
    """Per (dataset, architecture): the calibrated UAE statistic with the highest R^2 on the synthetic shifts."""
    r2 = uae_r2()
    return r2[[c for c in UAE_CALIBRATED if c in r2.columns]].idxmax(axis=1)


def combined_rows():
    """Natural-shift rows of every detector-based estimator (named by its detector), the selected-detector
    estimator, and every UAE method."""
    d = natural_eval_rows(pd.read_csv(f"{FIG}/ranking_detector_rows.csv"))
    d = d[d["Method"] == "Ours-dr95"].copy()
    d["Method"] = d["feature_name"]
    d["family"] = "OOD"
    m = natural_eval_rows(pd.read_csv(f"{FIG}/ranking_method_rows.csv"))
    sel = m[m["Method"] == OURS].copy()
    sel["Method"], sel["family"] = SELECTED, "OOD"
    u = m[m["Method"].isin(UAE)].copy()
    u["family"] = "UAE"
    pick = selected_uae()
    su = u[[pick.get((a, b)) == c for a, b, c in zip(u["Dataset"], u["Model"], u["Method"])]].copy()
    su["Method"] = SELECTED_UAE
    return pd.concat([d, sel, u, su], ignore_index=True)


def label_shift_sensitivity(scheme="k1"):
    """Per method: |change in bias from the original class mix to ``scheme``, minus the same change for the
    label-blind oracle|, averaged over natural-shift folds within a block and then over blocks."""
    from experiments.label_shift import natural_rows
    ls = natural_rows(pd.read_csv(f"{FIG}/label_shift_rows.csv",
                                  usecols=["Dataset", "Model", "Method", "scheme", "fold", "category", "bias"]))
    ls = ls[ls["scheme"].isin(["iid", scheme])]
    w = ls.pivot_table(index=B + ["fold", "Method"], columns="scheme", values="bias")
    delta = (w[scheme] - w["iid"]).unstack("Method")
    shift = delta.sub(delta["Oracle (fold accuracy)"], axis=0).abs()
    blk = shift.groupby(level=B).mean()
    blk.columns = [i[3:] if i.startswith("DR:") else i for i in blk.columns]
    pick = selected_uae()
    blk[SELECTED_UAE] = [blk.loc[i, LS_NAME.get(pick[i], pick[i])] if LS_NAME.get(pick[i], pick[i]) in blk.columns
                         else np.nan for i in blk.index]
    return blk.mean()


def ranking(rows=None):
    rows = combined_rows() if rows is None else rows
    fam = rows.groupby("Method")["family"].first()
    scores = block_scores(rows.assign(category="Organic"), "Organic", tuple(B))
    ranks = rank_matrix(scores)
    sens = label_shift_sensitivity()
    t = pd.DataFrame({"family": fam, "avg_rank": ranks.mean(), "mae": scores.mean(),
                      "wins": (ranks == 1).sum(), "top3": (ranks <= 3).sum()})
    t["label_shift"] = [sens.get(LS_NAME.get(m, m), np.nan) for m in t.index]
    t = t.sort_values("avg_rank")
    fr = friedman_tests(scores)
    # family level: mean rank / mean MAE of the nine fixed detectors against the UAE methods, per block
    det = [m for m in t.index if t.loc[m, "family"] == "OOD" and m != SELECTED]
    uae = [m for m in t.index if t.loc[m, "family"] == "UAE" and m != SELECTED_UAE]
    fam_stats = {"rank_ood": ranks[det].mean(axis=1).mean(), "rank_uae": ranks[uae].mean(axis=1).mean(),
                 "p_rank": wilcoxon(ranks[det].mean(axis=1), ranks[uae].mean(axis=1)).pvalue,
                 "mae_ood": scores[det].mean(axis=1).mean(), "mae_uae": scores[uae].mean(axis=1).mean(),
                 "p_mae": wilcoxon(scores[det].mean(axis=1), scores[uae].mean(axis=1)).pvalue,
                 "n_blocks": len(scores), "friedman_p": fr["friedman_p"], "kendalls_W": fr["kendalls_W"]}
    t.to_csv(f"{FIG}/detector_vs_uae_ranking.csv")
    return t, fam_stats, scores


def best_of_family(scores=None):
    """Per (dataset, architecture): lowest-MAE detector-based estimator and lowest-MAE UAE method."""
    if scores is None:
        _, _, scores = ranking()
    rows = combined_rows()
    fam = rows.groupby("Method")["family"].first()
    det = [m for m in scores.columns if fam[m] == "OOD" and m != SELECTED]
    uae = [m for m in scores.columns if fam[m] == "UAE" and m != SELECTED_UAE]
    out = pd.DataFrame({"best_ood": scores[det].idxmin(axis=1), "mae_ood": scores[det].min(axis=1),
                        "best_uae": scores[uae].idxmin(axis=1), "mae_uae": scores[uae].min(axis=1),
                        "mae_selected": scores[SELECTED]})
    out.to_csv(f"{FIG}/detector_vs_uae_best.csv")
    d = out["mae_ood"] - out["mae_uae"]
    stats = {"ood_wins": int((d < 0).sum()), "n": len(out), "mae_ood": out["mae_ood"].mean(),
             "mae_uae": out["mae_uae"].mean(), "p": wilcoxon(d).pvalue}
    return out, stats


def paper_tables():
    t, fs, scores = ranking()
    best_rank, best_mae = t["avg_rank"].min(), t["mae"].min()
    best_ls = t["label_shift"].min()

    def cell(v, top, fmt):
        if not np.isfinite(v):
            return "--"
        s = fmt.format(v)
        return rf"\textbf{{{s}}}" if np.isclose(v, top) else s
    def row(m, r):
        return (f"{TEX.get(m, m)} & {cell(r['avg_rank'], best_rank, '{:.2f}')} & {cell(r['mae'], best_mae, '{:.3f}')} & "
                f"{int(r['wins'])} & {int(r['top3'])} & {cell(r['label_shift'], best_ls, '{:.3f}')} \\\\")

    def mean_row(label, g):
        return (rf"\textit{{{label}}} & \textit{{{g['avg_rank'].mean():.2f}}} & \textit{{{g['mae'].mean():.3f}}} & & & "
                rf"\textit{{{g['label_shift'].mean():.3f}}} \\")
    det = t[(t["family"] == "OOD") & (t.index != SELECTED)]
    uae = t[(t["family"] == "UAE") & (t.index != SELECTED_UAE)]
    lines = [row(m, r) for m, r in det.iterrows()]
    lines += [r"\addlinespace[2pt]", mean_row("Mean, OOD detectors", det), row(SELECTED, t.loc[SELECTED]), r"\midrule"]
    lines += [row(m, r) for m, r in uae.iterrows()]
    lines += [r"\addlinespace[2pt]", mean_row("Mean, UAE methods", uae), row(SELECTED_UAE, t.loc[SELECTED_UAE])]
    pr = "<0.001" if fs["p_rank"] < 1e-3 else f"={fs['p_rank']:.2f}"
    body = rf"""\begin{{table}}[t]
\centering
\caption{{Accuracy estimation on natural shifts with every \gls{{ood}} detector used as an estimator in its own right
(detection rate with a linear map fitted on the synthetic shifts, detector held fixed; top), next to the \gls{{uae}}
methods (bottom). Average rank among all {len(t)} rows and mean \gls{{mae}} over the {fs['n_blocks']} dataset--architecture
blocks (1 = lowest \gls{{mae}}; Friedman $p{'<0.001' if fs['friedman_p'] < 1e-3 else '=' + format(fs['friedman_p'], '.3f')}$,
Kendall's $W={fs['kendalls_W']:.2f}$). Wins and Top 3: blocks in which the method ranks first or among the first three.
Label shift: how far the estimate moves on single-class batches beyond the change in true accuracy (lower is better).
-ER: equal-resource variant, the published statistic passed through the same linear map as the detectors. Highest
$R^2$ on synthetic shifts: for each block, the detector (top) or the linearly mapped \gls{{uae}} statistic (bottom)
whose map fits the synthetic shifts best, a label-free selection; the top one is our estimator. The mean ranks
of the two groups do not differ significantly (Wilcoxon $p{pr}$ over blocks).}}
\label{{tab:uae_ranking}}
\footnotesize\renewcommand{{\arraystretch}}{{0.88}}
\begin{{tabular}}{{lccccc}}
\toprule
Method & Avg. rank $\downarrow$ & MAE $\downarrow$ & Wins & Top 3 & Label shift $\downarrow$ \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    with open(f"{PAPER}/tables/tab_uae_ranking.tex", "w") as f:
        f.write(body)
    two_config_table()  # the ranking table of the paper: both configurations, with Bayesian markers
    best, bs = best_of_family(scores)
    lines = []
    for ds in best.index.get_level_values(0).unique():
        cells = []
        for model in CLASSIFIERS:
            r = best.loc[(ds, model)]
            o, u = f"{r['mae_ood']:.3f}", f"{r['mae_uae']:.3f}"
            o = rf"\textbf{{{o}}}" if r["mae_ood"] <= r["mae_uae"] else o
            u = rf"\textbf{{{u}}}" if r["mae_uae"] < r["mae_ood"] else u
            cells += [f"{TEX.get(r['best_ood'], r['best_ood'])} & {o}", f"{TEX.get(r['best_uae'], r['best_uae'])} & {u}"]
        lines.append(f"{DS_TEX.get(ds, ds)} & " + " & ".join(cells) + r" \\")
    body = rf"""\begin{{table}}[t]
\centering
\caption{{Best \gls{{ood}}-detector-based estimator against the best \gls{{uae}} method for each dataset and architecture
(\gls{{mae}} on natural shifts). Both are chosen with the labels of the natural shifts, so the table compares the best case
of each family rather than a deployable procedure. The best detector has the lower error in {bs['ood_wins']} of the
{bs['n']} blocks (mean \gls{{mae}} {bs['mae_ood']:.3f} against {bs['mae_uae']:.3f}, Wilcoxon $p={bs['p']:.2f}$).}}
\label{{tab:best_of_family}}
\small
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lllllllll}}
\toprule
 & \multicolumn{{4}}{{c}}{{{MODEL_TEX[CLASSIFIERS[0]]}}} & \multicolumn{{4}}{{c}}{{{MODEL_TEX[CLASSIFIERS[1]]}}} \\
\cmidrule(lr){{2-5}}\cmidrule(lr){{6-9}}
Dataset & Best detector & MAE & Best UAE method & MAE & Best detector & MAE & Best UAE method & MAE \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}}}
\end{{table}}
"""
    with open(f"{PAPER}/tables/tab_best_of_family.tex", "w") as f:
        f.write(body)
    return t, fs, best, bs


def per_benchmark_tables():
    """Per-dataset MAE on natural shifts for every row of the ranking table, one LaTeX table per architecture
    (tables/mae_per_dataset_<model>.tex). Also lists the mean-score variant of our estimator and PRE."""
    from experiments import paper_figures as pf
    from experiments.ranking_analysis import CLASSIFICATION
    rows = combined_rows()
    extra = pf.method_rows(pf.tables())
    extra = extra[extra["Method"].isin(["Ours-mean (nested sel.)", "PRE"])].copy()
    extra["family"] = np.where(extra["Method"] == "PRE", "UAE", "OOD")
    rows = pd.concat([rows, extra], ignore_index=True)
    t, _, _ = ranking()
    det = [m for m in t.index if t.loc[m, "family"] == "OOD" and m != SELECTED]
    uae = [m for m in t.index if t.loc[m, "family"] == "UAE" and m != SELECTED_UAE]
    tex = {**TEX, "Ours-mean (nested sel.)": "Highest $R^2$ on synthetic shifts (mean score)"}
    blk = rows.groupby(["Model", "Method", "Dataset"])["MAE"].mean().unstack()
    out = {}
    for model in CLASSIFIERS:
        piv = blk.loc[model].reindex(columns=CLASSIFICATION)
        piv["Mean"] = piv[CLASSIFICATION].mean(axis=1, skipna=False)
        best = piv.min(axis=0)

        def row(m, italic=False):
            if m not in piv.index:
                return None
            cells = ["--" if pd.isna(v) else (rf"\textbf{{{v:.3f}}}" if np.isclose(v, best[c]) else f"{v:.3f}")
                     for c, v in piv.loc[m].items()]
            return f"{tex.get(m, m)} & " + " & ".join(cells) + r" \\"

        def mean_row(label, members):
            g = piv.loc[[m for m in members if m in piv.index]].mean(axis=0)
            return rf"\textit{{{label}}} & " + " & ".join(rf"\textit{{{v:.3f}}}" for v in g) + r" \\"
        lines = [row(m) for m in det] + [r"\addlinespace[2pt]", mean_row("Mean, OOD detectors", det), row(SELECTED),
                                         row("Ours-mean (nested sel.)"), r"\midrule"]
        lines += [row(m) for m in uae] + [row("PRE"), r"\addlinespace[2pt]", mean_row("Mean, UAE methods", uae),
                                          row(SELECTED_UAE)]
        head = " & ".join(DS_TEX.get(d, d) for d in CLASSIFICATION)
        body = rf"""\begin{{tabular}}{{l{'c' * (len(CLASSIFICATION) + 1)}}}
\toprule
Method & {head} & Mean \\
\midrule
{chr(10).join(x for x in lines if x)}
\bottomrule
\end{{tabular}}
"""
        with open(f"{PAPER}/tables/mae_per_dataset_{model}.tex", "w") as f:
            f.write(body)
        out[model] = piv
    # mean over the two architectures (methods available for both only)
    both = rows.groupby(["Method", "Dataset", "Model"])["MAE"].mean().unstack("Model")
    piv = both.mean(axis=1, skipna=False).unstack("Dataset").reindex(columns=CLASSIFICATION)
    piv["Mean"] = piv[CLASSIFICATION].mean(axis=1, skipna=False)
    best = piv.min(axis=0)

    def mrow(m):
        if m not in piv.index or piv.loc[m].isna().all():
            return None
        cells = ["--" if pd.isna(v) else (rf"\textbf{{{v:.3f}}}" if np.isclose(v, best[c]) else f"{v:.3f}")
                 for c, v in piv.loc[m].items()]
        return f"{tex.get(m, m)} & " + " & ".join(cells) + r" \\"

    def mmean(label, members):
        g = piv.loc[[m for m in members if m in piv.index]].mean(axis=0)
        return rf"\textit{{{label}}} & " + " & ".join(rf"\textit{{{v:.3f}}}" for v in g) + r" \\"
    def mbest(label, members):
        g = piv.loc[[m for m in members if m in piv.index], CLASSIFICATION].min(axis=0)  # lowest MAE per dataset
        vals = list(g) + [g.mean()]
        return f"{label} & " + " & ".join(f"{v:.3f}" for v in vals) + r" \\"
    lines = [mrow(m) for m in det] + [r"\addlinespace[2pt]", mmean("Mean, OOD detectors", det), r"\midrule"]
    lines += [mrow(m) for m in uae] + [r"\addlinespace[2pt]", mmean("Mean, UAE methods", uae), r"\midrule"]
    lines += [mbest("Best OOD detector per dataset", det), mbest("Best UAE method per dataset", uae)]
    head = " & ".join(DS_TEX.get(d, d) for d in CLASSIFICATION)
    with open(f"{PAPER}/tables/mae_per_dataset_mean.tex", "w") as f:
        f.write(rf"""\begin{{tabular}}{{l{'c' * (len(CLASSIFICATION) + 1)}}}
\toprule
Method & {head} & Mean \\
\midrule
{chr(10).join(x for x in lines if x)}
\bottomrule
\end{{tabular}}
""")
    out["mean"] = piv
    return out


if __name__ == "__main__":
    per_benchmark_tables()
    t, fs, best, bs = paper_tables()
    print(t.round(3).to_string())
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in fs.items()})
    print(best.round(3).to_string())
    print(bs)


# ----------------------------------------------------------------------------
# Both configurations: natural shifts with the original class mix, and with label shift
# ----------------------------------------------------------------------------
BIASED = ["dir1", "dir01", "k5", "k2", "k1", "hard", "easy"]
LS_TO_NAME = {"Ours (DR)": SELECTED, "ATC (regressed)": "Reg-ATC"}


def biased_units():
    """Per (Dataset, Model, natural-shift fold) x method: MAE under label shift, averaged over the seven shifted
    class mixes (batches of 100 re-drawn from the fold). Columns use the names of the ranking table."""
    from experiments.label_shift import natural_rows
    ls = natural_rows(pd.read_csv(f"{FIG}/label_shift_rows.csv",
                                  usecols=["Dataset", "Model", "Method", "scheme", "fold", "category", "MAE"]))
    ls = ls[ls["scheme"].isin(BIASED)].copy()
    ls["Method"] = [m[3:] if m.startswith("DR:") else LS_TO_NAME.get(m, m) for m in ls["Method"]]
    ls = ls[~ls["Method"].isin(["Oracle (fold accuracy)", "Ours (mean)"])]
    u = ls.pivot_table(index=B + ["fold"], columns="Method", values="MAE", aggfunc="mean")
    pick = selected_uae()
    u[SELECTED_UAE] = [u.loc[i, pick[i[:2]]] if pick[i[:2]] in u.columns else np.nan for i in u.index]
    return u


def unbiased_units():
    """Per (Dataset, Model, natural-shift fold) x method: MAE on the fold with its original class mix."""
    return combined_rows().pivot_table(index=B + ["fold"], columns="Method", values="MAE", aggfunc="mean")


def versus_best_uae(units, rope=0.01):
    """Hierarchical Bayesian comparison (bayesian_test.sample; folds grouped by dataset) of every detector-based row
    with the UAE method that has the lowest block-mean MAE in this configuration.
    Returns (name of that method, DataFrame indexed by detector row with p_better / p_equiv / p_worse)."""
    from experiments.bayesian_test import probs, sample
    fam = combined_rows().groupby("Method")["family"].first()
    blk = units.groupby(level=B).mean()
    uae = [m for m in units.columns if fam.get(m) == "UAE" and m != SELECTED_UAE]
    ref = blk[uae].mean().idxmin()
    out = {}
    for m in [c for c in units.columns if fam.get(c) == "OOD"]:
        d = (units[m] - units[ref]).dropna()
        post = sample([g.to_numpy() for _, g in d.groupby(level="Dataset")])
        out[m] = dict(zip(("p_better", "p_equiv", "p_worse"), probs(post["delta0"], rope)), mean_diff=float(d.mean()))
    return ref, pd.DataFrame(out).T


def two_config_summary():
    """Average rank and MAE of every row in both configurations, with the Bayesian comparison against the best UAE
    method of each configuration."""
    res = {}
    for name, units in [("plain", unbiased_units()), ("biased", biased_units())]:
        scores = units.groupby(level=B).mean().dropna(axis=1, how="all")
        scores = scores[[c for c in scores.columns if scores[c].notna().all()]]
        ranks = rank_matrix(scores)
        ref, bay = versus_best_uae(units[scores.columns])
        res[name] = {"rank": ranks.mean(), "mae": scores.mean(), "ref": ref, "bayes": bay, "n_rows": scores.shape[1]}
    return res


P_CREDIBLE = 0.95


def sensitivity_units(scheme="k1"):
    """Per (Dataset, Model, natural-shift fold) x method: |change in bias from the original class mix to ``scheme``,
    minus the same change for the label-blind oracle|. Columns use the names of the ranking table."""
    from experiments.label_shift import natural_rows
    ls = natural_rows(pd.read_csv(f"{FIG}/label_shift_rows.csv",
                                  usecols=["Dataset", "Model", "Method", "scheme", "fold", "category", "bias"]))
    ls = ls[ls["scheme"].isin(["iid", scheme])]
    w = ls.pivot_table(index=B + ["fold", "Method"], columns="scheme", values="bias")
    delta = (w[scheme] - w["iid"]).unstack("Method")
    u = delta.sub(delta["Oracle (fold accuracy)"], axis=0).abs()
    u.columns = [m[3:] if m.startswith("DR:") else LS_TO_NAME.get(m, m) for m in u.columns]
    return u


def sensitivity_vs(refs, rope=0.01):
    """Hierarchical Bayesian comparison of every detector-based row's label-shift sensitivity with each reference
    UAE method: {reference: Series of P(detector practically less sensitive)}."""
    from experiments.bayesian_test import probs, sample
    u = sensitivity_units()
    fam = combined_rows().groupby("Method")["family"].first()
    out = {}
    for ref in refs:
        ps = {}
        for m in [c for c in u.columns if fam.get(c) == "OOD"]:
            d = (u[m] - u[ref]).dropna()
            ps[m] = probs(sample([g.to_numpy() for _, g in d.groupby(level="Dataset")])["delta0"], rope)[0]
        out[ref] = pd.Series(ps)
    return out


def two_config_table(res=None):
    """LaTeX ranking table: average rank and MAE with the original class mix and under label shift, plus the label-shift
    sensitivity. Detector-based rows carry a marker from the Bayesian comparison with the best UAE method of the
    configuration: dagger = practically more accurate with probability >= P_CREDIBLE; asterisk = no credible
    difference (neither is practically more accurate with probability >= P_CREDIBLE); no marker = the UAE method is
    practically more accurate with probability >= P_CREDIBLE."""
    res = two_config_summary() if res is None else res
    sens = label_shift_sensitivity()
    fam = combined_rows().groupby("Method")["family"].first()
    P, Q = res["plain"], res["biased"]
    order = P["rank"].sort_values().index
    det = [m for m in order if fam[m] == "OOD" and m != SELECTED]
    uae = [m for m in order if fam[m] == "UAE" and m != SELECTED_UAE]
    best = {(k, c): res[k][c].min() for k in res for c in ("rank", "mae")}
    ls_vals = pd.Series({m: sens.get(LS_NAME.get(m, m), np.nan) for m in order})

    # Symbols: with the original class mix the reference is that configuration's best UAE method (dagger = credibly
    # better, asterisk = no credible difference); under label shift it is that configuration's best UAE method
    # (double dagger = credibly better, circ = no credible difference). The sensitivity column carries a dagger /
    # double dagger when the detector is credibly less sensitive than the respective reference.
    SYM = {"plain": (r"$^\dagger$", "$^*$"), "biased": (r"$^\ddagger$", r"$^\circ$")}
    sens_p = sensitivity_vs([res["plain"]["ref"], res["biased"]["ref"]])

    def mark(k, m):
        b = res[k]["bayes"]
        if m not in b.index:
            return ""
        if b.loc[m, "p_better"] >= P_CREDIBLE:
            return SYM[k][0]
        return "" if b.loc[m, "p_worse"] >= P_CREDIBLE else SYM[k][1]

    def sens_mark(m):
        out = ""
        for k in ("plain", "biased"):
            p = sens_p[res[k]["ref"]]
            if m in p.index and p[m] >= P_CREDIBLE:
                out += SYM[k][0]
        return out

    def num(k, c, m, fmt):
        v = res[k][c].get(m, np.nan)
        if not np.isfinite(v):
            return "--"
        t = fmt.format(v)
        t = rf"\textbf{{{t}}}" if np.isclose(v, best[(k, c)]) else t
        return t + (mark(k, m) if c == "mae" else "")

    def row(m):
        v = ls_vals[m]
        lsc = "--" if not np.isfinite(v) else (rf"\textbf{{{v:.3f}}}" if np.isclose(v, ls_vals.min()) else f"{v:.3f}")
        lsc += sens_mark(m)
        return (f"{TEX.get(m, m)} & {num('plain', 'rank', m, '{:.2f}')} & {num('plain', 'mae', m, '{:.3f}')} & "
                f"{num('biased', 'rank', m, '{:.2f}')} & {num('biased', 'mae', m, '{:.3f}')} & {lsc} \\\\")

    def mean_row(label, ms):
        c = [f"{res[k][col].reindex(ms).mean():.{2 if col == 'rank' else 3}f}" for k in ("plain", "biased") for col in ("rank", "mae")]
        c.append(f"{ls_vals.reindex(ms).mean():.3f}")
        return rf"\textit{{{label}}} & " + " & ".join(rf"\textit{{{x}}}" for x in c) + r" \\"
    lines = [row(m) for m in det] + [r"\addlinespace[2pt]", mean_row("Mean, OOD detectors", det), row(SELECTED), r"\midrule"]
    lines += [row(m) for m in uae] + [r"\addlinespace[2pt]", mean_row("Mean, UAE methods", uae), row(SELECTED_UAE)]
    refs = {k: TEX.get(res[k]["ref"], res[k]["ref"]) for k in res}
    same = refs["plain"] == refs["biased"]
    ref_txt = (f"{refs['plain']} in both configurations" if same
               else f"{refs['plain']} with the original mix and {refs['biased']} under label shift")
    body = rf"""\begin{{table}}[t]
\centering
\caption{{Accuracy estimation on natural shifts: \gls{{ood}} detectors as estimators with the detector held fixed (top)
and \gls{{uae}} methods (bottom). Average rank (1 = lowest \gls{{mae}}) and mean \gls{{mae}} over the 14
dataset--architecture blocks, with the original class mix and under label shift (mean over the seven shifted class
mixes of \Cref{{sec:label_shift}}). $\Delta$: movement of the estimate on single-class batches beyond the change in
true accuracy. -ER: equal-resource variant. Highest $R^2$ on synthetic shifts: label-free selection of the detector
(top; our estimator) or of the linearly mapped \gls{{uae}} statistic (bottom) per block. Markers compare a detector with the
\gls{{uae}} method of lowest \gls{{mae}} in the same configuration, in the hierarchical Bayesian analysis. Against
{refs['plain']} (best with the original mix): $^\dagger$ credibly better (probability $\geq {P_CREDIBLE}$), $^*$ no
credible difference. Against {refs['biased']} (best under label shift): $^\ddagger$ credibly better, $^\circ$ no credible
difference. In the $\Delta$ column, $^\dagger$ and $^\ddagger$ mark a detector that is credibly less sensitive than
the respective method.}}
\label{{tab:uae_ranking}}
\footnotesize\renewcommand{{\arraystretch}}{{0.88}}
\begin{{tabular}}{{lccccc}}
\toprule
 & \multicolumn{{2}}{{c}}{{Original class mix}} & \multicolumn{{2}}{{c}}{{Label shift}} & \\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}
Method & Avg. rank $\downarrow$ & MAE $\downarrow$ & Avg. rank $\downarrow$ & MAE $\downarrow$ & $\Delta$ $\downarrow$ \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    with open(f"{PAPER}/tables/tab_uae_ranking.tex", "w") as f:
        f.write(body)
    return res
