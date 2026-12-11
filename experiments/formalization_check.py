"""
Details of the calibrated detection-rate estimators (appendix of the paper): the accuracy drop on unflagged inputs,
error bars from held-out synthetic shift families, and linear against monotone calibration. The error analysis of the
results section is produced by experiments/error_sources.py.

For a detector with flagged region A (verdict g = 1[D > tau]) and a fold R,
    Acc(R) = (1 - DR_R) * a0_R + DR_R * a1_R,      a0_R / a1_R = accuracy on unflagged / flagged inputs,
    Err(R) = rho_R * DR_R + xi_R,                   rho_R = 1 - a1_R,  xi_R = error mass on unflagged inputs.
The linear map b + w * DR fitted on the synthetic shifts implies an accuracy of b on unflagged and b + w on flagged
inputs, so its error on a natural shift Q splits into
    unflagged term (1 - DR_Q) * (b - a0_Q)    and    flagged term DR_Q * (b + w - a1_Q).
(The estimate is clipped to [0, 1] as everywhere else; the unflagged term uses the clipped intercept and the flagged
term is the remainder of the signed error, so the two always sum to the error of the estimate that is evaluated.)

  folds()            per (dataset, architecture, detector, fold): DR, Acc, rho, xi        -> figures/formalization_folds.csv
  natural_shifts()   per natural shift: error, its two terms, the accuracy drop on unflagged and on flagged inputs,
                     the error bar from held-out synthetic families and whether it covers -> figures/formalization_natural.csv
  mixed_streams()    linear against monotone (isotonic) calibration on streams that mix clean and shifted data
                                                                                           -> figures/formalization_mixed.csv
  clean_offset()     detection rate and accuracy of clean data against the least-detected synthetic folds
  tables()           OODDetectorsAreUAE/tables/tab_error_bar.tex and tab_mixed_streams.tex

Run: python -m experiments.formalization_check            (add --refresh to recompute the per-sample quantities)
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

from experiments.ablations import dr_calibration
from experiments.ranking_analysis import CLASSIFICATION, CLASSIFIERS, EXCLUDED_NATURAL_FOLDS
from utils import DSDS, DSD_PRINT_LUT, FEATURE_COLUMN_ALIAS, is_excluded_block, load_data

FIG = "figures"
PAPER = "OODDetectorsAreUAE"
B = ["Dataset", "Model"]
KEY = B + ["Detector"]
DET_ORDER = ["kNN", "Mahalanobis", "ViM", "Energy", "ReAct", "Entropy", "UniformCE", "GradNorm", "MSP"]
COVERAGE = 0.9                      # nominal level of the held-out-family error bar
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)   # share of shifted data in a mixed stream


# ----------------------------------------------------------------------------
# Per-fold quantities (needs the per-sample scores; cached)
# ----------------------------------------------------------------------------
def _fold_quantities(ds, model, det, categories):
    raw = load_data(ds, det, samples=1, model=model, shift="")
    if raw is None or raw.empty:
        return []
    raw = raw[raw["feature_name"] == FEATURE_COLUMN_ALIAS.get(det, det)]
    cal = dr_calibration(raw, 0.95)
    if cal is None:
        return []
    hi, thr = cal
    g = ((raw["feature"] > thr) if hi else (raw["feature"] < thr)).to_numpy(float)
    e = 1.0 - raw["correct_prediction"].to_numpy(float)
    df = pd.DataFrame({"fold": raw["fold"].to_numpy(), "g": g, "e": e, "ge": g * e, "ue": (1 - g) * e})
    agg = df.groupby("fold").agg(n=("g", "size"), DR=("g", "mean"), Err=("e", "mean"), flag_err=("ge", "mean"),
                                 xi=("ue", "mean")).reset_index()
    agg["rho"] = agg["flag_err"] / agg["DR"].where(agg["DR"] > 0)
    agg["Acc"] = 1 - agg["Err"]
    agg["a0"] = 1 - agg["xi"] / (1 - agg["DR"]).where(agg["DR"] < 1)
    agg["a1"] = 1 - agg["rho"]
    agg["category"] = agg["fold"].map(categories)
    agg["Dataset"], agg["Model"], agg["Detector"] = ds, model, DSD_PRINT_LUT.get(det, det)
    return agg.to_dict("records")


def folds(refresh=False, detectors=tuple(DSDS)):
    path = f"{FIG}/formalization_folds.csv"
    if os.path.exists(path) and not refresh:
        return pd.read_csv(path)
    from experiments import paper_figures as pf
    warnings.filterwarnings("ignore")
    t = pf.tables()
    rows = []
    for ds in CLASSIFICATION:
        for m in CLASSIFIERS:
            if is_excluded_block(ds, m):
                continue
            for det in detectors:
                pfold = t.get((ds, m, det, "dr95"))
                if pfold is None:
                    continue
                cats = dict(zip(pfold["fold"], np.where(pfold["category"] == "Synthetic",
                                                        np.where(pfold["shift_type"] == "ind", "ind", "synthetic"),
                                                        np.where(pfold["category"] == "Organic", "natural", "other"))))
                rows += _fold_quantities(ds, m, det, cats)
        print(f"[formalization] {ds}", flush=True)
    f = pd.DataFrame(rows)
    f = f[~f["fold"].isin(EXCLUDED_NATURAL_FOLDS)]
    f.loc[f["fold"].isin(["ind_val", "ind_test"]), "category"] = "ind"
    f.to_csv(path, index=False)
    return f


# ----------------------------------------------------------------------------
# Natural shifts: error, its two terms, held-out-family error bar
# ----------------------------------------------------------------------------
def _fit(x, y):
    w, b = np.polyfit(x, y, 1)
    return b, w


def _predict(b, w, x):
    return np.clip(b + w * np.asarray(x, float), 0.0, 1.0)


def _held_out_family_residuals(cal):
    """Absolute error of the map on each synthetic fold when its whole shift family is left out of the fit."""
    fam = cal["fold"].str.rsplit("_", n=1).str[0].to_numpy()
    x, y = cal["DR"].to_numpy(), cal["Acc"].to_numpy()
    res = np.full(len(cal), np.nan)
    for name in np.unique(fam):
        tr = fam != name
        if tr.sum() < 3 or np.ptp(x[tr]) == 0:
            continue
        b, w = _fit(x[tr], y[tr])
        res[~tr] = np.abs(_predict(b, w, x[~tr]) - y[~tr])
    return res[np.isfinite(res)]


def natural_shifts(f=None):
    f = folds() if f is None else f
    out = []
    for key, g in f.groupby(KEY):
        cal, nat = g[g["category"] == "synthetic"], g[g["category"] == "natural"]
        val = g[g["fold"] == "ind_val"]
        if len(cal) < 3 or nat.empty or val.empty or cal["DR"].std() == 0:
            continue
        b, w = _fit(cal["DR"].to_numpy(), cal["Acc"].to_numpy())
        a0_hat = float(np.clip(b, 0.0, 1.0))
        res = _held_out_family_residuals(cal)
        bar = float(np.quantile(res, COVERAGE))
        v = val.iloc[0]
        for _, r in nat.iterrows():
            est = float(_predict(b, w, r["DR"]))
            err = est - r["Acc"]
            unflagged = (1 - r["DR"]) * (a0_hat - r["a0"]) if r["DR"] < 1 else 0.0
            out.append({**dict(zip(KEY, key)), "fold": r["fold"], "DR": r["DR"], "Acc": r["Acc"], "estimate": est,
                        "error": err, "abs_error": abs(err), "term_unflagged": unflagged, "term_flagged": err - unflagged,
                        "xi": r["xi"], "xi_ind": v["xi"], "xi_ratio": r["xi"] / v["xi"] if v["xi"] > 0 else np.nan,
                        "drop": v["Acc"] - r["Acc"], "drop_unflagged": r["xi"] - v["xi"],
                        "drop_flagged": r["flag_err"] - v["flag_err"],
                        "heldout_mae": float(res.mean()), "bar": bar, "covered": float(abs(err) <= bar),
                        "slope": w, "intercept": b})
    n = pd.DataFrame(out)
    n.to_csv(f"{FIG}/formalization_natural.csv", index=False)
    return n


# ----------------------------------------------------------------------------
# Linear against monotone calibration on pure and on mixed streams
# ----------------------------------------------------------------------------
def mixed_streams(f=None):
    """A stream that mixes clean test data and a natural shift in proportions (1 - lam, lam) has detection rate and
    accuracy equal to the same mixture of the two folds' values (both are averages over the stream). Both maps are
    fitted on the pure synthetic shifts."""
    from sklearn.isotonic import IsotonicRegression
    f = folds() if f is None else f
    out = []
    for key, g in f.groupby(KEY):
        cal, nat, clean = g[g["category"] == "synthetic"], g[g["category"] == "natural"], g[g["fold"] == "ind_test"]
        if len(cal) < 3 or nat.empty or clean.empty or cal["DR"].std() == 0:
            continue
        x, y = cal["DR"].to_numpy(), cal["Acc"].to_numpy()
        b, w = _fit(x, y)
        iso = IsotonicRegression(increasing=False, out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(x, y)
        c = clean.iloc[0]
        for _, r in nat.iterrows():
            for lam in LAMBDAS:
                dr, acc = (1 - lam) * c["DR"] + lam * r["DR"], (1 - lam) * c["Acc"] + lam * r["Acc"]
                out.append({**dict(zip(KEY, key)), "fold": r["fold"], "lam": lam,
                            "err_linear": abs(float(_predict(b, w, dr)) - acc),
                            "err_monotone": abs(float(iso.predict([dr])[0]) - acc)})
    m = pd.DataFrame(out)
    m.to_csv(f"{FIG}/formalization_mixed.csv", index=False)
    return m


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
def _name(d):
    return d.replace("UniformCE", "Uniform-CE")


def summary(n=None, m=None):
    n = pd.read_csv(f"{FIG}/formalization_natural.csv") if n is None else n
    m = pd.read_csv(f"{FIG}/formalization_mixed.csv") if m is None else m
    cols = ["abs_error", "error", "term_unflagged", "term_flagged", "drop", "drop_unflagged", "drop_flagged",
            "heldout_mae", "bar", "covered"]
    t = n.groupby(KEY)[cols].mean().groupby("Detector").mean()
    t["xi_ratio"] = n.groupby("Detector")["xi_ratio"].median()
    t["unflagged_positive"] = n.groupby("Detector")["term_unflagged"].apply(lambda v: (v > 0).mean())
    t["drop_share_unflagged"] = t["drop_unflagged"] / t["drop"]
    mm = m.groupby(KEY + ["lam"])[["err_linear", "err_monotone"]].mean().groupby(["Detector", "lam"]).mean().unstack("lam")
    order = [d for d in DET_ORDER if d in t.index]
    return t.reindex(order), mm.reindex(order)


def clean_offset(f=None):
    """Why some detectors report a drop on clean inputs: per detector (means over blocks), detection rate and accuracy
    of the in-distribution test fold, and of the quarter of the synthetic folds with the lowest detection rates. Where
    the latter have a detection rate no higher than clean data but a lower accuracy, a map fitted on the synthetic
    shifts assigns to the detection rate of clean data an accuracy below the clean one."""
    f = pd.read_csv(f"{FIG}/formalization_folds.csv") if f is None else f
    rows = []
    for key, g in f.groupby(B + ["Detector"]):
        s, ind = g[g["category"] == "synthetic"], g[g["fold"] == "ind_test"]
        if len(ind) != 1 or len(s) < 4:
            continue
        low = s[s["DR"] <= s["DR"].quantile(0.25)]
        rows.append(dict(zip(B + ["Detector"], key), clean_DR=ind["DR"].iloc[0], clean_acc=ind["Acc"].iloc[0],
                         low_DR=low["DR"].mean(), low_acc=low["Acc"].mean()))
    t = pd.DataFrame(rows).groupby("Detector")[["clean_DR", "clean_acc", "low_DR", "low_acc"]].mean()
    return t.reindex([d for d in DET_ORDER if d in t.index])


def tables(n=None, m=None):
    t, mm = summary(n, m)
    n = pd.read_csv(f"{FIG}/formalization_natural.csv") if n is None else n
    n_blocks = n.groupby(B).ngroups
    # (the main error-analysis table, tab_error_analysis, is written by experiments/error_sources.paper_tables)
    lines = [f"{_name(d)} & {100 * r['drop_share_unflagged']:.0f}\\% & {r['heldout_mae']:.3f} & {r['abs_error']:.3f} & "
             f"{r['bar']:.3f} & {100 * r['covered']:.0f}\\% \\\\" for d, r in t.iterrows()]
    body = r"""\begin{table}[t]
\centering
\caption{Unseen drop and transfer of the calibration from synthetic to natural shifts (means over the N_BLOCKS
dataset--architecture blocks). Unseen drop: share of the accuracy drop that occurs on inputs the detector leaves
unflagged. Held-out \gls{mae}: error of the map on a synthetic shift family left out of the fit. Error bar: PCT th
percentile of these errors; covered: share of natural shifts whose error it bounds.}
\label{tab:error_bar}
\small
\begin{tabular}{lccccc}
\toprule
Detector & Unseen drop & Held-out \gls{mae} & \gls{mae} on natural shifts & Error bar & Covered \\
\midrule
""".replace("N_BLOCKS", str(n_blocks)).replace("PCT ", f"{int(100 * COVERAGE)}") + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    with open(f"{PAPER}/tables/tab_error_bar.tex", "w") as fh:
        fh.write(body)

    lams = [l for l in LAMBDAS if l > 0]
    cell = lambda a, b: (rf"\textbf{{{a:.3f}}}" if a <= b else f"{a:.3f}")
    lines = []
    for d in mm.index:
        cells = []
        for l in lams:
            a, b = mm.loc[d, ("err_linear", l)], mm.loc[d, ("err_monotone", l)]
            cells += [cell(a, b), cell(b, a)]
        lines.append(f"{_name(d)} & " + " & ".join(cells) + r" \\")
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{int(100 * l)}\% shifted}}" if l < 1 else r"\multicolumn{2}{c}{Natural shift alone}"
                      for l in lams)
    rules = "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(lams)))
    body = r"""\begin{table}[t]
\centering
\caption{Linear against monotone (isotonic) calibration of the detection rate, both fitted on the synthetic shifts:
\gls{mae} on streams that mix clean in-distribution test data with a natural shift, by the share of shifted data, and
on the natural shift alone (means over the N_BLOCKS dataset--architecture blocks). Lower of each pair in bold.}
\label{tab:mixed_streams}
\small
\begin{tabular}{l""".replace("N_BLOCKS", str(n_blocks)) + "cc" * len(lams) + r"""}
\toprule
 & """ + head + r""" \\
""" + rules + r"""
Detector & """ + " & ".join(["Linear & Monotone"] * len(lams)) + r""" \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    with open(f"{PAPER}/tables/tab_mixed_streams.tex", "w") as fh:
        fh.write(body)
    return t, mm


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    warnings.filterwarnings("ignore")
    f = folds(refresh="--refresh" in sys.argv)
    n = natural_shifts(f)
    m = mixed_streams(f)
    t, mm = tables(n, m)
    print("== per detector (means over blocks)\n", t.round(3).to_string())
    from scipy.stats import spearmanr
    print("Spearman over detectors, MAE vs share of the drop on unflagged inputs:", spearmanr(t["abs_error"], t["drop_share_unflagged"]),
          "| vs xi ratio:", spearmanr(t["abs_error"], t["xi_ratio"]), "| vs unflagged term:", spearmanr(t["abs_error"], t["term_unflagged"]))
    print("held-out-family MAE vs natural MAE:", (t["abs_error"] / t["heldout_mae"]).round(2).to_dict())
    print("== clean data against the least-detected quarter of the synthetic folds\n", clean_offset(f).round(3).to_string())
    print("\n== linear / monotone MAE by share of shifted data\n", mm.round(3).to_string())
    k = n[n["Detector"] == "kNN"]
    print("\n== kNN, natural shifts\n", k[B + ["fold", "DR", "Acc", "estimate", "error", "term_unflagged", "term_flagged",
                                             "xi_ratio", "drop", "drop_unflagged", "drop_flagged", "bar", "covered"]].round(3).to_string(index=False))
