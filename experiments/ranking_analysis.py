"""
Multi-benchmark ranking analysis (Demšar, JMLR 2006; Benavoli et al., JMLR 2016).

Two questions, each answered with the same machinery:

  A. Which OOD detector makes the best accuracy estimator?  The eight post-hoc
     detectors are ranked against each other, separately for the two aggregate
     statistics the paper uses (raw mean score, and detection rate at the 0.95
     in-distribution quantile).
  B. How does the estimator rank against the UAE baselines?  The estimator enters
     with its detector chosen by *nested* leave-one-shift-family-out selection on the
     synthetic calibration families (no natural-shift labels are used), next to ATC, AC,
     DoC, Nuclear Norm, the COT-style score and the ATC-soft-rate regression.

Protocol
--------
* Synthetic shifts are calibration data only: the linear accuracy map is fitted on them and the
  nested detector selection runs on them.  Evaluation uses natural (organic) shift folds only;
  ind_test / ind_val are not evaluation targets.
* Block (the "dataset" of Demšar's setup) = one (Dataset, Model) pair.  Each block
  gets one score per method: the mean MAE over its natural-shift folds, with the map fitted
  on all synthetic calibration families.
* Within a block, methods are ranked by MAE (1 = best; ties get the average rank).
* Reported per method: average rank, median rank, number of wins (rank 1), and the
  full rank histogram (how often each method lands at each rank position).
* Omnibus: Friedman chi-square, its Iman-Davenport F correction, and Kendall's W
  (rank agreement across blocks; W near 0 means the ordering is inconsistent).
* Post-hoc: Nemenyi critical difference (CD diagram), and pairwise two-sided
  Wilcoxon signed-rank tests on the block scores with Holm correction, which
  Benavoli et al. recommend over mean-rank post-hoc tests.
* Polyp is excluded from the main analysis: segmentation has no MSP, Mahalanobis,
  ReAct or ViM, and none of the softmax-based baselines, so its blocks are
  incomplete.  ``detector_ranking(include_polyp=True)`` ranks the five detectors
  that do exist there.

Selection never uses evaluation labels: the detector is chosen by a leave-one-family-out
over the synthetic calibration families.

Outputs go to figures/ranking_*.csv and figures/ranking_cd_*.pdf.
"""
import itertools
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import f as f_dist
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon
from sklearn.linear_model import LinearRegression

from experiments.accuracy_prediction import _atc_threshold, atc_predictions
from experiments.ablations import (
    _loso_from_perfold,
    _perfold_dr,
    clip_predicted_gap,
    ind_acc_of,
    _perfold_stat,
    _softmax_stat_predictions,
    label_free_baselines,
    mde_predictions,
)
from utils import DSD_PRINT_LUT, DSDS, FEATURE_COLUMN_ALIAS, load_data

FIGDIR = "figures"
CLASSIFICATION = ["CCT", "OfficeHome", "Office31", "NICO", "Camelyon17", "IWildCam", "ImageNet", "PACS", "DomainNet"]
# Temporary exclusion for previews on a partially synced data folder, e.g.
#   UAE_EXCLUDE_DATASETS=Camelyon17 python -m experiments.ranking_analysis
_EXCLUDED = {d for d in os.environ.get("UAE_EXCLUDE_DATASETS", "").split(",") if d}
if _EXCLUDED:
    print(f"[ranking_analysis] PREVIEW: excluding {sorted(_EXCLUDED)}")
    CLASSIFICATION = [d for d in CLASSIFICATION if d not in _EXCLUDED]
CLASSIFIERS = ["resnet", "vit"]
SEGMENTORS = ["deeplabv3plus", "unet", "segformer"]
OURS = "Ours-dr95 (nested sel.)"  # control method for the pairwise tests
UNCALIBRATED = "Ours-dr95 (uncalibrated)"  # same selected detector, raw flag rate without the fitted map
AGGREGATES = {
    "mean": lambda f: float(f["feature"].mean()),
    "dr95": None,  # detection rate at the 0.95 InD quantile, via _perfold_dr
}
# Synthetic shifts are used only for calibration (fitting the linear map, nested detector selection).
# Every evaluation (accuracy estimation and shift detection) uses natural (organic) shift folds only.
SCOPES = ("Organic",)
EXCLUDED_FOLDS = ("train", "ind_val", "ind_test")
# Natural-shift folds that are not evaluated. ImageNet-A is selected adversarially (images kept because a fixed
# ResNet-50 misclassified them): a set of hard examples chosen on model failure, not a covariate shift.
EXCLUDED_NATURAL_FOLDS = ("ImageNet-A",)


def is_natural_eval(rows):
    """Boolean mask: natural (organic) shift folds that are evaluated."""
    keep = (rows["category"] == "Organic") & ~rows["fold"].isin(EXCLUDED_FOLDS + EXCLUDED_NATURAL_FOLDS)
    if "shift_type" in rows.columns:
        keep &= rows["shift_type"] != "ind"
    if "Dataset" in rows.columns and "Model" in rows.columns:  # unrealistic classifiers (utils.EXCLUDED_BLOCKS)
        from utils import EXCLUDED_BLOCKS
        keep &= ~pd.Series(list(zip(rows["Dataset"], rows["Model"])), index=rows.index).isin(EXCLUDED_BLOCKS)
    return keep


def natural_eval_rows(rows):
    """Evaluation targets: natural (organic) shift folds; train / ind_val / ind_test and synthetic folds excluded."""
    return rows[is_natural_eval(rows)]


# ----------------------------------------------------------------------------
# Per-fold tables and per-detector LOSO predictions
# ----------------------------------------------------------------------------
def _perfold_tables(datasets, models, detectors=DSDS):
    """Return {(dataset, model, detector, aggregate): per-fold table}.

    Loads one (dataset, model, detector) feature set at a time to bound memory.
    """
    tables = {}
    for ds, m, det in itertools.product(datasets, models, detectors):
        raw = load_data(ds, det, batch_size=1, samples=1, model=m, shift="")
        if raw is None or raw.empty:
            continue
        col = FEATURE_COLUMN_ALIAS.get(det, det)
        idx = {(ds, m, col): raw[raw["feature_name"] == col]}
        for agg, fn in AGGREGATES.items():
            if fn is None:
                pf = _perfold_dr(idx, ds, m, col, 0.95)
            else:
                pf = _perfold_stat(idx, ds, m, col, fn)
            if pf is not None and not pf.empty:
                tables[(ds, m, det, agg)] = pf[["fold", "shift_type", "category", "stat", "gap", "Accuracy"]]
        del raw, idx
    return tables


def _detector_rows(tables):
    """LOSO predictions for every (dataset, model, detector, aggregate)."""
    rows = []
    for (ds, m, det, agg), pf in tables.items():
        for r in _loso_from_perfold(pf, ds, m, DSD_PRINT_LUT.get(det, det), f"Ours-{agg}"):
            rows.append(r)
    return pd.DataFrame(rows)


def _inner_loso_mae(pf):
    """Mean MAE of leave-one-family-out over the synthetic families in ``pf``."""
    fams = pf["shift_type"].unique()
    errs = []
    for g in fams:
        tr, te = pf[pf["shift_type"] != g], pf[pf["shift_type"] == g]
        if len(tr) < 2 or te.empty:
            continue
        reg = LinearRegression().fit(tr[["stat"]].values, tr["gap"].values)
        errs.append(np.abs(reg.predict(te[["stat"]].values) - te["gap"].values))
    return float(np.concatenate(errs).mean()) if errs else np.inf


# Methods that are computed but not reported. MaNo (Taylor) forces a normalisation outside the published
# specification (the paper's own criterion always selects softmax on our classifiers), so only MaNo as specified is kept.
EXCLUDED_METHODS = ("MaNo (Taylor)",)
# Temperature scaling (fitted on the labeled InD validation fold) for the confidence-based UAE baselines.
USE_TEMPERATURE_SCALING = True


# Detector selection rule (label-free, synthetic calibration shifts only):
#   "r2"   the detector whose linear map explains most of the variance of the accuracy drop over all synthetic folds
#   "lofo" the detector with the lowest leave-one-shift-family-out MAE over the synthetic families (earlier rule)
SELECTION = "r2"


def _fit_r2(pf):
    """R^2 of the linear map statistic -> accuracy drop on the synthetic folds in ``pf``."""
    if len(pf) < 3 or pf["stat"].nunique() < 2:
        return -np.inf
    reg = LinearRegression().fit(pf[["stat"]].values, pf["gap"].values)
    return float(reg.score(pf[["stat"]].values, pf["gap"].values))


def select_detector(pools, rule=None):
    """Pick one detector from {detector: synthetic per-fold table} by the selection rule."""
    rule = SELECTION if rule is None else rule
    if rule == "r2":
        score = {d: _fit_r2(p) for d, p in pools.items()}
        return max(score, key=score.get)
    inner = {d: _inner_loso_mae(p) for d, p in pools.items()}
    return min(inner, key=inner.get)


def detects_synthetic_shift(pf):
    """Validity check for a detection-rate candidate (no organic labels): averaged over the synthetic calibration folds,
    the detector must flag the shifted data MORE often than the in-distribution validation fold (the calibration
    fold; ind_test is never used). A detector that rates corrupted inputs as more in-distribution than clean ones
    (e.g. ViM / Mahalanobis on ImageNet ViT, whose features move towards the class means under noise and low
    contrast) cannot be calibrated on those folds."""
    syn = pf[(pf["category"] == "Synthetic") & (pf["shift_type"] != "ind")]
    iv = pf[pf["fold"] == "ind_val"]
    return iv.empty or syn.empty or float(syn["stat"].mean()) > float(iv["stat"].iloc[0])


def valid_candidates(cands, agg):
    """Apply the validity check to the detection-rate aggregate (the raw-score aggregate is left as is). Falls back to
    all candidates if none pass."""
    if agg != "dr95":
        return cands
    kept = {d: pf for d, pf in cands.items() if detects_synthetic_shift(pf)}
    return kept or cands


def _nested_selection_rows(tables, agg, with_uncalibrated=False):
    """Estimator with the detector chosen on the synthetic calibration shifts (select_detector: highest R^2 of the linear
    map) and the linear map fitted on all of them; evaluated on the natural-shift folds (their labels are never used).
    with_uncalibrated adds the same detector's raw flag rate without the fitted map (calibration ablation only)."""
    rows = []
    keys = sorted({(ds, m) for (ds, m, _d, a) in tables if a == agg})
    for ds, m in keys:
        cands = valid_candidates({d: pf for (ds2, m2, d, a), pf in tables.items() if (ds2, m2, a) == (ds, m, agg)}, agg)
        pools = {d: pf[(pf["category"] == "Synthetic") & (pf["shift_type"] != "ind")] for d, pf in cands.items()}
        ind_acc = ind_acc_of(next(iter(cands.values())))  # InD-val accuracy, same for every detector

        def emit(r, pred, det, st, cat, method=f"Ours-{agg} (nested sel.)"):
            pred = float(clip_predicted_gap(pred, ind_acc))
            rows.append({
                "Dataset": ds, "Model": m, "feature_name": DSD_PRINT_LUT.get(det, det),
                "fold": r["fold"], "shift_type": st, "category": cat,
                "observed_gap": float(r["gap"]), "predicted_gap": float(pred),
                "MAE": abs(float(pred) - float(r["gap"])), "Method": method,
            })

        det = select_detector(pools)
        p, pf = pools[det], cands[det]
        reg = LinearRegression().fit(p[["stat"]].values, p["gap"].values)
        org = pf[(pf["category"] == "Organic") & (~pf["fold"].isin(("train", "ind_val") + EXCLUDED_NATURAL_FOLDS))]
        iv = pf.loc[pf["fold"] == "ind_val", "stat"]
        for _, r in org.iterrows():
            emit(r, reg.predict([[r["stat"]]])[0], det, "Organic", "Organic")
            if with_uncalibrated and agg == "dr95" and len(iv) and ind_acc is not None:
                # Raw flag rate of the same detector, no fitted map: every flag above the in-distribution base rate
                # counts as one lost correct prediction, accuracy = ind_acc * (1 - DR) / (1 - DR_ind_val).
                base = float(iv.iloc[0])
                emit(r, ind_acc * max(float(r["stat"]) - base, 0.0) / max(1.0 - base, 1e-9), det, "Organic", "Organic",
                     method=UNCALIBRATED)
    return pd.DataFrame(rows)


def _reg_atc_rows(datasets, models):
    """ATC soft error rate regressed on the same calibration shifts (equal-resource ATC)."""
    rows = []
    for ds, m in itertools.product(datasets, models):
        raw = load_data(ds, "msp", batch_size=1, samples=1, model=m, shift="")
        if raw is None or raw.empty:
            continue
        iv = raw[raw["fold"] == "ind_val"]
        tau = _atc_threshold(iv["feature"].values, iv["correct_prediction"].values)
        if np.isnan(tau):
            continue
        idx = {(ds, m, "softmax"): raw}
        pf = _perfold_stat(idx, ds, m, "softmax", lambda f, t=tau: float((f["feature"].values < t).mean()))
        if pf is not None:
            rows += _loso_from_perfold(pf, ds, m, "softmax", "Reg-ATC")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Generic ranking statistics
# ----------------------------------------------------------------------------
def block_scores(rows, scope="Organic", block=("Dataset", "Model")):
    """Blocks x methods matrix of mean MAE over the natural-shift folds; only complete blocks are kept."""
    if scope != "Organic":
        raise ValueError("synthetic folds are calibration data only; evaluation scope must be 'Organic'")
    df = natural_eval_rows(rows)
    scores = df.pivot_table(index=list(block), columns="Method", values="MAE", aggfunc="mean")
    # Methods with no data at all (e.g. Entropy / ATC-NE before the GPU recollection) are
    # dropped as columns rather than emptying every block.
    scores = scores.dropna(axis=1, how="all")
    dropped = scores[scores.isna().any(axis=1)].index.tolist()
    if dropped:
        print(f"[block_scores:{scope}] dropping incomplete blocks: {dropped}")
    return scores.dropna()


def rank_matrix(scores):
    """Rank methods within each block (1 = lowest MAE, ties averaged)."""
    return scores.apply(lambda r: pd.Series(rankdata(r.values, method="average"), index=r.index), axis=1)


def rank_summary(ranks):
    k = ranks.shape[1]
    hist = pd.DataFrame(
        {m: [(np.floor(ranks[m]) == p).sum() for p in range(1, k + 1)] for m in ranks.columns},
        index=[f"rank_{p}" for p in range(1, k + 1)],
    ).T
    out = pd.DataFrame({
        "avg_rank": ranks.mean(),
        "median_rank": ranks.median(),
        "std_rank": ranks.std(ddof=1),
        "wins": (ranks == 1).sum(),
        "top3": (ranks <= 3).sum(),
    }).join(hist)
    return out.sort_values("avg_rank")


def friedman_tests(scores):
    """Friedman chi2, Iman-Davenport F, and Kendall's W."""
    N, k = scores.shape
    chi2, p = friedmanchisquare(*[scores[c].values for c in scores.columns])
    ff = (N - 1) * chi2 / (N * (k - 1) - chi2) if N * (k - 1) != chi2 else np.inf
    p_ff = float(f_dist.sf(ff, k - 1, (k - 1) * (N - 1)))
    return {
        "n_blocks": N, "n_methods": k,
        "friedman_chi2": float(chi2), "friedman_p": float(p),
        "iman_davenport_F": float(ff), "iman_davenport_p": p_ff,
        "kendalls_W": float(chi2 / (N * (k - 1))),
    }


def nemenyi_cd(k, N, alpha=0.05):
    q = studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6.0 * N)))


def wilcoxon_holm(scores, alpha=0.05, control=None):
    """Pairwise two-sided Wilcoxon signed-rank on block scores, Holm-corrected.

    ``p_holm`` corrects over all pairs (used for the CD-diagram cliques). If ``control`` is
    given, ``p_holm_control`` corrects only over the k-1 comparisons against that method, the
    design Demsar (2006) recommends for comparing a proposed method with each baseline; it is
    NaN for pairs not involving the control.
    """
    rows = []
    for a, b in itertools.combinations(scores.columns, 2):
        x, y = scores[a].values, scores[b].values
        d = x - y
        p = 1.0 if np.all(d == 0) else float(wilcoxon(x, y, zero_method="wilcox").pvalue)
        rows.append({"method_1": a, "method_2": b, "n_blocks": len(d),
                     "mean_mae_1": x.mean(), "mean_mae_2": y.mean(),
                     "median_diff": float(np.median(d)), "wins_1": int((d < 0).sum()),
                     "wins_2": int((d > 0).sum()), "p_value": p})
    out = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
    m = len(out)
    adj = np.maximum.accumulate([min(1.0, (m - i) * p) for i, p in enumerate(out["p_value"])])
    out["p_holm"] = adj
    out["significant"] = out["p_holm"] < alpha
    out["p_holm_control"] = np.nan
    if control is not None and control in scores.columns:
        mask = (out["method_1"] == control) | (out["method_2"] == control)
        sub = out[mask].sort_values("p_value")
        k = len(sub)
        adj_c = np.maximum.accumulate([min(1.0, (k - i) * p) for i, p in enumerate(sub["p_value"])])
        out.loc[sub.index, "p_holm_control"] = adj_c
    return out


def cd_diagram(avg_ranks, cd, pairwise, title, path):
    """Critical-difference diagram. Bars join methods that Wilcoxon-Holm cannot separate."""
    avg_ranks = avg_ranks.sort_values()
    names, vals = list(avg_ranks.index), avg_ranks.values
    k = len(names)
    sig = {frozenset((r.method_1, r.method_2)) for r in pairwise.itertuples() if r.significant}
    # maximal cliques of consecutive methods with no significant pair inside
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and all(frozenset((names[a], names[j + 1])) not in sig for a in range(i, j + 1)):
            j += 1
        if j > i and not any(c[0] <= i and c[1] >= j for c in cliques):
            cliques.append((i, j))

    half = (k + 1) // 2
    fig, ax = plt.subplots(figsize=(7.5, 1.0 + 0.22 * half))
    lo, hi = 1, k
    ax.set_xlim(lo - 0.5, hi + 0.5)
    ax.set_ylim(-half * 0.45 - 0.3, 2.3)
    ax.axis("off")
    ax.hlines(1, lo, hi, color="black", lw=1)
    for t in range(lo, hi + 1):
        ax.vlines(t, 1, 1.15, color="black", lw=1)
        ax.text(t, 1.35, str(t), ha="center", va="bottom", fontsize=8)
    ax.hlines(1.9, lo, lo + cd, color="black", lw=1.5)
    ax.text(lo + cd / 2, 1.95, f"CD (Nemenyi) = {cd:.2f}", ha="center", va="bottom", fontsize=8)
    for i, (n, v) in enumerate(zip(names, vals)):
        left = i < half
        y = -(i if left else (k - 1 - i)) * 0.45 - 0.3
        xt = lo - 0.3 if left else hi + 0.3
        ax.plot([v, v, xt], [1, y, y], color="0.3", lw=0.8)
        ax.text(xt + (-0.05 if left else 0.05), y, f"{n} ({v:.2f})", ha="right" if left else "left",
                va="center", fontsize=8)
    for c, (i, j) in enumerate(cliques):
        y = 0.75 - 0.12 * c
        ax.hlines(y, vals[i] - 0.03, vals[j] + 0.03, color="black", lw=3)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# Each natural-shift fold is its own shift family, so the fine block is (dataset, model, fold).
FINE_BLOCK = ("Dataset", "Model", "fold")


def analyse(rows, label, scopes=SCOPES, alpha=0.05, block=("Dataset", "Model"), control=None):
    """Run the full ranking analysis on a long-format row table; write CSVs and CD diagrams.

    ``block=FINE_BLOCK`` treats each (dataset, model, natural-shift fold) as a block. It gives the
    Wilcoxon tests more power but the blocks within one dataset are not independent, so report it
    as a sensitivity analysis next to the (Dataset, Model) design.
    """
    os.makedirs(FIGDIR, exist_ok=True)
    if tuple(block) == FINE_BLOCK:
        label = f"{label}_fine"
    summaries, omnibus = [], []
    for scope in scopes:
        scores = block_scores(rows, scope, block)
        if scores.shape[0] < 2 or scores.shape[1] < 3:
            print(f"[{label}/{scope}] too few complete blocks ({scores.shape[0]})")
            continue
        ranks = rank_matrix(scores)
        summ = rank_summary(ranks)
        summ.insert(0, "mean_MAE", scores.mean()[summ.index])
        fr = friedman_tests(scores)
        cd = nemenyi_cd(scores.shape[1], scores.shape[0], alpha)
        fr.update({"analysis": label, "scope": scope, "nemenyi_CD": cd})
        pw = wilcoxon_holm(scores, alpha, control=control)

        tag = f"{label}_{scope.lower()}"
        scores.round(4).to_csv(f"{FIGDIR}/ranking_{tag}_block_scores.csv")
        ranks.to_csv(f"{FIGDIR}/ranking_{tag}_ranks.csv")
        pw.to_csv(f"{FIGDIR}/ranking_{tag}_wilcoxon_holm.csv", index=False)
        cd_diagram(summ["avg_rank"], cd, pw,
                   f"{label} ({scope}; {scores.shape[0]} blocks, Friedman p={fr['friedman_p']:.2g}, "
                   f"W={fr['kendalls_W']:.2f})",
                   f"{FIGDIR}/ranking_cd_{tag}.pdf")
        summ.insert(0, "scope", scope)
        summaries.append(summ)
        omnibus.append(fr)

        print(f"\n=== {label} | {scope} | blocks={scores.shape[0]} methods={scores.shape[1]} ===")
        print(summ.drop(columns=["scope"]).round(3).to_string())
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in fr.items()})
        print(pw[pw["significant"]][["method_1", "method_2", "median_diff", "p_holm"]].round(4).to_string())

    if summaries:
        pd.concat(summaries).round(4).to_csv(f"{FIGDIR}/ranking_{label}_summary.csv")
        pd.DataFrame(omnibus).to_csv(f"{FIGDIR}/ranking_{label}_omnibus.csv", index=False)
    return summaries, omnibus


# ----------------------------------------------------------------------------
# Entry points
# ----------------------------------------------------------------------------
def detector_ranking(tables=None, include_polyp=False):
    """A. Rank the detectors against each other, per aggregate statistic."""
    if tables is None:
        tables = _perfold_tables(CLASSIFICATION, CLASSIFIERS)
    det_rows = _detector_rows(tables)
    for agg in AGGREGATES:
        sub = det_rows[det_rows["Method"] == f"Ours-{agg}"].copy()
        sub["Method"] = sub["feature_name"]
        analyse(sub, f"detectors_{agg}")
        analyse(sub, f"detectors_{agg}", block=FINE_BLOCK)
    if include_polyp:
        pt = _perfold_tables(["Polyp"], SEGMENTORS)
        prow = _detector_rows(pt)
        for agg in AGGREGATES:
            sub = prow[prow["Method"] == f"Ours-{agg}"].copy()
            sub["Method"] = sub["feature_name"]
            analyse(sub, f"detectors_{agg}_polyp")
    return det_rows


def method_ranking(tables=None):
    """B. Rank the estimator (nested detector selection) against the UAE baselines."""
    if tables is None:
        tables = _perfold_tables(CLASSIFICATION, CLASSIFIERS)
    frames = [_nested_selection_rows(tables, agg) for agg in AGGREGATES]
    frames.append(atc_predictions(1))
    frames.append(label_free_baselines(1, datasets=CLASSIFICATION))
    frames.append(_reg_atc_rows(CLASSIFICATION, CLASSIFIERS))
    frames.append(mde_predictions(1, CLASSIFICATION))
    nn_path = f"{FIGDIR}/softmax_stats.csv"
    if os.path.exists(nn_path):
        # NuclearNorm, LabelShiftL1 (the old "COT"), and real COT / COT (native) once
        # collect_softmax_stats.py has been rerun on the GPU machine.
        frames.append(_softmax_stat_predictions(nn_path))
    rows = pd.concat([f for f in frames if f is not None and not f.empty], ignore_index=True)
    if USE_TEMPERATURE_SCALING:
        # ATC, AC, DoC and COT are specified on temperature-scaled confidences; ts_baselines recomputes them (and COTT)
        # from the stored logits with a temperature fitted on the labeled InD validation fold.
        from experiments import ts_baselines
        if not os.path.exists(ts_baselines.STATS):
            ts_baselines.collect()
        rows = pd.concat([rows[~rows["Method"].isin(ts_baselines.METHODS + ts_baselines.NEW_METHODS)], ts_baselines.rows()],
                         ignore_index=True)
    rows = rows[rows["Dataset"].isin(CLASSIFICATION) & ~rows["Method"].isin(EXCLUDED_METHODS)]
    analyse(rows, "methods", control=OURS)
    analyse(rows, "methods", block=FINE_BLOCK, control=OURS)
    return rows


def run_ranking_analysis(include_polyp=True):
    tables = _perfold_tables(CLASSIFICATION, CLASSIFIERS)
    det_rows = detector_ranking(tables, include_polyp=include_polyp)
    method_rows = method_ranking(tables)
    # Only the natural-shift evaluation rows are kept; LOSO predictions on synthetic folds are not evaluated.
    det_rows, method_rows = natural_eval_rows(det_rows), natural_eval_rows(method_rows)
    det_rows.to_csv(f"{FIGDIR}/ranking_detector_rows.csv", index=False)
    method_rows.to_csv(f"{FIGDIR}/ranking_method_rows.csv", index=False)
    return det_rows, method_rows


if __name__ == "__main__":
    matplotlib.use("Agg")
    run_ranking_analysis()
