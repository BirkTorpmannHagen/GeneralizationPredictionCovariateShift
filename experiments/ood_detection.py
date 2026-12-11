"""
UAE statistics as OOD detectors.

Reverse direction of the paper's main experiment: every statistic, from the OOD-detection literature and from the UAE
literature, is scored as a detector of inputs that the classifier cannot be expected to handle. The OOD set is the
in-distribution test fold under maximum-intensity additive noise (TARGET_FOLD); the in-distribution set is the clean
test fold. (This is still a corruption of in-distribution images; a pure-noise or semantic OOD set would be the
stricter test.)

  per sample   AUROC of the per-sample score, each clean test input against each noised input. Defined for every OOD
               detector and for the UAE methods that score single inputs: AC / DoC (temperature-scaled max softmax),
               ATC-MC and ATC-NE (their thresholded verdict, i.e. a binary score), MaNo (row term).
  per batch    AUROC of the batch statistic, batches of n clean inputs against batches of n noised inputs, n in
               BATCH_SIZES, all statistics on the SAME batches. An OOD detector contributes its mean score; a UAE
               method its own statistic, computed exactly as in the accuracy-estimation experiments (temperature
               scaling for AC, DoC, ATC, COT, COTT).

No statistic is merged with another on the grounds that they share a signal: MSP and AC, entropy and ATC-NE, energy and
MDE are separate rows. The only merged pair is AC / DoC, because DoC is AC plus a constant and therefore ranks every
input and batch identically.

Direction: every statistic starts from its a-priori orientation (higher = more OOD). With DIRECTION = "calibrated" the
sign is then set per block from the maximum-intensity folds of the other synthetic shift families (never the target's
family, never the evaluation data), mirroring how the accuracy estimators are calibrated on synthetic shifts.

Outputs: figures/ood_detection_rows.csv, figures/ood_detection_similarity.csv, and via tables() / figure() the paper
assets tables/tab_ood_ranking.tex, figures/ood_detection.pdf.
"""
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.ablations import HIGHER_IS_OOD
from experiments.accuracy_prediction import _atc_threshold
from experiments.ranking_analysis import CLASSIFICATION, CLASSIFIERS, rank_matrix
from utils import DSDS, DSD_PRINT_LUT, FEATURE_COLUMN_ALIAS, is_excluded_block, load_data

FIG = "figures"
PAPER = "OODDetectorsAreUAE"
SOFTMAX_DIR = "data/softmax"
FEATURE_DIR = "data/features"
# SOURCE selects the out-of-distribution set:
#   "semantic"  random-noise images (no object of any class), collected separately with the in-distribution folds
#               (data/softmax_semantic, data/features_semantic, and the stored scores of the nine detectors in
#               data/<model>/semantic_ood). Without the stored scores, a fallback recomputes what the dumps allow.
#   "noise"     maximum-intensity additive noise applied to the in-distribution test images, stored detector scores.
SOURCE = "semantic"
SEM_SOFTMAX_DIR, SEM_FEATURE_DIR = "data/softmax_semantic", "data/features_semantic"
SEM_SCORE_DIR = "data/{model}/semantic_ood"   # stored per-sample detector scores: <dataset>_<detector>.csv
TARGET_FOLD = "RandomNoise" if SOURCE == "semantic" else "noise_0.5"
OUT = "ood_semantic" if SOURCE == "semantic" else "ood_detection"   # prefix of the result files in figures/
# synthetic families whose maximum-intensity fold sets the direction of each statistic (None: all but CALIB_EXCLUDE)
CALIB_FAMILIES = ("multnoise",) if SOURCE == "semantic" else None
BATCH_SIZES = (10, 25, 100)
SIM_N = 10                         # batch size of the main table, the markers and the agreement matrix
N_NEG, N_POS = 200, 200
SEED = 0
B = ["Dataset", "Model"]
CALIB_EXCLUDE = () if SOURCE == "semantic" else ("noise",)         # synthetic families never used to calibrate the direction (the target's family)
DIRECTION = "calibrated"           # "apriori" | "calibrated" | "folded" (see oriented())
N_CALIB = 100                      # batches per side and calibration fold
LEVELS = [f"batch{n}" for n in BATCH_SIZES]   # per-sample AUROCs are still computed (level "sample") but not reported

UAE_NAMES = ["AC / DoC", "ATC-MC", "ATC-NE", "COT", "COTT", "NuclearNorm", "MaNo", "Dispersion", "MDE", "LabelShiftL1"]
TEX = {"NuclearNorm": "Nuclear Norm", "LabelShiftL1": "Label-marginal $L_1$", "UniformCE": "Uniform-CE"}
# statistics of the whole prediction (or feature) matrix of a batch; all others are per-sample averages or, for MaNo
# and MDE, nonlinear functions of per-sample averages (grouping of tab_ood_ranking)
BATCH_LEVEL = ("NuclearNorm", "COT", "COTT", "Dispersion", "LabelShiftL1")


MAIN_FOLDS = ["ind_val", "ind_test", TARGET_FOLD]


def _dirs(fold):
    sem = SOURCE == "semantic" and fold in MAIN_FOLDS
    return (SEM_SOFTMAX_DIR, SEM_FEATURE_DIR) if sem else (SOFTMAX_DIR, FEATURE_DIR)


def _load_fold(ds, model, fold):
    sd, fd = _dirs(fold)
    from experiments.calibration_base import load_npz
    z = load_npz(os.path.join(sd, model, ds, fold + ".npz"), ds, fold)
    hp = os.path.join(fd, model, ds, fold + ".npz")
    return {"P": z["p"].astype(np.float64), "y": z["y"], "idx": z["idx"].astype(int), "Z": z["z"].astype(np.float64),
            "H": load_npz(hp, ds, fold)["h"].astype(np.float64) if os.path.exists(hp) else None}


def calibration_folds(ds, model):
    """Maximum-intensity fold of every synthetic shift family other than the target's."""
    best = {}
    for fn in os.listdir(os.path.join(SOFTMAX_DIR, model, ds)):
        fam, _, lvl = fn[:-4].rpartition("_")
        try:
            lvl = float(lvl)
        except ValueError:
            continue
        if fam and fam not in CALIB_EXCLUDE and (CALIB_FAMILIES is None or fam in CALIB_FAMILIES) and lvl > best.get(fam, (-1, None))[0]:
            best[fam] = (lvl, fn[:-4])
    return sorted(v[1] for v in best.values())


def _semantic_detectors(sm, S, folds):
    """Per-sample OOD scores recomputed from the dumps, oriented higher = OOD (see SOURCE)."""
    from scipy.spatial.distance import cdist
    ref = sm["ind_val"]["H"]
    if ref is not None:
        mu = ref.mean(0)
        prec = np.linalg.pinv(np.cov(ref - mu, rowvar=False))
    for f in folds:
        Z, P, H = sm[f]["Z"], sm[f]["P"], sm[f]["H"]
        lse = Z.max(1) + np.log(np.exp(Z - Z.max(1, keepdims=True)).sum(1))
        logp = Z - lse[:, None]
        S[f]["MSP"] = -P.max(1)
        S[f]["Entropy"] = -(np.exp(logp) * logp).sum(1)
        S[f]["Energy"] = -lse
        S[f]["UniformCE"] = logp.sum(1)            # stored score is -sum log p with lower = OOD
        if ref is not None and H is not None:
            D = cdist(H, ref)
            S[f]["kNN"] = np.sort(D, axis=1)[:, 1] if f == "ind_val" else D.min(1)   # leave-one-out on the reference fold
            c = H - mu
            S[f]["Mahalanobis"] = np.einsum("bi,ij,bj->b", c, prec, c)


def run_block(block):
    warnings.filterwarnings("ignore")
    from uae_stats import (cot_costs, cott_threshold, dispersion, fit_temperature, mano, mano_phi, nuclear_norm,
                           softmax_t)
    ds, model = block
    main = MAIN_FOLDS
    if not os.path.isdir(os.path.join(SOFTMAX_DIR, model, ds)):   # not a block of the accuracy-estimation benchmark
        return [], [], []
    if not all(os.path.exists(os.path.join(_dirs(f)[0], model, ds, f + ".npz")) for f in main):
        return [], [], []
    calib = calibration_folds(ds, model)
    folds = main + calib
    sm = {f: _load_fold(ds, model, f) for f in folds}

    # ---- OOD detectors: stored per-sample scores, aligned by sample index, oriented higher = OOD ----
    S = {f: {} for f in folds}
    stored = SOURCE == "semantic" and os.path.isdir(SEM_SCORE_DIR.format(model=model))
    if SOURCE == "semantic" and not stored:
        _semantic_detectors(sm, S, folds)          # fallback: recompute what the dumps allow
    for det in (DSDS if stored else []):           # stored scores of all nine detectors, aligned by sample index
        path = os.path.join(SEM_SCORE_DIR.format(model=model), f"{ds}_{det}.csv")
        raw = load_data(ds, det, batch_size=1, samples=1, model=model, shift="") if calib else None
        if not os.path.exists(path) or (calib and (raw is None or raw.empty)):
            continue
        col = FEATURE_COLUMN_ALIAS.get(det, det)
        sign = 1.0 if HIGHER_IS_OOD[col] else -1.0
        sem = pd.read_csv(path, usecols=["fold", "feature", "idx"])
        for f in folds:
            src = sem if f in main else raw[raw["feature_name"] == col]
            g = src[src["fold"] == f].drop_duplicates("idx").set_index("idx")["feature"].astype(float)
            S[f][DSD_PRINT_LUT.get(det, det)] = sign * g.reindex(sm[f]["idx"]).to_numpy()
    for det in ([] if SOURCE == "semantic" else DSDS):
        raw = load_data(ds, det, batch_size=1, samples=1, model=model, shift="")
        if raw is None or raw.empty:
            continue
        col = FEATURE_COLUMN_ALIAS.get(det, det)
        raw = raw[(raw["feature_name"] == col) & raw["fold"].isin(folds)]
        sign = 1.0 if HIGHER_IS_OOD[col] else -1.0
        for f in folds:
            g = raw[raw["fold"] == f].drop_duplicates("idx").set_index("idx")["feature"].astype(float)
            S[f][DSD_PRINT_LUT.get(det, det)] = sign * g.reindex(sm[f]["idx"]).to_numpy()
    detectors = list(S["ind_test"])

    # ---- UAE methods: temperature scaling and thresholds from the labelled in-distribution validation fold ----
    yv = sm["ind_val"]["y"].astype(int)
    T = fit_temperature(sm["ind_val"]["Z"], yv)
    Pt = {f: softmax_t(sm[f]["Z"], T) for f in folds}
    neg_ent = lambda P: (P * np.log(np.clip(P, 1e-12, None))).sum(1)
    K = Pt["ind_val"].shape[1]
    cv = Pt["ind_val"].argmax(1) == yv
    pi = np.bincount(yv, minlength=K).astype(float)
    pi /= pi.sum()
    ref = sm["ind_val"]["P"].mean(0)
    tau_mc = _atc_threshold(Pt["ind_val"].max(1), cv)
    tau_ne = _atc_threshold(neg_ent(Pt["ind_val"]), cv)
    t_cott = cott_threshold(Pt["ind_val"], yv, pi, np.random.default_rng(SEED))
    mano_mode = "taylor" if mano_phi(sm["ind_val"]["Z"]) <= 5.0 else "softmax"
    has_h = all(sm[f]["H"] is not None for f in main)

    def mano_rows(Z):
        v = np.exp(Z - Z.max(1, keepdims=True)) if mano_mode == "softmax" else 1.0 + Z + 0.5 * Z ** 2
        Q = v / v.sum(1, keepdims=True)
        return (Q ** 4).sum(1)
    for f in folds:  # per-sample scores of the UAE methods that score single inputs
        S[f]["AC / DoC"] = -Pt[f].max(1)
        S[f]["ATC-MC"] = (Pt[f].max(1) < tau_mc).astype(float)
        S[f]["ATC-NE"] = (neg_ent(Pt[f]) < tau_ne).astype(float)
        S[f]["MaNo"] = -mano_rows(sm[f]["Z"])
    per_sample = list(S["ind_test"])
    ok = {f: np.all([np.isfinite(S[f][k]) for k in per_sample], axis=0) for f in folds}  # same inputs for every statistic
    for f in folds:
        for k in per_sample:
            S[f][k] = S[f][k][ok[f]]
        Pt[f] = Pt[f][ok[f]]
        for k in ("P", "y", "Z", "H"):
            if sm[f][k] is not None:
                sm[f][k] = sm[f][k][ok[f]]
    rng = np.random.default_rng(SEED)

    def batch_stats(f, I):
        P, Z, H, PT = sm[f]["P"], sm[f]["Z"], sm[f]["H"], Pt[f]
        out = {k: S[f][k][I].mean(1) for k in detectors}                         # mean detector score
        mp, ne = PT.max(1), neg_ent(PT)
        out["AC / DoC"] = -mp[I].mean(1)
        out["ATC-MC"] = (mp[I] < tau_mc).mean(1)
        out["ATC-NE"] = (ne[I] < tau_ne).mean(1)
        costs = [cot_costs(PT[i], pi, rng) for i in I]
        out["COT"] = np.array([c.mean() for c in costs])
        out["COTT"] = np.array([(c >= t_cott).mean() for c in costs])
        out["NuclearNorm"] = -np.array([nuclear_norm(P[i]) for i in I])
        out["MaNo"] = -np.array([mano(Z[i]) for i in I])
        out["LabelShiftL1"] = np.array([np.abs(P[i].mean(0) - ref).sum() for i in I])
        e = -(Z.max(1) + np.log(np.exp(Z - Z.max(1, keepdims=True)).sum(1)))    # free energy
        zz = e[I]
        m = zz.max(1, keepdims=True)
        out["MDE"] = -((m[:, 0] + np.log(np.exp(zz - m).sum(1))) - np.log(I.shape[1]) - zz.mean(1))
        if has_h and H is not None:
            yh = P.argmax(1)
            out["Dispersion"] = -np.array([dispersion(H[i], yh[i], K=K) for i in I])
        return out

    rows, sims = [], []
    base = {"Dataset": ds, "Model": model, "temperature": T,
            "acc_ind": float((sm["ind_test"]["P"].argmax(1) == sm["ind_test"]["y"]).mean()),
            "acc_ood": float((sm[TARGET_FOLD]["P"].argmax(1) == sm[TARGET_FOLD]["y"]).mean())}
    auc = lambda neg, pos: roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos])
    for k in per_sample:
        rows.append({**base, "level": "sample", "Statistic": k, "AUROC": auc(S["ind_test"][k], S[TARGET_FOLD][k])})
    for n in BATCH_SIZES:
        draw = lambda f, nb: np.stack([rng.choice(len(sm[f]["P"]), size=n, replace=len(sm[f]["P"]) < n) for _ in range(nb)])
        neg, pos = batch_stats("ind_test", draw("ind_test", N_NEG)), batch_stats(TARGET_FOLD, draw(TARGET_FOLD, N_POS))
        for k in neg:
            rows.append({**base, "level": f"batch{n}", "Statistic": k, "AUROC": auc(neg[k], pos[k])})
        if n == SIM_N:
            C = pd.DataFrame({k: np.r_[neg[k], pos[k]] for k in neg}).corr(method="spearman")
            sims += [{"Dataset": ds, "Model": model, "a": a, "b": b, "rho": C.loc[a, b]} for a in C.index for b in C.columns]
    # ---- direction calibration: every statistic on the other synthetic shift families, against validation batches ----
    rng = np.random.default_rng(SEED + 1)   # used by batch_stats (closure); the draws above are unaffected
    dirs = []
    draw = lambda f: np.stack([rng.choice(len(sm[f]["P"]), size=SIM_N, replace=len(sm[f]["P"]) < SIM_N) for _ in range(N_CALIB)])
    neg = batch_stats("ind_val", draw("ind_val"))
    for f in calib:
        if len(sm[f]["P"]) < 2:
            continue
        pos = batch_stats(f, draw(f))
        dirs += [{"Dataset": ds, "Model": model, "calib_fold": f, "Statistic": k, "AUROC": auc(neg[k], pos[k])}
                 for k in neg if k in pos]
    return rows, sims, dirs


def run(n_procs=6):
    import multiprocessing as mp
    blocks = [(ds, m) for ds in CLASSIFICATION for m in CLASSIFIERS if not is_excluded_block(ds, m)]
    blocks.sort(key=lambda b: b[0] not in ("ImageNet", "DomainNet"))
    rows, sims, dirs = [], [], []
    with mp.get_context("spawn").Pool(n_procs, maxtasksperchild=1) as pool:
        for r, s, d in pool.imap_unordered(run_block, blocks):
            rows += r
            sims += s
            dirs += d
            if r:
                print(f"[ood_detection] {r[0]['Dataset']}/{r[0]['Model']}: {len(r)} AUROCs", flush=True)
    rows, sims = pd.DataFrame(rows), pd.DataFrame(sims)
    rows.to_csv(f"{FIG}/{OUT}_rows.csv", index=False)
    sims.to_csv(f"{FIG}/{OUT}_similarity.csv", index=False)
    pd.DataFrame(dirs).to_csv(f"{FIG}/{OUT}_direction.csv", index=False)
    return rows, sims


# ----------------------------------------------------------------------------
# Summary, tables, figure
# ----------------------------------------------------------------------------
def family(name):
    return "UAE" if name in UAE_NAMES else "OOD"


def directions(exclude=()):
    """Per block and statistic: +1 if the a-priori direction is confirmed on the calibration shifts (mean AUROC over
    the calibration folds >= 0.5), -1 otherwise. exclude: further families to leave out."""
    d = pd.read_csv(f"{FIG}/{OUT}_direction.csv")
    d = d[~d["calib_fold"].str.rpartition("_")[0].isin(exclude)]
    m = d.groupby(B + ["Statistic"])["AUROC"].mean()
    return np.where(m >= 0.5, 1.0, -1.0) * pd.Series(1.0, index=m.index)


def oriented(rows, mode="calibrated", exclude=()):
    """AUROCs with the direction of each statistic set per block: 'apriori' (as is), 'calibrated' (from the other
    synthetic shift families) or 'folded' (max(a, 1 - a): oracle, uses the evaluation labels)."""
    r = rows.copy()
    if mode == "folded":
        r["AUROC"] = np.maximum(r["AUROC"], 1 - r["AUROC"])
    elif mode == "calibrated":
        sgn = directions(exclude).rename("sgn").reset_index()
        r = r.merge(sgn, on=B + ["Statistic"], how="left")
        r["AUROC"] = np.where(r["sgn"].fillna(1.0) > 0, r["AUROC"], 1 - r["AUROC"])
        r = r.drop(columns="sgn")
    return r


def summary(rows=None):
    """Per statistic and level: mean AUROC over blocks, average rank (1 = highest AUROC, among the statistics defined
    at that level), and the number of blocks with AUROC < 0.5 (the a-priori direction was wrong there)."""
    rows = oriented(pd.read_csv(f"{FIG}/{OUT}_rows.csv"), DIRECTION) if rows is None else rows
    out = {}
    for lv in LEVELS:
        sc = rows[rows["level"] == lv].pivot_table(index=B, columns="Statistic", values="AUROC")
        sc = sc[[c for c in sc.columns if sc[c].notna().all()]]
        rk = rank_matrix(-sc)
        out[lv] = pd.DataFrame({"auroc": sc.mean(), "rank": rk.mean(), "below_half": (sc < 0.5).sum(), "worst": sc.min()})
    return out, rows


def versus_best_detector(rows, lv):
    """Every UAE statistic against the OOD detector of highest mean AUROC at this level: two-sided Wilcoxon
    signed-rank test over the blocks. (The hierarchical Bayesian test used for accuracy estimation is not used here:
    AUROCs are bimodal across blocks, close to 1 where a statistic points the right way and close to 0 where it does
    not, and a heavy-tailed model of the block differences treats the failing blocks as outliers.)
    Returns (reference detector, DataFrame with mean difference, blocks won, p)."""
    from scipy.stats import wilcoxon
    sc = rows[rows["level"] == lv].pivot_table(index=B, columns="Statistic", values="AUROC")
    sc = sc[[c for c in sc.columns if sc[c].notna().all()]]
    det = [c for c in sc.columns if family(c) == "OOD"]
    ref = sc[det].mean().idxmax()
    out = {}
    for m in [c for c in sc.columns if family(c) == "UAE"]:
        d = sc[m] - sc[ref]
        p = wilcoxon(d).pvalue if (d.abs() > 1e-12).any() else 1.0
        out[m] = {"diff": float(d.mean()), "better_blocks": int((d > 1e-12).sum()), "worse_blocks": int((d < -1e-12).sum()),
                  "p": float(p), "p_better": float(p < 0.05 and d.mean() > 0), "p_worse": float(p < 0.05 and d.mean() < 0)}
    return ref, pd.DataFrame(out).T


TARGET_TEXT = ("random-noise images, which contain no object of any class" if SOURCE == "semantic"
               else "the same inputs under maximum-intensity additive noise")
DIRECTION_TEXT = ("The direction of each statistic is set per block on a held-out shift (multiplicative noise at maximum intensity), "
                  "without access to the random-noise images." if SOURCE == "semantic" else
                  "The direction of each statistic is set per block on the other synthetic shift families, at maximum "
                  "intensity, without access to the noise shift.")


def tables():
    S, rows = summary()
    n_blocks = rows.groupby(B).ngroups
    lb = f"batch{SIM_N}"
    ref, marks = versus_best_detector(rows, lb)

    def mark(m):
        if m not in marks.index:
            return ""
        if marks.loc[m, "p_better"] >= 0.5:
            return r"$^\dagger$"
        return "" if marks.loc[m, "p_worse"] >= 0.5 else "$^*$"

    def cell(lv, col, m, fmt, with_mark=False):
        t = S[lv]
        v = t.loc[m, col]
        best = t[col].max() if col == "auroc" else t[col].min()
        s = fmt.format(v)
        s = rf"\textbf{{{s}}}" if np.isclose(v, best) else s
        return s + (mark(m) if with_mark else "")
    order = S[lb].sort_values("rank").index
    batch = [m for m in order if m in BATCH_LEVEL]
    per_sample = [m for m in order if m not in BATCH_LEVEL]
    origin = lambda m: r"\gls{ood}" if family(m) == "OOD" else r"\gls{uae}"
    row = lambda m: (f"{TEX.get(m, m)} & {origin(m)} & {cell(lb, 'rank', m, '{:.2f}')} & "
                     f"{cell(lb, 'auroc', m, '{:.3f}')}" + r" \\")
    body = rf"""\begin{{table}}[t]
\centering
\caption{{Per-sample (top) and batch-level statistics (bottom) as detectors of out-of-distribution inputs:
batches of in-distribution test inputs against batches of {TARGET_TEXT}, with
every statistic computed on the same batches. Origin: the field a method stems from. A \gls{{uae}} method contributes its
own statistic, an \gls{{ood}} detector its mean score; MaNo and MDE are nonlinear functions of per-sample averages.
{DIRECTION_TEXT} Average rank (1 = highest AUROC) and AUROC for batches of {SIM_N} inputs over the {n_blocks}
dataset--architecture blocks.}}
\label{{tab:ood_ranking}}
\footnotesize\renewcommand{{\arraystretch}}{{0.9}}
\begin{{tabular}}{{llcc}}
\toprule
Statistic & Origin & Avg. rank $\downarrow$ & AUROC $\uparrow$ \\
\midrule
{chr(10).join(row(m) for m in per_sample)}
\midrule
{chr(10).join(row(m) for m in batch)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    with open(f"{PAPER}/tables/tab_ood_ranking.tex", "w") as f:
        f.write(body)
    return S, {lb: ref}, {lb: marks}


def similarity():
    s = pd.read_csv(f"{FIG}/{OUT}_similarity.csv")
    if DIRECTION == "calibrated":   # agreement between the statistics as oriented in the table
        sg = directions().rename("sg").reset_index()
        for c in ("a", "b"):
            s = s.merge(sg.rename(columns={"Statistic": c, "sg": "sg_" + c}), on=B + [c], how="left")
        s["rho"] = s["rho"] * s["sg_a"].fillna(1.0) * s["sg_b"].fillna(1.0)
    return s.groupby(["a", "b"])["rho"].mean().unstack()


def figure(name="ood_detection"):
    import matplotlib.pyplot as plt
    from experiments.paper_figures import _save
    S, _ = summary()
    C = similarity()
    lb = f"batch{SIM_N}"
    order = S[lb].sort_values("auroc", ascending=False).index.tolist()
    col = {"OOD": "#2a78d6", "UAE": "#eb6834"}
    plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 4.0), gridspec_kw={"width_ratios": [1, 1.25]})
    y = np.arange(len(order))[::-1]
    spec = [(f"batch{n}", mk, f"batch of {n}", a) for n, mk, a in zip(BATCH_SIZES, ("o", "s", "^"), (1.0, 0.65, 0.4))]
    for i, k in enumerate(order):
        c = col[family(k)]
        v = [S[lv].loc[k, "auroc"] for lv, *_ in spec if k in S[lv].index]
        ax.plot([min(v), max(v)], [y[i], y[i]], color=c, lw=1, alpha=0.5, zorder=1)
        for lv, mk, _, a in spec:
            if k in S[lv].index:
                ax.scatter(S[lv].loc[k, "auroc"], y[i], marker=mk, s=16, color=c, alpha=a, lw=0, zorder=2)
    ax.axvline(0.5, color="#9a9890", lw=0.8, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels([TEX.get(k, k).replace("$L_1$", "L1") for k in order])
    for lab, k in zip(ax.get_yticklabels(), order):
        lab.set_color(col[family(k)])
    ax.set_xlabel("Detection AUROC, random-noise images →" if SOURCE == "semantic" else "Detection AUROC, maximum-intensity noise →")
    ax.grid(axis="x", color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    h = [plt.Line2D([], [], marker=mk, ls="", color="#52514d", alpha=a, markersize=4, label=lab) for _, mk, lab, a in spec]
    h += [plt.Line2D([], [], marker="o", ls="", color=c, markersize=4, label=f"{f} {'detector' if f == 'OOD' else 'statistic'}")
          for f, c in col.items()]
    ax.legend(handles=h, frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.2, -0.13), ncol=2,
              columnspacing=1.0, handletextpad=0.3)
    ax.set_title("(a) Every statistic as an OOD detector", fontsize=8, loc="left")
    C = C.loc[order, order]
    im = ax2.imshow(C.values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax2.set_xticks(range(len(order)))
    ax2.set_yticks(range(len(order)))
    ax2.set_xticklabels([TEX.get(k, k).replace("$L_1$", "L1") for k in order], rotation=90, fontsize=6)
    ax2.set_yticklabels([TEX.get(k, k).replace("$L_1$", "L1") for k in order], fontsize=6)
    for labs in (ax2.get_xticklabels(), ax2.get_yticklabels()):
        for lab, k in zip(labs, order):
            lab.set_color(col[family(k)])
    for sp in ax2.spines.values():
        sp.set_visible(False)
    fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.02).set_label("Spearman ρ", fontsize=7)
    ax2.set_title(f"(b) Agreement on the same batches (n = {SIM_N})", fontsize=8, loc="left")
    fig.tight_layout()
    _save(fig, name)
    return S, C


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    run()
    S, refs, marks = tables()   # figure() is no longer part of the paper and is not regenerated
    for lv, t in S.items():
        print("\n==", lv)
        print(t.sort_values("rank").round(3).to_string())
    for lv in marks:
        print("\nvs best detector at", lv, "=", refs[lv])
        print(marks[lv].round(3).to_string())
