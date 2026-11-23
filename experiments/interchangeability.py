"""
Are OOD-detector scores and UAE statistics interchangeable?

Every statistic -- the OOD detectors' scores and the statistics that UAE methods are built on -- is scored on the same
task, on the same inputs, on natural (organic) shifts only (synthetic shifts are not used here):

  per sample   AUROC of the per-sample score, each ind_test input against each input of a natural-shift fold.
               Defined for every OOD detector and for the UAE methods whose statistic is a per-sample average:
               AC / DoC / ATC-MC (max softmax), ATC-NE (entropy), MDE (energy), MaNo (row norm of the normalized
               logits). Nuclear Norm, COT, Dispersion and the label-marginal statistic exist only for a batch.
  per batch    AUROC of the batch statistic, batches of n ind_test inputs against batches of n inputs of a
               natural-shift fold, for n in BATCH_SIZES. Every statistic is evaluated on the SAME batches (shared
               sample indices): an OOD detector contributes its mean score, a UAE method its own statistic.

Orientation is a priori for every statistic (ablations.HIGHER_IS_OOD for detectors; for a UAE statistic the direction
its paper states: lower Nuclear Norm / MaNo / Dispersion / MDE / confidence = lower accuracy = shifted).

Similarity: on the shared batches of size SIM_N (ind_test and natural-shift batches of one block pooled), Spearman
correlation between every pair of oriented statistics; averaged over blocks. If two statistics express the same
underlying quantity, they rank the same batches as shifted.

Outputs figures/interchange_rows.csv (AUROCs) and figures/interchange_similarity.csv (pairwise correlations).
"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from experiments.ablations import HIGHER_IS_OOD
from experiments.accuracy_prediction import _atc_threshold, _is_synthetic_shift_type, _parse_shift_type_from_fold
from experiments.label_shift import FEATURE_DIR, SOFTMAX_DIR
from experiments.ranking_analysis import CLASSIFICATION, CLASSIFIERS, EXCLUDED_NATURAL_FOLDS
from utils import DSDS, DSD_PRINT_LUT, FEATURE_COLUMN_ALIAS, load_data

FIG = "figures"
BATCH_SIZES = (10, 25, 100)
SIM_N = 25
N_NEG, N_POS = 200, 100
SEED = 0
PARTS = f"{FIG}/interchange_parts"

# family of each statistic: where it was proposed
UAE_PER_SAMPLE = ["Max softmax (AC, DoC, ATC-MC)", "Entropy (ATC-NE)", "Energy (MDE)", "MaNo", "MaNo (Taylor)"]
UAE_BATCH_ONLY = ["NuclearNorm", "COT", "Dispersion", "LabelShiftL1"]


def _natural_folds(d):
    out = []
    for fn in os.listdir(d):
        f = fn[:-4]
        if not fn.endswith(".npz") or f in ("train", "ind_val", "ind_test") or f in EXCLUDED_NATURAL_FOLDS:
            continue
        st = _parse_shift_type_from_fold(f)
        if st == "ind" or _is_synthetic_shift_type(st):
            continue
        out.append(f)
    return sorted(out)


def _load_fold(ds, model, fold):
    z = np.load(os.path.join(SOFTMAX_DIR, model, ds, fold + ".npz"))
    hp = os.path.join(FEATURE_DIR, model, ds, fold + ".npz")
    return {"P": z["p"].astype(np.float64), "y": z["y"], "idx": z["idx"].astype(int),
            "Z": z["z"].astype(np.float64) if "z" in z.files else None,
            "H": np.load(hp)["h"].astype(np.float64) if os.path.exists(hp) else None}


def _lse(Z):
    m = Z.max(1, keepdims=True)
    return (m + np.log(np.exp(Z - m).sum(1, keepdims=True)))[:, 0]


def _mano_rows(Z, mode, p=4):
    """Per-sample MaNo term: sum_k sigma(z_i)_k^p (the batch score is the p-th root of its mean over samples / K)."""
    v = np.exp(Z - Z.max(1, keepdims=True)) if mode == "softmax" else 1.0 + Z + 0.5 * Z ** 2
    Q = v / v.sum(1, keepdims=True)
    return (Q ** p).sum(1)


def run_block(block):
    """All AUROCs and the similarity matrix of one (dataset, model) block."""
    warnings.filterwarnings("ignore")
    from uae_stats import cot_error, dispersion, mano, mano_phi, nuclear_norm
    ds, model = block
    d = os.path.join(SOFTMAX_DIR, model, ds)
    if not os.path.isdir(d) or not os.path.exists(os.path.join(d, "ind_test.npz")):
        return [], []
    folds = ["ind_val", "ind_test"] + _natural_folds(d)
    sm = {f: _load_fold(ds, model, f) for f in folds}

    # ---- per-sample scores, aligned to the softmax dumps by sample index, oriented so that higher = more OOD ----
    S = {f: {} for f in folds}
    align = {}
    for det in DSDS:
        raw = load_data(ds, det, batch_size=1, samples=1, model=model, shift="")
        if raw is None or raw.empty:
            continue
        col = FEATURE_COLUMN_ALIAS.get(det, det)
        raw = raw[(raw["feature_name"] == col) & raw["fold"].isin(folds)]
        sign = 1.0 if HIGHER_IS_OOD[col] else -1.0
        name = DSD_PRINT_LUT.get(det, det)
        for f in folds:
            g = raw[raw["fold"] == f].drop_duplicates("idx").set_index("idx")["feature"].astype(float)
            S[f][name] = sign * g.reindex(sm[f]["idx"]).to_numpy()
        if det == "msp":  # alignment check: the stored MSP must equal the max softmax of the dump
            a, b = -S["ind_test"][name], sm["ind_test"]["P"].max(1)
            ok = np.isfinite(a)
            align = {"msp_corr": float(np.corrcoef(a[ok], b[ok])[0, 1]), "matched": float(ok.mean())}
    Pv, yv, Zv = sm["ind_val"]["P"], sm["ind_val"]["y"], sm["ind_val"]["Z"]
    has_z = all(sm[f]["Z"] is not None for f in folds)
    has_h = all(sm[f]["H"] is not None for f in folds)
    mano_mode = None
    if has_z:  # MaNo's normalisation rule, decided once on the in-distribution validation logits
        mano_mode = "taylor" if mano_phi(Zv) <= 5.0 else "softmax"
    for f in folds:
        P, Z = sm[f]["P"], sm[f]["Z"]
        S[f]["Max softmax (AC, DoC, ATC-MC)"] = -P.max(1)
        S[f]["Entropy (ATC-NE)"] = -(P * np.log(np.clip(P, 1e-12, None))).sum(1)
        if has_z:
            S[f]["Energy (MDE)"] = -_lse(Z)
            S[f]["MaNo"] = -_mano_rows(Z, mano_mode)
            S[f]["MaNo (Taylor)"] = -_mano_rows(Z, "taylor")
    # keep only inputs for which every per-sample score exists (same inputs for every statistic)
    names = list(S["ind_test"])
    for f in folds:
        ok = np.all([np.isfinite(S[f][k]) for k in names], axis=0)
        for k in names:
            S[f][k] = S[f][k][ok]
        for k in ("P", "y", "Z", "H"):
            if sm[f][k] is not None:
                sm[f][k] = sm[f][k][ok]

    K = Pv.shape[1]
    pi = np.bincount(yv, minlength=K).astype(float)
    pi /= pi.sum()
    ref = Pv.mean(0)
    cv = (Pv.argmax(1) == yv)
    tau_mc = _atc_threshold(Pv.max(1), cv)
    tau_ne = _atc_threshold((Pv * np.log(np.clip(Pv, 1e-12, None))).sum(1), cv)  # negative entropy
    rng = np.random.default_rng(SEED)

    def batch_stats(f, I):
        """{statistic: value oriented higher = shifted} for index sets I [B, n] of fold f."""
        P, Z, H = sm[f]["P"], sm[f]["Z"], sm[f]["H"]
        out = {k: S[f][k][I].mean(1) for k in names if k not in ("MaNo", "MaNo (Taylor)", "Energy (MDE)")}
        mp = P.max(1)
        ne = (P * np.log(np.clip(P, 1e-12, None))).sum(1)
        out["ATC-MC rate"] = (mp[I] < tau_mc).mean(1)
        out["ATC-NE rate"] = (ne[I] < tau_ne).mean(1)
        out["NuclearNorm"] = -np.array([nuclear_norm(P[i]) for i in I])
        out["COT"] = np.array([cot_error(P[i], pi, rng) for i in I])
        out["LabelShiftL1"] = np.array([np.abs(P[i].mean(0) - ref).sum() for i in I])
        if has_z:
            # free energy Z(x) = -logsumexp_k f_k(x); MDE (Peng et al., Eq. 5) = logsumexp_n Z_n - log N - mean_n Z_n,
            # the same definition as ablations.mde_statistic. Higher MDE = higher accuracy, so shifted = lower.
            e = -_lse(Z)
            zz = e[I]
            m = zz.max(1, keepdims=True)
            out["MDE"] = -((m[:, 0] + np.log(np.exp(zz - m).sum(1))) - np.log(I.shape[1]) - zz.mean(1))
            out["Energy (MDE)"] = e[I].mean(1)
            out["MaNo"] = -np.array([mano(Z[i]) for i in I])
            out["MaNo (Taylor)"] = -np.array([mano(Z[i], mode="taylor") for i in I])
        if has_h:
            yh = P.argmax(1)
            out["Dispersion"] = -np.array([dispersion(H[i], yh[i], K=K) for i in I])
        return out

    rows, sims = [], []
    nat = [f for f in folds if f not in ("ind_val", "ind_test")]
    base = {"Dataset": ds, "Model": model, **align}
    for f in nat:  # per sample
        for k in names:
            neg, pos = S["ind_test"][k], S[f][k]
            rows.append({**base, "fold": f, "level": "sample", "n": 1, "Statistic": k,
                         "AUROC": roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos])})
    for n in BATCH_SIZES:  # per batch, shared indices
        def draw(f, B):
            N = len(sm[f]["P"])
            return np.stack([rng.choice(N, size=n, replace=N < n) for _ in range(B)])
        neg = batch_stats("ind_test", draw("ind_test", N_NEG))
        pooled = {k: [v] for k, v in neg.items()}
        for f in nat:
            pos = batch_stats(f, draw(f, N_POS))
            for k in neg:
                rows.append({**base, "fold": f, "level": "batch", "n": n, "Statistic": k,
                             "AUROC": roc_auc_score(np.r_[np.zeros(N_NEG), np.ones(N_POS)], np.r_[neg[k], pos[k]])})
                pooled[k].append(pos[k])
        if n == SIM_N:
            M = pd.DataFrame({k: np.concatenate(v) for k, v in pooled.items()})
            C = M.corr(method="spearman")
            for a in C.index:
                for b in C.columns:
                    sims.append({"Dataset": ds, "Model": model, "a": a, "b": b, "rho": C.loc[a, b]})
    return rows, sims


def _run_one(block):
    import matplotlib
    matplotlib.use("Agg")
    rows, sims = run_block(block)
    os.makedirs(PARTS, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{PARTS}/rows_{block[0]}_{block[1]}.csv", index=False)
    pd.DataFrame(sims).to_csv(f"{PARTS}/sims_{block[0]}_{block[1]}.csv", index=False)
    return block, len(rows)


def run(datasets=CLASSIFICATION, models=CLASSIFIERS, n_procs=6):
    import multiprocessing as mp
    blocks = [(ds, m) for ds in datasets for m in models]
    blocks.sort(key=lambda b: b[0] != "ImageNet")
    with mp.get_context("spawn").Pool(n_procs, maxtasksperchild=1) as pool:
        for b, n in pool.imap_unordered(_run_one, blocks):
            print(f"[interchange] {b[0]}/{b[1]}: {n} rows", flush=True)
    rows = pd.concat([pd.read_csv(f"{PARTS}/rows_{ds}_{m}.csv") for ds, m in blocks
                      if os.path.getsize(f"{PARTS}/rows_{ds}_{m}.csv") > 2], ignore_index=True)
    sims = pd.concat([pd.read_csv(f"{PARTS}/sims_{ds}_{m}.csv") for ds, m in blocks
                      if os.path.getsize(f"{PARTS}/sims_{ds}_{m}.csv") > 2], ignore_index=True)
    rows.to_csv(f"{FIG}/interchange_rows.csv", index=False)
    sims.to_csv(f"{FIG}/interchange_similarity.csv", index=False)
    return rows, sims


# ----------------------------------------------------------------------------
# Summary, table and figure
# ----------------------------------------------------------------------------
# Three per-sample scores are literally shared: the UAE methods average an existing OOD detector's score.
SHARED = {"MSP": "Max softmax (AC, DoC, ATC-MC)", "Entropy": "Entropy (ATC-NE)", "Energy": "Energy (MDE)"}
# computed but not reported (see ranking_analysis.EXCLUDED_METHODS)
NOT_REPORTED = ("MaNo (Taylor)",)
LABEL = {"MSP": "MSP = AC / DoC score", "Entropy": "Entropy = ATC-NE score", "Energy": "Energy = MDE score",
         "UniformCE": "Uniform-CE", "NuclearNorm": "Nuclear Norm", "LabelShiftL1": "Label-marginal L1",
         "ATC-MC rate": "ATC-MC", "ATC-NE rate": "ATC-NE"}
FAMILY = {**{k: "OOD detector" for k in ("kNN", "ViM", "Mahalanobis", "ReAct", "GradNorm", "UniformCE")},
          **{k: "Shared score" for k in SHARED},
          **{k: "UAE statistic" for k in ("ATC-MC rate", "ATC-NE rate", "NuclearNorm", "MaNo", "MaNo (Taylor)", "COT",
                                          "Dispersion", "MDE", "LabelShiftL1")}}
FAM_COLOR = {"OOD detector": "#2a78d6", "Shared score": "#1baf7a", "UAE statistic": "#eb6834"}
# UAE error (natural shifts) of the same statistic: detectors through our detection-rate estimator with that
# detector held fixed, UAE methods as published / evaluated in ranking_analysis.
UAE_ROW = {"ATC-MC rate": "ATC-MC", "ATC-NE rate": "ATC-NE", "NuclearNorm": "NuclearNorm", "MaNo": "MaNo",
           "MaNo (Taylor)": "MaNo (Taylor)", "COT": "COT", "Dispersion": "Dispersion", "MDE": "MDE",
           "LabelShiftL1": "LabelShiftL1"}


def summarise(rows=None):
    """Block-mean AUROC per statistic at every level (mean over the natural folds of a block, then over blocks),
    with the UAE error of the same statistic on the same natural shifts."""
    from experiments.ranking_analysis import natural_eval_rows
    rows = pd.read_csv(f"{FIG}/interchange_rows.csv") if rows is None else rows
    rows = rows[~rows["Statistic"].isin(tuple(SHARED.values()) + NOT_REPORTED)].copy()
    rows["col"] = np.where(rows["level"] == "sample", "sample", "batch" + rows["n"].astype(str))
    blk = rows.groupby(["Dataset", "Model", "Statistic", "col"])["AUROC"].mean()
    t = blk.groupby(["Statistic", "col"]).mean().unstack("col")
    t = t[["sample"] + [f"batch{n}" for n in BATCH_SIZES]]
    t["below_half"] = blk.xs(f"batch{SIM_N}", level="col").lt(0.5).groupby("Statistic").sum()
    d = natural_eval_rows(pd.read_csv(f"{FIG}/ranking_detector_rows.csv"))
    d = d[d["Method"] == "Ours-dr95"].groupby(["Dataset", "Model", "feature_name"])["MAE"].mean() \
        .groupby("feature_name").mean()
    m = natural_eval_rows(pd.read_csv(f"{FIG}/ranking_method_rows.csv"))
    m = m.groupby(["Dataset", "Model", "Method"])["MAE"].mean().groupby("Method").mean()
    t["uae_mae"] = [d.get(k, m.get(UAE_ROW.get(k, ""), np.nan)) for k in t.index]
    t["family"] = [FAMILY[k] for k in t.index]
    t = t.sort_values(f"batch{SIM_N}", ascending=False)
    t.to_csv(f"{FIG}/interchange_summary.csv")
    return t


def similarity(sims=None):
    sims = pd.read_csv(f"{FIG}/interchange_similarity.csv") if sims is None else sims
    drop = tuple(SHARED.values()) + NOT_REPORTED
    sims = sims[~sims["a"].isin(drop) & ~sims["b"].isin(drop)]
    return sims.groupby(["a", "b"])["rho"].mean().unstack()


def figure(name="interchangeability"):
    import matplotlib.pyplot as plt
    from experiments.paper_figures import _save
    t, C = summarise(), similarity()
    plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.9), gridspec_kw={"width_ratios": [1, 1.25]})
    order = t.index.tolist()
    y = np.arange(len(order))[::-1]
    cols = [("sample", "o", "per sample"), ("batch10", "s", "batch of 10"), ("batch25", "D", "batch of 25"),
            ("batch100", "^", "batch of 100")]
    for i, k in enumerate(order):
        c = FAM_COLOR[t.loc[k, "family"]]
        v = t.loc[k, [x[0] for x in cols]].astype(float)
        ax.plot([v.min(), v.max()], [y[i], y[i]], color=c, lw=1, alpha=0.5, zorder=1)
        for (col, mk, _), a in zip(cols, (0.35, 0.55, 0.8, 1.0)):
            if np.isfinite(t.loc[k, col]):
                ax.scatter(t.loc[k, col], y[i], marker=mk, s=16, color=c, alpha=a, lw=0, zorder=2)
    ax.axvline(0.5, color="#9a9890", lw=0.8, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL.get(k, k) for k in order])
    for lab, k in zip(ax.get_yticklabels(), order):
        lab.set_color(FAM_COLOR[t.loc[k, "family"]])
    ax.set_xlabel("Detection AUROC on natural shifts →")
    ax.set_xlim(0.45, 1.0)
    ax.grid(axis="x", color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    h = [plt.Line2D([], [], marker=mk, ls="", color="#52514d", alpha=a, markersize=4, label=lab)
         for (_, mk, lab), a in zip(cols, (0.35, 0.55, 0.8, 1.0))]
    h += [plt.Line2D([], [], marker="o", ls="", color=c, markersize=4, label=f) for f, c in FAM_COLOR.items()]
    ax.legend(handles=h, frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.2, -0.13), ncol=2,
              columnspacing=1.0, handletextpad=0.3)
    ax.set_title("(a) Every statistic as a shift detector", fontsize=8, loc="left")

    C = C.loc[order, order]
    im = ax2.imshow(C.values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax2.set_xticks(range(len(order)))
    ax2.set_yticks(range(len(order)))
    ax2.set_xticklabels([LABEL.get(k, k) for k in order], rotation=90, fontsize=6)
    ax2.set_yticklabels([LABEL.get(k, k) for k in order], fontsize=6)
    for labs in (ax2.get_xticklabels(), ax2.get_yticklabels()):
        for lab, k in zip(labs, order):
            lab.set_color(FAM_COLOR[t.loc[k, "family"]])
    for s in ax2.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.02).set_label("Spearman ρ", fontsize=7)
    ax2.set_title(f"(b) Agreement on the same batches (n = {SIM_N})", fontsize=8, loc="left")
    fig.tight_layout()
    _save(fig, name)
    return t, C


def block_scores(rows=None):
    """Per (Dataset, Model, statistic): detection AUROC at every level and the UAE error of the same statistic,
    both on the natural-shift folds of that block."""
    from experiments.ranking_analysis import natural_eval_rows
    rows = pd.read_csv(f"{FIG}/interchange_rows.csv") if rows is None else rows
    rows = rows[~rows["Statistic"].isin(tuple(SHARED.values()) + NOT_REPORTED)].copy()
    rows["col"] = np.where(rows["level"] == "sample", "sample", "batch" + rows["n"].astype(str))
    a = rows.groupby(["Dataset", "Model", "Statistic", "col"])["AUROC"].mean().unstack("col").reset_index()
    d = natural_eval_rows(pd.read_csv(f"{FIG}/ranking_detector_rows.csv"))
    d = d[d["Method"] == "Ours-dr95"].rename(columns={"feature_name": "Statistic"})
    m = natural_eval_rows(pd.read_csv(f"{FIG}/ranking_method_rows.csv"))
    m = m[m["Method"].isin(UAE_ROW.values())].copy()
    m["Statistic"] = m["Method"].map({v: k for k, v in UAE_ROW.items()})
    u = pd.concat([d, m]).groupby(["Dataset", "Model", "Statistic"], as_index=False)["MAE"].mean()
    return a.merge(u, on=["Dataset", "Model", "Statistic"])


def rank_analysis(levels=("sample", "batch10", "batch25", "batch100")):
    """Does a statistic's rank as a shift detector coincide with its rank as an accuracy estimator?
    Statistics are ranked inside each (Dataset, Model) block (1 = best: highest AUROC / lowest MAE).
    Reported per detection level: Spearman between the mean ranks across statistics, and the within-block Spearman
    between the two rankings with a Wilcoxon signed-rank test that its median is zero. Positive = ranks coincide."""
    from scipy.stats import kendalltau, wilcoxon
    b = block_scores()
    B = ["Dataset", "Model"]
    out, ranks = [], {}
    b["r_uae"] = b.groupby(B)["MAE"].rank()
    for lv in levels:
        x = b.dropna(subset=[lv]).copy()
        x["r_uae"] = x.groupby(B)["MAE"].rank()  # re-rank among the statistics defined at this level
        x["r_det"] = x.groupby(B)[lv].rank(ascending=False)
        mean = x.groupby("Statistic")[["r_det", "r_uae"]].mean()
        ranks[lv] = mean
        rho, p = spearmanr(mean["r_det"], mean["r_uae"])
        w = x.groupby(B).apply(lambda g: spearmanr(g["r_det"], g["r_uae"])[0]).to_numpy()
        out.append({"level": lv, "n_statistics": len(mean), "across_rho": rho, "across_p": p,
                    "across_tau": kendalltau(mean["r_det"], mean["r_uae"])[0],
                    "within_median": float(np.median(w)), "within_pos": int((w > 0).sum()), "n_blocks": len(w),
                    "within_p": float(wilcoxon(w).pvalue)})
    out = pd.DataFrame(out)
    out.to_csv(f"{FIG}/interchange_rank_analysis.csv", index=False)
    return out, ranks


PAPER = "OODDetectorsAreUAE"
ORIGIN_TEX = {"OOD detector": "OOD", "Shared score": "Both", "UAE statistic": "UAE"}


def paper_table():
    """LaTeX table: every statistic as a shift detector (per sample and on shared batches) and as an accuracy
    estimator, with its mean rank in both roles; rank agreement in the caption."""
    t = summarise()
    ra, ranks = rank_analysis()
    r = ranks[f"batch{SIM_N}"]
    cols = ["sample"] + [f"batch{n}" for n in BATCH_SIZES]
    best = {c: t[c].max() for c in cols}
    best_mae = t["uae_mae"].min()

    def cell(v, top):
        if not np.isfinite(v):
            return "--"
        s = f"{v:.3f}"
        return rf"\textbf{{{s}}}" if v == top else s
    lines = []
    for k, x in t.iterrows():
        lines.append(" & ".join([LABEL.get(k, k).replace("=", "$=$"), ORIGIN_TEX[x["family"]]]
                                + [cell(x[c], best[c]) for c in cols]
                                + [f"{r.loc[k, 'r_det']:.1f}", cell(x["uae_mae"], best_mae), f"{r.loc[k, 'r_uae']:.1f}"])
                     + r" \\")
    a = ra.set_index("level").loc[f"batch{SIM_N}"]
    pw = "<0.001" if a["within_p"] < 1e-3 else f"={a['within_p']:.3f}"
    body = rf"""\begin{{table}}[t]
\centering
\caption{{OOD-detector scores and UAE statistics in both roles, on natural shifts.
Detection: AUROC for separating in-distribution test inputs from inputs of a natural shift, per sample where the
statistic has a per-sample score and on batches of 10, 25 and 100 inputs; every statistic is evaluated on the same
batches (an OOD detector through its mean score, a UAE method through its own statistic), with its direction
fixed a priori. UAE: MAE of the same statistic as an accuracy estimator (an OOD detector through our detection-rate
estimator with that detector held fixed). Origin: the literature that proposed the statistic; MSP, entropy and
energy are OOD detectors whose scores AC, DoC, ATC and MDE aggregate. Ranks are mean ranks within the
{int(a['n_blocks'])} dataset--architecture blocks (1 = best; detection rank at batch size {SIM_N}).
Rank agreement between the two roles: Spearman $\rho={a['across_rho']:.2f}$ ($p={a['across_p']:.3f}$) across statistics; within
blocks the median $\rho$ is ${a['within_median']:.2f}$ ({int(a['within_pos'])}/{int(a['n_blocks'])} positive,
Wilcoxon $p{pw}$).}}
\label{{tab:interchangeability}}
\small
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{llccccccc}}
\toprule
 & & \multicolumn{{5}}{{c}}{{Shift detection (AUROC $\uparrow$)}} & \multicolumn{{2}}{{c}}{{UAE}} \\
\cmidrule(lr){{3-7}}\cmidrule(lr){{8-9}}
Statistic & Origin & Per sample & $n{{=}}10$ & $n{{=}}25$ & $n{{=}}100$ & Rank & MAE $\downarrow$ & Rank \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}}}
\end{{table}}
"""
    path = f"{PAPER}/tables/tab_interchangeability.tex"
    with open(path, "w") as f:
        f.write(body)
    print("wrote", path)
    return t, ra, ranks


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    run()
    figure()
    paper_table()
