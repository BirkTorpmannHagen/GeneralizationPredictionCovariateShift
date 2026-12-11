"""
Label-shift stress test for unsupervised accuracy estimators.

Real deployment batches rarely preserve the training label distribution (camera traps record
bursts of one species, disease prevalence differs between sites, streams arrive ordered by
class). This module re-batches every evaluation fold under controlled class mixes and asks how
well each estimator, *calibrated exactly as in the main protocol*, tracks the true accuracy of
each batch.

    python -m experiments.label_shift

Batches (size N_BATCH, N_REP per fold and scheme, drawn with replacement):
  iid        : uniform over the fold (original class mix; control)
  dir1, dir01: class weights ~ Dirichlet(1) / Dirichlet(0.1) over the fold's classes
  k5, k2, k1 : only k randomly chosen classes, equal weight (k1 = single-class batches)
  hard, easy : only the 25% of classes with the lowest / highest in-distribution accuracy
Classes with fewer than MIN_PER_CLASS samples in the fold are not eligible.

Folds: synthetic shifts are calibration data only. Evaluation covers the natural (organic) shift
folds (EVAL_CATEGORIES), each estimated with the map fitted on all synthetic calibration
families. Rows collected before this restriction also contain synthetic (leave-one-family-out)
and in-distribution-test ("InD") folds; label_shift_tests filters those out.

Methods (all regressions are fit on unresampled calibration folds, exactly as in the main
protocol; nothing is re-fit on resampled data):
  Ours (DR) / Ours (mean)  nested detector selection, as in ranking_analysis
  DR:<detector>            each detector held fixed (DR aggregate), for the detector analysis
  ATC-MC, AC, DoC          native forms
  ATC (regressed), MDE     LOSO linear calibration
  NuclearNorm, COT, LabelShiftL1   from data/softmax/<model>/<dataset>/<fold>.npz when present
                           (written by collect_softmax_stats.py on the GPU machine)

Also computes, per detector, the class dependence of its in-distribution scores
(eta^2 = between-class variance / total variance on the InD test split): a score that does not
depend on the class should not react to the class mix.
"""
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from experiments.accuracy_prediction import _atc_threshold, _is_synthetic_shift_type, _parse_shift_type_from_fold
from experiments.ranking_analysis import CLASSIFICATION, CLASSIFIERS, select_detector, valid_candidates
from experiments.ablations import dr_calibration, mde_statistic
from utils import DSD_PRINT_LUT, DSDS, FEATURE_COLUMN_ALIAS, load_data

FIG = "figures"
CACHE = f"{FIG}/perfold_tables.pkl"
from experiments.calibration_base import load_npz
SOFTMAX_DIR = "data/softmax"
FEATURE_DIR = "data/features"
N_BATCH = 100
N_REP = 20
CAP = 2000
MIN_PER_CLASS = 5
SCHEMES = ["iid", "dir1", "dir01", "k5", "k2", "k1", "hard", "easy"]
SCHEME_TEX = {"iid": "Original mix", "dir1": r"Dirichlet $\alpha{=}1$", "dir01": r"Dirichlet $\alpha{=}0.1$",
              "k5": "5 classes", "k2": "2 classes", "k1": "1 class", "hard": "Hardest classes",
              "easy": "Easiest classes"}
SEED = 0
# Clean control (experiments/error_sources.py): with CONTROL on, every estimator is also evaluated on a batch of
# in-distribution inputs with the labels of each natural batch. The control has its own random generators, so the
# natural batches and their rows are the same with and without it. N_BATCH None evaluates whole folds (FOLD_REP times,
# i.e. with FOLD_REP control draws), with every map fitted on whole calibration folds.
CONTROL = False
FOLD_REP = 3
# Fold categories that are evaluated. Synthetic folds are calibration data; "InD" is the in-distribution test split.
EVAL_CATEGORIES = ("Organic",)


# ----------------------------------------------------------------------------
# Per-sample data
# ----------------------------------------------------------------------------
def _load_block(ds, model, rng):
    """Wide per-sample frame for one (dataset, model): fold, idx, class, correct, and one
    oriented-threshold verdict + raw score per detector. Folds are capped at CAP samples."""
    wide, meta = None, {}
    for det in DSDS:
        raw = load_data(ds, det, batch_size=1, samples=1, model=model, shift="")
        if raw.empty:
            continue
        raw = raw[raw["feature_name"] == FEATURE_COLUMN_ALIAS.get(det, det)]
        # orientation + ind_val 0.95-quantile threshold, exactly as in ablations._perfold_dr
        cal = dr_calibration(raw, 0.95)
        if cal is None:
            continue
        hi, thr = cal
        meta[det] = (hi, thr)
        raw = raw[raw["fold"] != "train"]
        cols = raw[["fold", "idx", "class", "correct_prediction", "feature"]].rename(
            columns={"feature": f"s:{det}", "correct_prediction": "correct"})
        cols[f"v:{det}"] = ((cols[f"s:{det}"] > thr) if hi else (cols[f"s:{det}"] < thr)).astype(np.float32)
        if wide is None:
            # fix the per-fold sample subset once, from the first detector
            # in-distribution folds stay complete (accuracy and ATC threshold as in the main protocol)
            keep = cols.groupby("fold", group_keys=False).apply(
                lambda g: g if g.name in ("ind_val", "ind_test")
                else g.sample(min(len(g), CAP), random_state=int(rng.integers(1 << 31))))
            wide = keep
        else:
            wide = wide.merge(cols[["fold", "idx", f"s:{det}", f"v:{det}"]], on=["fold", "idx"], how="inner")  # drop_last differs between collection runs
    return wide, meta


def _class_weights(classes, scheme, rng, rank):
    """Probability of each eligible class for one batch under a scheme (None = sample uniformly)."""
    k = len(classes)
    if scheme == "iid":
        return None
    if scheme.startswith("dir"):
        a = 1.0 if scheme == "dir1" else 0.1
        return dict(zip(classes, rng.dirichlet(np.full(k, a))))
    if scheme in ("k5", "k2", "k1"):
        kk = min(int(scheme[1:]), k)
        chosen = rng.choice(classes, size=kk, replace=False)
        return {c: 1.0 / kk for c in chosen}
    if scheme in ("hard", "easy"):
        ranked = [c for c in rank if c in set(classes)]  # ascending InD accuracy
        q = max(1, int(round(0.25 * len(ranked))))
        chosen = ranked[:q] if scheme == "hard" else ranked[-q:]
        return {c: 1.0 / len(chosen) for c in chosen}
    raise ValueError(scheme)


def _draw(fold_df, scheme, rng, rank):
    """N_REP index arrays (into fold_df rows) of N_BATCH samples each. N_BATCH None: the whole fold, FOLD_REP times,
    without touching the generator (original class mix only)."""
    cls = fold_df["class"].to_numpy()
    if N_BATCH is None:
        if scheme != "iid":
            raise ValueError("whole folds keep their class mix")
        return np.tile(np.arange(len(cls)), (FOLD_REP, 1))
    counts = pd.Series(cls).value_counts()
    eligible = list(counts[counts >= MIN_PER_CLASS].index)
    by_class = {c: np.flatnonzero(cls == c) for c in eligible}
    out = []
    for _ in range(N_REP):
        w = _class_weights(eligible, scheme, rng, rank) if eligible else None
        if w is None:
            out.append(rng.integers(0, len(cls), N_BATCH))
            continue
        cs = list(w.keys())
        ps = np.array(list(w.values()), dtype=float)
        counts_per_class = rng.multinomial(N_BATCH, ps / ps.sum())
        parts = [by_class[c][rng.integers(0, len(by_class[c]), n)] for c, n in zip(cs, counts_per_class) if n]
        batch = np.concatenate(parts)
        rng.shuffle(batch)
        out.append(batch)
    return np.stack(out)


# ----------------------------------------------------------------------------
# Clean control batches
# ----------------------------------------------------------------------------
def _control_pool(test_cls, val_cls):
    """Positions, in the concatenated (in-distribution test, validation) pool, of the inputs a control may draw for
    each class: the test inputs of the class, or its validation inputs if the test fold has none."""
    by = {c: len(test_cls) + np.flatnonzero(val_cls == c) for c in np.unique(val_cls)}
    by.update({c: np.flatnonzero(test_cls == c) for c in np.unique(test_cls)})
    return by


def _control_draw(cls_batch, by_class, n_test, crng):
    """Clean control for batches with the labels cls_batch: one in-distribution input of the same class per input,
    with replacement. An input whose class has no in-distribution input gets a random test input. Returns the index
    array into the control pool (shape of cls_batch) and the share of such inputs."""
    out = np.empty(cls_batch.shape, dtype=np.int64)
    unc = 0
    for c in np.unique(cls_batch):
        m = cls_batch == c
        n = int(m.sum())
        idx = by_class.get(c)
        if idx is None:
            out[m] = crng.integers(0, n_test, n)
            unc += n
        else:
            out[m] = idx[crng.integers(0, len(idx), n)]
    return out, unc / cls_batch.size


def _control_fields(pred_c, true_c, true_acc, unc, pool_acc):
    """Row fields of the control: error of the estimate on the clean batches, their accuracy, the accuracy of the
    natural batches and of the in-distribution test fold."""
    err = pred_c - true_c
    return {"true": float(true_acc.mean()), "clean_bias": float(err.mean()), "clean_MAE": float(np.abs(err).mean()),
            "clean_true": float(true_c.mean()), "pool_acc": pool_acc, "uncovered": unc}


# ----------------------------------------------------------------------------
# Calibrations (fit on unresampled folds, as in the main protocol)
# ----------------------------------------------------------------------------
def _corr(a, b):
    """Pearson correlation between predicted and true batch accuracy (NaN if either is constant)."""
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _fit(pool):
    return LinearRegression().fit(pool[["stat"]].values, pool["gap"].values)


def _pools(tables, ds, model, agg):
    cands = valid_candidates({d: pf for (dd, mm, d, a), pf in tables.items() if (dd, mm, a) == (ds, model, agg)}, agg)
    return {d: pf[(pf["category"] == "Synthetic") & (pf["shift_type"] != "ind")] for d, pf in cands.items()}


def _select(pools, held):
    return select_detector({d: (p if held is None else p[p["shift_type"] != held]) for d, p in pools.items()})


def _perfold(wide_full, fn):
    """Fold-level statistic table (stat, gap, shift_type, category) from per-sample data."""
    ind_acc = wide_full.loc[wide_full["fold"] == "ind_val", "correct"].mean()
    recs = []
    for f, g in wide_full.groupby("fold"):
        st = _parse_shift_type_from_fold(f)
        recs.append({"fold": f, "shift_type": st,
                     "category": "Synthetic" if _is_synthetic_shift_type(st) else "Organic",
                     "stat": fn(g), "gap": ind_acc - g["correct"].mean()})
    return pd.DataFrame(recs)


DIST_QUANTILE = 0.99   # distance threshold of ATC-Dist: quantile of the validation distances (Roschewitz & Glocker)


def _knn_distances(ds, model, sm):
    """kNN distance of every input of the softmax dumps, {fold: array aligned with the dump}, from the scores of the
    kNN detector (paired by input index, larger = farther from the training features). NaN where an input has no
    score (the collections drop a different last batch). None if the detector was not collected."""
    raw = load_data(ds, "knn", batch_size=1, samples=1, model=model, shift="")
    if raw.empty:
        return None
    raw = raw[raw["feature_name"] == FEATURE_COLUMN_ALIAS.get("knn", "knn")]
    hi, _ = dr_calibration(raw, 0.95)
    out = {}
    for f, g in raw.groupby("fold"):
        if f in sm:
            s = g.drop_duplicates("idx").set_index("idx")["feature"].astype(float)
            out[f] = (s if hi else -s).reindex(np.asarray(sm[f][2])).to_numpy()
    if any(f not in out for f in sm):
        return None
    return out


def _softmax_block(ds, model):
    """{fold: (P, y, idx, Z, Hp)}; logits Z and projected features Hp are None when absent."""
    d = os.path.join(SOFTMAX_DIR, model, ds)
    if not os.path.isdir(d):
        return None
    fdir = os.path.join(FEATURE_DIR, model, ds)
    out = {}
    for fn in os.listdir(d):
        if fn.endswith(".npz"):
            # load_npz removes the calibration-base inputs from ind_test and their complement from the synthetic folds
            z = load_npz(os.path.join(d, fn), ds)
            Z = z["z"].astype(np.float32) if "z" in z else None
            hp = os.path.join(fdir, fn)
            Hp = load_npz(hp, ds)["h"].astype(np.float32) if os.path.exists(hp) else None
            out[fn[:-4]] = (z["p"].astype(np.float32), z["y"], z["idx"], Z, Hp)
    return out or None


# ----------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------
PAIRING_MIN_CORR = 0.1


class ScrambledPairingError(RuntimeError):
    pass


def check_pairing(wide, ds, model):
    """Per-sample analyses need each detector score paired with *its own* sample's correctness
    and class. Data collected before the shuffle fix in testbeds/base.py are scrambled
    (correlation between max-softmax and correctness ~0). Refuse to run on such data."""
    iv = wide[wide["fold"] == "ind_val"]
    if "s:msp" not in iv.columns or iv["correct"].nunique() < 2:
        return
    r = np.corrcoef(iv["s:msp"].astype(float), iv["correct"].astype(float))[0, 1]
    if not r > PAIRING_MIN_CORR:
        raise ScrambledPairingError(
            f"{ds}/{model}: corr(MSP, correct) on ind_val = {r:.3f}; per-sample scores are not paired "
            f"with their own samples. Recollect features with the fixed (unshuffled) loaders, see GPU_RERUN.md.")


def run_block(ds, model, tables, rng, categories=None):
    """Label-shift rows for one (dataset, model). ``categories``: fold categories to evaluate (e.g. EVAL_CATEGORIES);
    None keeps every category (synthetic, InD, organic) for callers written before the organic-only restriction."""
    wide, meta = _load_block(ds, model, rng)
    check_pairing(wide, ds, model)
    dets = [d for d in DSDS if f"v:{d}" in wide.columns]
    ind = wide[wide["fold"] == "ind_val"]
    ind_acc = ind["correct"].mean()
    rank = list(ind.groupby("class")["correct"].mean().sort_values().index)

    # class dependence of InD scores (eta^2) per detector
    test = wide[wide["fold"] == "ind_test"]
    eta = {}
    for d in dets:
        s = test[f"s:{d}"].astype(float)
        tot = s.var(ddof=0)
        between = test.groupby("class")[f"s:{d}"].mean().reindex(test["class"]).to_numpy().var(ddof=0)
        eta[d] = float(between / tot) if tot > 0 else np.nan

    # confidence baselines
    has_msp = "s:msp" in wide.columns
    if has_msp:
        tau = _atc_threshold(ind["s:msp"].values, ind["correct"].values)
        ind_conf = ind["s:msp"].mean()
        reg_atc_pf = _perfold(wide, lambda g: float((g["s:msp"] < tau).mean()))
    if "s:energy" in wide.columns:
        # MDE depends on set size through its log-sum-exp term, so calibrate it at the batch size
        # it is evaluated at: mean MDE over random N_BATCH-sample subsets of each fold.
        def _mde_at_batch_size(g, r=np.random.default_rng(SEED)):
            v = g["s:energy"].to_numpy(float)
            if N_BATCH is None:
                return float(mde_statistic(v))
            return float(np.mean([mde_statistic(v[r.integers(0, len(v), N_BATCH)]) for _ in range(N_REP)]))
        mde_pf = _perfold(wide, _mde_at_batch_size)

    folds = [f for f in wide["fold"].unique() if f != "ind_val"]
    pools = {agg: _pools(tables, ds, model, agg) for agg in ("dr95", "mean")}
    # per-detector diagnostic rows (DR:<detector>) cover every detector; the validity check only restricts selection
    all_dr = {d: pf[(pf["category"] == "Synthetic") & (pf["shift_type"] != "ind")]
              for (dd, mm, d, a), pf in tables.items() if (dd, mm, a) == (ds, model, "dr95")}
    families = sorted(set.intersection(*[set(p["shift_type"]) for p in pools["dr95"].values()]))

    def build(g, held):
        """Estimators for the inputs of the frame g: name -> function(batch index array) -> predicted accuracy."""
        est = {}
        for agg, tag in (("dr95", "Ours (DR)"), ("mean", "Ours (mean)")):
            d = _select(pools[agg], held)
            p = pools[agg][d]
            reg = _fit(p if held is None else p[p["shift_type"] != held])
            col = (f"v:{d}" if agg == "dr95" else f"s:{d}")
            vals = g[col].to_numpy(float)
            est[tag] = (lambda b, v=vals, r=reg: ind_acc - r.predict(v[b].mean(1).reshape(-1, 1)))
        for d in dets:
            p = all_dr.get(d)
            if p is None:
                continue
            reg = _fit(p if held is None else p[p["shift_type"] != held])
            vals = g[f"v:{d}"].to_numpy(float)
            est[f"DR:{DSD_PRINT_LUT.get(d, d)}"] = (lambda b, v=vals, r=reg: ind_acc - r.predict(v[b].mean(1).reshape(-1, 1)))
        if has_msp:
            m = g["s:msp"].to_numpy(float)
            est["ATC-MC"] = lambda b, m=m: (m[b] >= tau).mean(1)
            if "s:entropy" in wide.columns:  # ATC with negative entropy as the confidence score
                ne_ind = -ind["s:entropy"].to_numpy(float)
                tau_ne = _atc_threshold(ne_ind, ind["correct"].values)
                ne = -g["s:entropy"].to_numpy(float)
                est["ATC-NE"] = lambda b, ne=ne, t=tau_ne: (ne[b] >= t).mean(1)
            est["AC"] = lambda b, m=m: m[b].mean(1)
            est["DoC"] = lambda b, m=m: ind_acc - (ind_conf - m[b].mean(1))
            pool = reg_atc_pf[reg_atc_pf["category"] == "Synthetic"]
            r = _fit(pool if held is None else pool[pool["shift_type"] != held])
            est["ATC (regressed)"] = lambda b, m=m, r=r: ind_acc - r.predict((m[b] < tau).mean(1).reshape(-1, 1))
        if "s:energy" in wide.columns:
            e = g["s:energy"].to_numpy(float)
            pool = mde_pf[mde_pf["category"] == "Synthetic"]
            r = _fit(pool if held is None else pool[pool["shift_type"] != held])
            est["MDE"] = lambda b, e=e, r=r: ind_acc - r.predict(np.array([mde_statistic(e[i]) for i in b]).reshape(-1, 1))

        # Label-blind oracle: the fold's true overall accuracy. No estimator that ignores the class
        # composition of a batch can do better; its error is the part of the batch-level accuracy
        # change that is caused by the class mix alone.
        fold_acc = g["correct"].to_numpy(float).mean()
        est["Oracle (fold accuracy)"] = lambda b, a=fold_acc: np.full(len(b), a)
        return est

    if CONTROL:
        # control pool: the in-distribution test fold, then the validation fold as a fallback for missing classes
        cpool = pd.concat([test, ind], ignore_index=True)
        by_class = _control_pool(test["class"].to_numpy(), ind["class"].to_numpy())
        n_test, correct_c, pool_acc = len(test), cpool["correct"].to_numpy(float), float(test["correct"].mean())
        est_c, crng = build(cpool, None), np.random.default_rng(SEED + 1)

    rows = []
    for f in folds:
        st = _parse_shift_type_from_fold(f)
        if f == "ind_test":
            cat, held = "InD", None
        elif _is_synthetic_shift_type(st):
            cat, held = "Synthetic", st
            if st not in families:
                continue
        else:
            cat, held = "Organic", None
        if categories is not None and cat not in categories:
            continue
        g = wide[wide["fold"] == f].reset_index(drop=True)
        correct = g["correct"].to_numpy(float)

        est, fold_acc = build(g, held), correct.mean()
        cls_f, ctrl = g["class"].to_numpy(), CONTROL and cat == "Organic"
        for scheme in SCHEMES:
            b = _draw(g, scheme, rng, rank)
            true_acc = correct[b].mean(1)
            if ctrl:
                bc, unc = _control_draw(cls_f[b], by_class, n_test, crng)
                true_c = correct_c[bc].mean(1)
            for name, fn in est.items():
                pred = np.clip(np.asarray(fn(b), dtype=float), 0.0, 1.0)
                err = pred - true_acc
                rows.append({"Dataset": ds, "Model": model, "Method": name, "scheme": scheme, "fold": f,
                             "shift_type": cat if cat != "Synthetic" else st, "category": cat,
                             "MAE": float(np.abs(err).mean()), "bias": float(err.mean()),
                             "MAE_fold": float(np.abs(pred - fold_acc).mean()),
                             "track_r": _corr(pred, true_acc),
                             "true_gap": float(ind_acc - true_acc.mean())})
                if ctrl:
                    pred_c = np.clip(np.asarray(est_c[name](bc), dtype=float), 0.0, 1.0)
                    rows[-1].update(_control_fields(pred_c, true_c, true_acc, unc, pool_acc))
    sm_rows = _softmax_rows(ds, model, ind_acc, rank, families, rng, categories)
    # the softmax-dump versions (temperature-scaled) replace the feature-based confidence baselines of the same name
    sm_names = {r["Method"] for r in sm_rows}
    rows = [r for r in rows if r["Method"] not in sm_names] + sm_rows
    eta_rows = [{"Dataset": ds, "Model": model, "detector": DSD_PRINT_LUT.get(d, d), "eta2": v} for d, v in eta.items()]
    return rows, eta_rows


def _softmax_rows(ds, model, ind_acc_feat, rank, families, rng, categories=None):
    """Nuclear Norm, COT and the label-marginal statistic on re-batched softmax matrices."""
    sm = _softmax_block(ds, model)
    if sm is None or "ind_val" not in sm:
        return []
    from uae_stats import (cot_costs, cot_error, cott_threshold, dispersion, fit_temperature, bbse_fit, bbse_weights, gdscore, mano,
                           mlls_weights, nuclear_norm, softmax_t)
    Pv, yv = sm["ind_val"][0], sm["ind_val"][1]
    dist = _knn_distances(ds, model, sm)   # {fold: kNN distance of each input of the dump}, None without kNN scores
    ind_acc = float((Pv.argmax(1) == yv).mean())
    K = Pv.shape[1]
    pi = np.bincount(yv, minlength=K).astype(float)
    pi /= pi.sum()
    ref = Pv.mean(0)
    # Each statistic maps (P, Z, Hp) of one batch to a scalar; Z = logits, Hp = projected features.
    # Temperature scaling on the labeled InD validation fold for the confidence-based baselines (ATC, AC, DoC, COT,
    # COTT), as specified by Garg et al. (2022) and Lu et al. (2023). Nuclear Norm, MaNo and Dispersion are used as is.
    has_z = all(v[3] is not None for v in sm.values())
    T = fit_temperature(sm["ind_val"][3], yv) if has_z else 1.0
    cal = (lambda P, Z: softmax_t(Z, T)) if has_z else (lambda P, Z: P)
    Pv_t = cal(Pv, sm["ind_val"][3])
    neg_ent = lambda P: (P * np.log(np.clip(P, 1e-12, None))).sum(1)
    cv = Pv_t.argmax(1) == yv
    tau_mc = _atc_threshold(Pv_t.max(1), cv)
    tau_ne = _atc_threshold(neg_ent(Pv_t), cv)
    t_cott = cott_threshold(Pv_t, yv, pi, np.random.default_rng(SEED))
    ind_conf = float(Pv_t.max(1).mean())
    # label-shift correction: per-class validation accuracy, weighted by the label marginal estimated on the batch
    pi_pred = Pv_t.mean(0)
    bb = bbse_fit(Pv_t, yv)
    acc_k = np.full(K, float(cv.mean()))
    for k in np.unique(yv):
        acc_k[k] = cv[yv == k].mean()
    # distance check of Roschewitz & Glocker (2023): inputs beyond the 0.99 quantile of the validation distances are
    # counted as errors; class-wise thresholds for classes with at least 20 validation inputs, by predicted class
    if dist is not None:
        dv = dist["ind_val"]
        adt = float(np.nanquantile(dv, DIST_QUANTILE))
        adt_cs = np.full(K, adt)
        for k in np.unique(yv):
            if (yv == k).sum() >= 20:
                adt_cs[k] = float(np.nanquantile(dv[yv == k], DIST_QUANTILE))
    def make_stats(r):
        """Statistics with a fitted map; r is the generator that COT draws its label sample with."""
        st = {"NuclearNorm": lambda P, Z, H: nuclear_norm(P),
              "COT": lambda P, Z, H: cot_error(cal(P, Z), pi, r),
              "ATC (regressed)": lambda P, Z, H: float((cal(P, Z).max(1) < tau_mc).mean()),
              "LabelShiftL1": lambda P, Z, H: float(np.abs(P.mean(0) - ref).sum())}
        if all(v[3] is not None for v in sm.values()):
            st["MaNo"] = lambda P, Z, H: mano(Z)  # as specified (Xie et al. 2024): Phi > 5 selects softmax
            # Outside the specification: Taylor normalisation forced. The saturated logits of our ResNets give
            # Phi >> 5 on every batch, so the rule always resolves to softmax, where ||P||_p carries little signal.
            st["MaNo (Taylor)"] = lambda P, Z, H: mano(Z, mode="taylor")
        if all(v[4] is not None for v in sm.values()):
            st["Dispersion"] = lambda P, Z, H: dispersion(H, P.argmax(1), K=K)
            st["GdScore"] = lambda P, Z, H: gdscore(P, H, r)
        return st

    def direct(P, Z, b, r, D=None):
        """Methods that estimate accuracy directly (no fitted map), on temperature-scaled confidences. D: kNN distance
        per input, for the distance check."""
        Pt = cal(P, Z)
        mp, ne = Pt.max(1), neg_ent(Pt)
        costs = [cot_costs(Pt[i], pi, r) for i in b]
        out = {"ATC-MC": (mp[b] >= tau_mc).mean(1), "ATC-NE": (ne[b] >= tau_ne).mean(1), "AC": mp[b].mean(1),
               "DoC": ind_acc - (ind_conf - mp[b].mean(1)),
               "COT (native)": 1.0 - np.array([c.mean() for c in costs]),
               "COTT": 1.0 - np.array([(c >= t_cott).mean() for c in costs])}
        # label-shift corrected: the label marginal of the batch is estimated (MLLS, BBSE) and replaces the training marginal
        for tag, est in (("MLLS", lambda Q: mlls_weights(Q, pi, pi_pred)), ("BBSE", lambda Q: bbse_weights(Q, bb, pi))):
            w = [est(Pt[i]) for i in b]
            costs_w = [cot_costs(Pt[i], wi, r) for i, wi in zip(b, w)]
            out[tag] = np.array([float(wi @ acc_k) for wi in w])
            out[f"COT-{tag}"] = 1.0 - np.array([c.mean() for c in costs_w])
            out[f"COTT-{tag}"] = 1.0 - np.array([(c >= t_cott).mean() for c in costs_w])
        if D is not None and dist is not None:
            conf = mp >= tau_mc
            near, near_cs = ~(D >= adt), ~(D >= adt_cs[Pt.argmax(1)])   # inputs without a distance pass the check
            out["ATC-Dist"] = (conf & near)[b].mean(1)
            out["ATC-DistCS"] = (conf & near_cs)[b].mean(1)
        return out

    stats = make_stats(rng)
    if CONTROL and "ind_test" in sm:
        # control pool: the in-distribution test fold, then the validation fold as a fallback for missing classes
        Pt_, yt = sm["ind_test"][0], sm["ind_test"][1]
        join = lambda a, b: None if a is None or b is None else np.concatenate([a, b])
        Pc, yc = np.concatenate([Pt_, Pv]), np.concatenate([yt, yv])
        Zc, Hc = join(sm["ind_test"][3], sm["ind_val"][3]), join(sm["ind_test"][4], sm["ind_val"][4])
        by_class, n_test = _control_pool(yt, yv), len(yt)
        correct_c = (Pc.argmax(1) == yc).astype(float)
        pool_acc = float(correct_c[:n_test].mean())
        Dc = None if dist is None else np.concatenate([dist["ind_test"], dist["ind_val"]])
        crng = np.random.default_rng(SEED + 2)
        stats_c = make_stats(crng)

    def ev(fn, P, Z, H, i):
        return fn(P[i], None if Z is None else Z[i], None if H is None else H[i])

    # Calibrate at the batch size the statistics are evaluated at. Nuclear Norm and COT depend
    # on the number of samples (the normalized nuclear norm through min(N, C); COT through the
    # granularity of the empirical label marginal; Dispersion through its cluster-size weights),
    # so a map fitted on ~2000-sample folds would be misapplied to N_BATCH-sample batches. Each
    # fold's calibration statistic is therefore the mean over N_REP random N_BATCH-sample subsets
    # (uniform, i.e. original class mix), as for MDE.
    cal_rng = np.random.default_rng(SEED)
    recs = []
    for f, (P, y, _, Z, H) in sm.items():
        st = _parse_shift_type_from_fold(f)
        subs = ([np.arange(len(P))] if N_BATCH is None
                else [cal_rng.integers(0, len(P), N_BATCH) for _ in range(N_REP)])
        recs.append({"fold": f, "shift_type": st, "category": "Synthetic" if _is_synthetic_shift_type(st) else "Organic",
                     **{k: float(np.mean([ev(fn, P, Z, H, i) for i in subs])) for k, fn in stats.items()},
                     "gap": ind_acc - float((P.argmax(1) == y).mean())})
    pf = pd.DataFrame(recs)
    pool_all = pf[pf["category"] == "Synthetic"]
    rows = []
    for f, (P, y, _, Z, H) in sm.items():
        if f == "ind_val":
            continue
        st = _parse_shift_type_from_fold(f)
        cat = "InD" if f == "ind_test" else ("Synthetic" if _is_synthetic_shift_type(st) else "Organic")
        held = st if cat == "Synthetic" else None
        if (cat == "Synthetic" and st not in families) or (categories is not None and cat not in categories):
            continue
        g = pd.DataFrame({"class": y})
        correct = (P.argmax(1) == y).astype(float)
        regs = {}
        for k in stats:
            pool = pool_all if held is None else pool_all[pool_all["shift_type"] != held]
            regs[k] = LinearRegression().fit(pool[[k]].values, pool["gap"].values)
        ctrl = CONTROL and cat == "Organic" and "ind_test" in sm
        for scheme in SCHEMES:
            b = _draw(g, scheme, rng, rank)
            true_acc = correct[b].mean(1)
            if ctrl:
                bc, unc = _control_draw(y[b], by_class, n_test, crng)
                true_c = correct_c[bc].mean(1)
            for k, fn in stats.items():
                s = np.array([ev(fn, P, Z, H, i) for i in b]).reshape(-1, 1)
                pred = np.clip(ind_acc - regs[k].predict(s).ravel(), 0.0, 1.0)
                err = pred - true_acc
                rows.append({"Dataset": ds, "Model": model, "Method": k, "scheme": scheme, "fold": f,
                             "shift_type": cat if cat != "Synthetic" else st, "category": cat,
                             "MAE": float(np.abs(err).mean()), "bias": float(err.mean()),
                             "MAE_fold": float(np.abs(pred - correct.mean()).mean()),
                             "track_r": _corr(pred.ravel(), true_acc),
                             "true_gap": float(ind_acc - true_acc.mean())})
                if ctrl:
                    s_c = np.array([ev(stats_c[k], Pc, Zc, Hc, i) for i in bc]).reshape(-1, 1)
                    pred_c = np.clip(ind_acc - regs[k].predict(s_c).ravel(), 0.0, 1.0)
                    rows[-1].update(_control_fields(pred_c, true_c, true_acc, unc, pool_acc))
            direct_c = direct(Pc, Zc, bc, crng, Dc) if ctrl else {}
            for k, pred in direct(P, Z, b, rng, None if dist is None else dist[f]).items():
                pred = np.clip(np.asarray(pred, dtype=float), 0.0, 1.0)
                err = pred - true_acc
                rows.append({"Dataset": ds, "Model": model, "Method": k, "scheme": scheme, "fold": f,
                             "shift_type": cat if cat != "Synthetic" else st, "category": cat,
                             "MAE": float(np.abs(err).mean()), "bias": float(err.mean()),
                             "MAE_fold": float(np.abs(pred - correct.mean()).mean()),
                             "track_r": _corr(pred, true_acc),
                             "true_gap": float(ind_acc - true_acc.mean())})
                if ctrl:
                    pred_c = np.clip(np.asarray(direct_c[k], dtype=float), 0.0, 1.0)
                    rows[-1].update(_control_fields(pred_c, true_c, true_acc, unc, pool_acc))
    return rows


def run_label_shift(datasets=CLASSIFICATION, models=CLASSIFIERS, categories=EVAL_CATEGORIES):
    import pickle
    with open(CACHE, "rb") as fh:
        tables = pickle.load(fh)
    rng = np.random.default_rng(SEED)
    rows, eta = [], []
    from utils import is_excluded_block
    for ds in datasets:
        for m in models:
            if is_excluded_block(ds, m) or not any(k[:2] == (ds, m) for k in tables):
                continue  # unrealistic classifier, or no data for this combination
            r, e = run_block(ds, m, tables, rng, categories)
            rows += r
            eta += e
            print(f"[label_shift] {ds}/{m}: {len(r)} rows", flush=True)
    rows, eta = pd.DataFrame(rows), pd.DataFrame(eta)
    rows.to_csv(f"{FIG}/label_shift_rows.csv", index=False)
    eta.to_csv(f"{FIG}/label_shift_eta2.csv", index=False)
    return rows, eta


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    run_label_shift()


# ----------------------------------------------------------------------------
# Paper assets (run after run_label_shift on correctly paired data)
# ----------------------------------------------------------------------------
TABLE_METHODS = ["Oracle (fold accuracy)", "Ours (DR)", "Ours (mean)", "MaNo", "Dispersion", "NuclearNorm", "COT",
                 "COT (native)", "COTT", "LabelShiftL1", "ATC (regressed)", "ATC-MC", "ATC-NE", "MDE", "DoC", "AC"]
METHOD_TEX = {"Oracle (fold accuracy)": "Label-blind oracle", "Ours (DR)": "Ours (DR)",
              "Ours (mean)": "Ours (mean score)", "NuclearNorm": "Nuclear Norm", "COT": "COT-ER",
              "MaNo": "MaNo", "MaNo (Taylor)": "MaNo (Taylor)$^\\ddagger$", "Dispersion": "Dispersion",
              "COT (native)": "COT", "COTT": "COTT", "LabelShiftL1": "Label-marginal $L_1$",
              "ATC (regressed)": "ATC-ER", "ATC-MC": "ATC-MC", "ATC-NE": "ATC-NE",
              "MDE": "MDE", "DoC": "DoC", "AC": "AC"}
OURS = "Ours (DR)"
COMPARE = ["MaNo", "Dispersion", "NuclearNorm", "COT", "COT (native)", "COTT", "LabelShiftL1", "ATC (regressed)", "ATC-MC", "ATC-NE", "MDE", "DoC", "AC"]
BLOCK = ["Dataset", "Model"]
FINE_BLOCK = ["Dataset", "Model", "fold"]  # each natural-shift fold is its own shift family


def natural_rows(rows):
    """Evaluation rows: natural (organic) shift folds only."""
    from experiments.ranking_analysis import EXCLUDED_NATURAL_FOLDS
    from experiments.ranking_analysis import EXCLUDED_METHODS
    return rows[rows["category"].isin(EVAL_CATEGORIES) & ~rows["fold"].isin(EXCLUDED_NATURAL_FOLDS)
                & ~rows["Method"].isin(EXCLUDED_METHODS)]


def label_shift_tests(rows=None, alpha=0.05):
    """Per batch composition, on natural-shift folds: two-sided Wilcoxon signed-rank tests of our
    estimator against each method on block-mean MAE, Holm-corrected over the comparisons against
    ours (as in the main analysis). Two designs: (Dataset, Model) blocks, and (Dataset, Model,
    natural-shift fold) blocks as a sensitivity analysis (not independent within a dataset)."""
    from scipy.stats import wilcoxon
    rows = natural_rows(pd.read_csv(f"{FIG}/label_shift_rows.csv") if rows is None else rows)
    out = []
    for design, block in (("block", BLOCK), ("fine", FINE_BLOCK)):
        for sch in SCHEMES:
            sc = rows[rows["scheme"] == sch].groupby(block + ["Method"])["MAE"].mean().unstack()
            res = []
            for m in [c for c in COMPARE if c in sc.columns]:
                d = (sc[OURS] - sc[m]).dropna()
                p = float(wilcoxon(d).pvalue) if (d != 0).any() else 1.0
                res.append({"design": design, "scheme": sch, "method": m, "n_blocks": len(d),
                            "mae_ours": float(sc[OURS].mean()), "mae_method": float(sc[m].mean()),
                            "ours_wins": int((d < 0).sum()), "p": p})
            r = pd.DataFrame(res).sort_values("p").reset_index(drop=True)
            k = len(r)
            r["p_holm"] = np.maximum.accumulate([min(1.0, (k - i) * p) for i, p in enumerate(r["p"])])
            r["significant"] = r["p_holm"] < alpha
            out.append(r)
    out = pd.concat(out, ignore_index=True)
    out.to_csv(f"{FIG}/label_shift_tests.csv", index=False)
    return out

