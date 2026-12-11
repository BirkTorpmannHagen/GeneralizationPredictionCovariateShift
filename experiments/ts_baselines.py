"""
Confidence-based UAE baselines with temperature scaling, and COTT.

ATC (Garg et al., 2022) and COT / COTT (Lu et al., 2023) are specified on calibrated confidences: the classifier is
temperature-scaled on labeled in-distribution validation data before the method is applied. This module recomputes
every baseline that reads softmax confidences from the stored logits with that calibration:

    AC, DoC            mean max-softmax, read directly / shifted by the InD confidence-accuracy gap
    ATC-MC, ATC-NE     share of inputs whose score is above the InD threshold
    COT                1 - mean optimal-transport cost to the source label marginal (as published)
    COTT               1 - share of inputs whose transport cost is at least the InD-validation threshold
    Reg-ATC, COT       equal-resource variants (ATC soft error rate / COT cost through the linear map on synthetic
    (internal names)   shifts); "COT" is the internal name of COT-ER, "COT (native)" that of COT as published

Statistics are computed on the stored per-fold softmax dumps (up to 2000 samples per fold), like Nuclear Norm.
Output: figures/ts_baseline_stats.csv (per fold), and rows() in the format of ranking_analysis method rows.
"""
import os

import numpy as np
import pandas as pd

from experiments.accuracy_prediction import _atc_threshold, _is_synthetic_shift_type, _parse_shift_type_from_fold

FIG = "figures"
SOFTMAX_DIR = "data/softmax"
STATS = f"{FIG}/ts_baseline_stats.csv"
SEED = 0
METHODS = ["AC", "DoC", "ATC-MC", "ATC-NE", "COT (native)", "COTT", "Reg-ATC", "COT"]
# Baselines added on 2026-12-11:
#   MLLS, BBSE           label-shift only: label marginal of the fold estimated by maximum likelihood (Saerens et al.,
#                        2002; Alexandari et al., 2020) or by regularised black-box shift estimation (Lipton et al.,
#                        2018; Azizzadenesheli et al., 2019), times the per-class validation accuracy
#   COT-/COTT-MLLS/BBSE  COT / COTT transporting to that estimated marginal in place of the training marginal
#   ATC-Dist, -DistCS    ATC-MC where inputs beyond the 0.99 validation quantile of the kNN distance count as errors
#                        (global / per predicted class; Roschewitz & Glocker, 2023)
#   GdScore              gradient norm of the classification layer with pseudo-labels (Xie et al., 2025), through the
#                        linear map on the synthetic shifts
NEW_NATIVE = {"MLLS": "mlls_acc", "COT-MLLS": "cot_mlls_err", "COTT-MLLS": "cott_mlls_err", "BBSE": "bbse_acc",
              "COT-BBSE": "cot_bbse_err", "COTT-BBSE": "cott_bbse_err", "ATC-Dist": "atc_dist", "ATC-DistCS": "atc_distcs"}
NEW_METHODS = list(NEW_NATIVE) + ["GdScore"]
GD_BATCH = 128   # batch size of the reference implementation of GdScore; the score of a fold is the mean over batches
FEATURE_DIR = "data/features"


def _block_stats(block):
    from uae_stats import cot_costs, cott_threshold, bbse_fit, bbse_weights, fit_temperature, gdscore, mlls_weights, softmax_t
    ds, model = block
    d = os.path.join(SOFTMAX_DIR, model, ds)
    if not os.path.exists(os.path.join(d, "ind_val.npz")):
        return []
    rng = np.random.default_rng(SEED)
    from experiments.calibration_base import load_npz
    v = load_npz(os.path.join(d, "ind_val.npz"), ds)
    yv = v["y"].astype(int)
    T = fit_temperature(v["z"], yv)
    Pv = softmax_t(v["z"], T)
    K = Pv.shape[1]
    cv = Pv.argmax(1) == yv
    pi = np.bincount(yv, minlength=K).astype(float)
    pi /= pi.sum()
    ne = lambda P: (P * np.log(np.clip(P, 1e-12, None))).sum(1)  # negative entropy
    tau_mc = _atc_threshold(Pv.max(1), cv)
    tau_ne = _atc_threshold(ne(Pv), cv)
    t_cott = cott_threshold(Pv, yv, pi, rng)
    pi_pred, bb = Pv.mean(0), bbse_fit(Pv, yv)
    acc_k = np.full(K, float(cv.mean()))
    for k in np.unique(yv):
        acc_k[k] = cv[yv == k].mean()
    files = sorted(fn for fn in os.listdir(d) if fn.endswith(".npz") and fn != "train.npz")
    from experiments.label_shift import DIST_QUANTILE, _knn_distances
    dist = _knn_distances(ds, model, {fn[:-4]: (None, None, load_npz(os.path.join(d, fn), ds)["idx"]) for fn in files})
    if dist is not None:
        adt = float(np.nanquantile(dist["ind_val"], DIST_QUANTILE))
        adt_cs = np.full(K, adt)
        for k in np.unique(yv):
            if (yv == k).sum() >= 20:
                adt_cs[k] = float(np.nanquantile(dist["ind_val"][yv == k], DIST_QUANTILE))
    new_rng = np.random.default_rng(SEED + 1)   # own generator: the draws of the existing baselines stay unchanged
    rows = []
    for fn in files:
        fold = fn[:-4]
        z = load_npz(os.path.join(d, fn), ds)
        P = softmax_t(z["z"], T)
        mp = P.max(1)
        costs = cot_costs(P, pi, rng)
        new = {}
        for tag, w in (("mlls", mlls_weights(P, pi, pi_pred)), ("bbse", bbse_weights(P, bb, pi))):
            costs_w = cot_costs(P, w, new_rng)
            new.update({f"{tag}_acc": float(w @ acc_k), f"cot_{tag}_err": float(costs_w.mean()),
                        f"cott_{tag}_err": float((costs_w >= t_cott).mean())})
        if dist is not None:
            D, conf = dist[fold], mp >= tau_mc
            new.update(atc_dist=float((conf & ~(D >= adt)).mean()),
                       atc_distcs=float((conf & ~(D >= adt_cs[P.argmax(1)])).mean()))
        hp = os.path.join(FEATURE_DIR, model, ds, fn)
        if os.path.exists(hp):
            h = load_npz(hp, ds)
            if len(h["h"]) == len(P) and (h["idx"] == z["idx"]).all():
                Pn, order = softmax_t(z["z"], 1.0), new_rng.permutation(len(P))
                parts = [order[i:i + GD_BATCH] for i in range(0, len(order), GD_BATCH)]
                new["gdscore"] = float(np.mean([gdscore(Pn[i], h["h"][i], new_rng) for i in parts if len(i) >= GD_BATCH // 2]
                                               or [gdscore(Pn, h["h"], new_rng)]))
        rows.append({**new, "Dataset": ds, "Model": model, "fold": fold, "N": len(mp), "temperature": T,
                     "true_acc": float((P.argmax(1) == z["y"]).mean()), "ac": float(mp.mean()),
                     "atc_mc": float((mp >= tau_mc).mean()), "atc_ne": float((ne(P) >= tau_ne).mean()),
                     "cot_err": float(costs.mean()), "cott_err": float((costs >= t_cott).mean())})
    return rows


def collect(datasets=None, models=None, n_procs=6):
    import multiprocessing as mp
    from experiments.ranking_analysis import CLASSIFICATION, CLASSIFIERS
    from utils import is_excluded_block
    blocks = [(ds, m) for ds in (datasets or CLASSIFICATION) for m in (models or CLASSIFIERS) if not is_excluded_block(ds, m)]
    blocks.sort(key=lambda b: b[0] != "ImageNet")
    rows = []
    with mp.get_context("spawn").Pool(n_procs, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_block_stats, blocks):
            rows += r
            if r:
                print(f"[ts_baselines] {r[0]['Dataset']}/{r[0]['Model']}: T={r[0]['temperature']:.2f}, {len(r)} folds", flush=True)
    s = pd.DataFrame(rows)
    s.to_csv(STATS, index=False)
    return s


GD_EXACT = f"{FIG}/gdscore_stats.csv"   # written by collect_gdscore.py on the GPU machine


def with_exact_gdscore(s):
    """Replace the locally approximated GdScore by the published one (training mode, unprojected gradient) for the
    blocks that collect_gdscore.py has covered completely; other blocks keep the approximation."""
    if not os.path.exists(GD_EXACT) or "gdscore" not in s.columns:
        return s
    g = pd.read_csv(GD_EXACT)[["Dataset", "Model", "fold", "gd_train"]]
    s = s.merge(g, on=["Dataset", "Model", "fold"], how="left")
    full = s.groupby(["Dataset", "Model"])["gd_train"].transform(lambda v: v.notna().all())
    s.loc[full, "gdscore"] = s.loc[full, "gd_train"]
    return s.drop(columns="gd_train")


def rows(stats=None):
    """Method rows (ranking_analysis format) for the temperature-scaled baselines, on every non-InD fold."""
    from experiments.ablations import _loso_from_perfold
    s = with_exact_gdscore(pd.read_csv(STATS) if stats is None else stats)
    out = []
    from utils import is_excluded_block
    for (ds, m), g in s.groupby(["Dataset", "Model"]):
        if is_excluded_block(ds, m):
            continue
        ind = g[g["fold"] == "ind_val"]
        if ind.empty:
            continue
        ind_acc, ind_conf = float(ind["true_acc"].iloc[0]), float(ind["ac"].iloc[0])
        ev = g[~g["fold"].isin(["train", "ind_val", "ind_test"])].copy()
        ev["shift_type"] = ev["fold"].map(_parse_shift_type_from_fold)
        ev["category"] = ev["shift_type"].map(lambda st: "Synthetic" if _is_synthetic_shift_type(st) else "Organic")
        ev["gap"] = ind_acc - ev["true_acc"]
        native = {"AC": ev["ac"], "DoC": ind_acc - (ind_conf - ev["ac"]), "ATC-MC": ev["atc_mc"], "ATC-NE": ev["atc_ne"],
                  "COT (native)": 1.0 - ev["cot_err"], "COTT": 1.0 - ev["cott_err"]}
        for method, pred in native.items():
            pred = np.clip(pred.to_numpy(float), 0.0, 1.0)
            for r, p in zip(ev.itertuples(), pred):
                out.append({"Dataset": ds, "Model": m, "feature_name": "softmax", "fold": r.fold,
                            "shift_type": r.shift_type, "category": r.category, "observed_gap": float(r.gap),
                            "predicted_gap": float(ind_acc - p), "MAE": abs(float(p) - float(r.true_acc)),
                            "Method": method})
        for method, col in NEW_NATIVE.items():
            if col not in ev.columns or ev[col].isna().all():
                continue
            vals = ev[col].to_numpy(float)
            pred = np.clip(vals if col.endswith("_acc") or col.startswith("atc_") else 1.0 - vals, 0.0, 1.0)
            for r, p in zip(ev.itertuples(), pred):
                if np.isfinite(p):
                    out.append({"Dataset": ds, "Model": m, "feature_name": "softmax", "fold": r.fold,
                                "shift_type": r.shift_type, "category": r.category, "observed_gap": float(r.gap),
                                "predicted_gap": float(ind_acc - p), "MAE": abs(float(p) - float(r.true_acc)),
                                "Method": method})
        if "gdscore" in ev.columns and ev["gdscore"].notna().all():
            pf = ev.assign(stat=ev["gdscore"], Accuracy=ev["true_acc"])[["fold", "shift_type", "category", "stat", "gap", "Accuracy"]]
            out += _loso_from_perfold(pf, ds, m, "softmax", "GdScore")
        # equal-resource variants: the same statistic through the linear map on the synthetic shifts
        for method, stat in [("Reg-ATC", 1.0 - ev["atc_mc"]), ("COT", ev["cot_err"])]:
            pf = ev.assign(stat=stat, Accuracy=ev["true_acc"])[["fold", "shift_type", "category", "stat", "gap", "Accuracy"]]
            out += _loso_from_perfold(pf, ds, m, "softmax", method)
    return pd.DataFrame(out)


if __name__ == "__main__":
    s = collect()
    r = rows(s)
    from experiments.ranking_analysis import natural_eval_rows
    n = natural_eval_rows(r)
    print(n.groupby(["Dataset", "Model", "Method"])["MAE"].mean().groupby("Method").mean().round(3))
    print(s.groupby(["Dataset", "Model"])["temperature"].first().round(2))
