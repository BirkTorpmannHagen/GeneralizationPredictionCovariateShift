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


def _block_stats(block):
    from uae_stats import cot_costs, cott_threshold, fit_temperature, softmax_t
    ds, model = block
    d = os.path.join(SOFTMAX_DIR, model, ds)
    if not os.path.exists(os.path.join(d, "ind_val.npz")):
        return []
    rng = np.random.default_rng(SEED)
    v = np.load(os.path.join(d, "ind_val.npz"))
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
    rows = []
    for fn in sorted(os.listdir(d)):
        fold = fn[:-4]
        if not fn.endswith(".npz") or fold == "train":
            continue
        z = np.load(os.path.join(d, fn))
        P = softmax_t(z["z"], T)
        mp = P.max(1)
        costs = cot_costs(P, pi, rng)
        rows.append({"Dataset": ds, "Model": model, "fold": fold, "N": len(mp), "temperature": T,
                     "true_acc": float((P.argmax(1) == z["y"]).mean()), "ac": float(mp.mean()),
                     "atc_mc": float((mp >= tau_mc).mean()), "atc_ne": float((ne(P) >= tau_ne).mean()),
                     "cot_err": float(costs.mean()), "cott_err": float((costs >= t_cott).mean())})
    return rows


def collect(datasets=None, models=None, n_procs=6):
    import multiprocessing as mp
    from experiments.ranking_analysis import CLASSIFICATION, CLASSIFIERS
    blocks = [(ds, m) for ds in (datasets or CLASSIFICATION) for m in (models or CLASSIFIERS)]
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


def rows(stats=None):
    """Method rows (ranking_analysis format) for the temperature-scaled baselines, on every non-InD fold."""
    from experiments.ablations import _loso_from_perfold
    s = pd.read_csv(STATS) if stats is None else stats
    out = []
    for (ds, m), g in s.groupby(["Dataset", "Model"]):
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
