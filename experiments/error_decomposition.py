"""Mechanistic error decomposition of the UAE baselines on natural shifts (exploratory). The paper quotes one number
from it, the error of COT and COTT with the true label mix (true_mix_mae); its error analysis itself is produced by
experiments/error_sources.py.

Every quantity is computed per batch from the cached softmax outputs, with the temperature-scaled confidences and the
source label marginal pi0 (ind_val) that experiments/label_shift.py uses for ATC, AC, DoC, COT, and COTT.

Identities (exact, per batch; acc = true accuracy of the batch, m1 = top confidence, err = estimate - acc):

  AC     err = conf - acc = calib + invisible, with confidence bins fixed on ind_val:
           calib     = sum_b q_b (conf_b - accV_b)   score miscalibration on ind_val, weighted by batch bin mass
           invisible = sum_b q_b (accV_b - accQ_b)   accuracy lost at a fixed confidence level
  DoC    err = AC err + (ind_acc - ind_conf)
  ATC    err = missed - false_alarm  (missed = share unflagged & wrong, false_alarm = share flagged & correct);
         the same calib + invisible split with the two bins {flagged, unflagged}
  COT    est. accuracy = 1 - mean transport cost.  The cost of sending p to its own argmax label is 1 - m1 and
         every other label costs at least that, so
           COT err = (conf - acc) - d_err - d_spur
           d_err  = COT cost against the batch's TRUE labels - (1 - conf)   >= 0, zero if predictions are all correct
           d_spur = COT cost against labels drawn from pi0 - COT cost against the true labels   (label shift, finite N)
  COTT   with t the COTT threshold, A0 = ATC-MC estimate, A1 = 1 - share(1 - m1 >= t), A2 / A3 = 1 - share(cost >= t)
         with true labels / pi0 labels:  COTT err = (A0 - acc) + (A1 - A0) - (A1 - A2) - (A2 - A3)
                                                   ATC-MC err  threshold   error-driven   spurious
  NN     nuclear norm (raw softmax, as in the pipeline) with two reference values: the column-norm upper bound U and
         the value D = sum_y sqrt(share of argmax y / min(N, C)) of one-hot predictions with the same argmax mix.

Settings: whole fold (capped at FOLD_CAP inputs, FOLD_REP subsamples), and batches of 100 (iid, dir1, k1) and 10 (iid).

    PYTHONPATH=. python -m experiments.error_decomposition          # resumable: finished blocks are skipped
    PYTHONPATH=. python -m experiments.error_decomposition summary  # aggregate what exists
    PYTHONPATH=. python -m experiments.error_decomposition truemix  # COT and COTT with the true label mix
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from experiments import detector_vs_uae as dv
from experiments import label_shift as ls
from uae_stats import cot_costs, cott_threshold, fit_temperature, nuclear_norm, softmax_t

OUT = "figures/error_decomposition"
SETTINGS = [("fold", None), ("iid", 100), ("dir1", 100), ("k1", 100), ("iid", 10)]
N_REP = 30
FOLD_CAP, FOLD_REP = 2000, 3
N_BINS = 10
SEED = 0


def costs_with_labels(P, labels):
    """COT per-sample costs against a given label vector (same cost as uae_stats.cot_costs)."""
    N, C = P.shape
    order = np.argsort(-P, axis=1)
    top1 = order[:, 0]
    m1 = P[np.arange(N), top1]
    m2 = P[np.arange(N), order[:, 1]] if C > 1 else np.zeros(N)
    other_max = np.where(top1[:, None] == np.arange(C)[None, :], m2[:, None], m1[:, None])
    cost = np.maximum(1.0 - P, other_max)[:, labels]
    r, c = linear_sum_assignment(cost)
    return cost[r, c]


def nn_parts(P):
    N, C = P.shape
    k = np.sqrt(min(N, C))
    U = np.sqrt((P ** 2).mean(0)).sum() / k
    share = np.bincount(P.argmax(1), minlength=C) / N
    return nuclear_norm(P), float(U), float(np.sqrt(share).sum() / k)


def norm(s):
    return s.lower().replace(" ", "").replace("_", "").replace("-", "")


def run_block(ds, model, folds):
    sm = ls._softmax_block(ds, model)
    if sm is None or "ind_val" not in sm:
        return None
    Pv_raw, yv, _, Zv, _ = sm["ind_val"]
    K = Pv_raw.shape[1]
    pi0 = np.bincount(yv, minlength=K).astype(float)
    pi0 /= pi0.sum()
    has_z = all(v[3] is not None for v in sm.values())
    T = fit_temperature(Zv, yv) if has_z else 1.0
    cal = (lambda P, Z: softmax_t(Z, T)) if has_z else (lambda P, Z: P)
    Pv = cal(Pv_raw, Zv)
    cv = (Pv.argmax(1) == yv)
    ind_acc, ind_conf = float(cv.mean()), float(Pv.max(1).mean())
    neg_ent = lambda P: (P * np.log(np.clip(P, 1e-12, None))).sum(1)
    tau = {"MC": ls._atc_threshold(Pv.max(1), cv), "NE": ls._atc_threshold(neg_ent(Pv), cv)}
    t_cott = cott_threshold(Pv, yv, pi0, np.random.default_rng(SEED))
    # confidence bins fixed on ind_val (quantiles), with their validation accuracies
    edges = np.unique(np.quantile(Pv.max(1), np.linspace(0, 1, N_BINS + 1)[1:-1]))
    bin_v = np.digitize(Pv.max(1), edges)
    acc_v = np.array([cv[bin_v == b].mean() if (bin_v == b).any() else np.nan for b in range(len(edges) + 1)])
    atc_v = {}
    for s, sc in (("MC", Pv.max(1)), ("NE", neg_ent(Pv))):
        fl = sc < tau[s]
        atc_v[s] = (cv[~fl].mean(), cv[fl].mean() if fl.any() else 0.0)

    want = {norm(f) for d, m, f in folds if (d, m) == (ds, model)}
    rng = np.random.default_rng(SEED)
    rows = []
    for f, (P_raw, y, _, Z, _) in sm.items():
        if norm(f) not in want:
            continue
        P = cal(P_raw, Z)
        m1, ne = P.max(1), neg_ent(P)
        correct = (P.argmax(1) == y)
        bins = np.digitize(m1, edges)
        g = pd.DataFrame({"class": y})
        for scheme, n in SETTINGS:
            if scheme == "fold":
                size = min(len(y), FOLD_CAP)
                batches = [rng.choice(len(y), size, replace=False) for _ in range(FOLD_REP)]
            else:
                ls.N_BATCH, ls.N_REP = n, N_REP
                batches = list(ls._draw(g, scheme, rng, []))
            for rep, b in enumerate(batches):
                acc, conf = correct[b].mean(), m1[b].mean()
                r = {"Dataset": ds, "Model": model, "fold": f, "scheme": scheme, "N": len(b), "rep": rep,
                     "acc": acc, "conf": conf, "ind_acc": ind_acc, "ind_conf": ind_conf}
                # AC / DoC: confidence-bin split
                q = np.bincount(bins[b], minlength=len(acc_v)) / len(b)
                conf_b = np.array([m1[b][bins[b] == k].mean() if q[k] else 0 for k in range(len(acc_v))])
                accq_b = np.array([correct[b][bins[b] == k].mean() if q[k] else 0 for k in range(len(acc_v))])
                av = np.nan_to_num(acc_v)
                r["AC_calib"] = float((q * (conf_b - av)).sum())
                r["AC_invisible"] = float((q * (av - accq_b)).sum())
                # ATC: missed errors, false alarms, and the two-bin calib/invisible split
                for s, sc in (("MC", m1), ("NE", ne)):
                    fl = sc[b] < tau[s]
                    dr = fl.mean()
                    cb = correct[b]
                    r[f"ATC{s}_DR"] = dr
                    r[f"ATC{s}_missed"] = float((~fl & ~cb).mean())
                    r[f"ATC{s}_false_alarm"] = float((fl & cb).mean())
                    a_u = cb[~fl].mean() if (~fl).any() else 0.0
                    a_f = cb[fl].mean() if fl.any() else 0.0
                    vu, vf = atc_v[s]
                    r[f"ATC{s}_calib"] = float((1 - dr) * (1 - vu) + dr * (0 - vf))
                    r[f"ATC{s}_invisible"] = float((1 - dr) * (vu - a_u) + dr * (vf - a_f))
                # COT / COTT
                Pb = P[b]
                c_true = costs_with_labels(Pb, y[b])
                c_pi0 = cot_costs(Pb, pi0, rng)
                r["COT_cost_argmax"] = float((1 - m1[b]).mean())
                r["COT_cost_true"] = float(c_true.mean())
                r["COT_cost_pi0"] = float(c_pi0.mean())
                r["COTT_A1"] = float(1 - ((1 - m1[b]) >= t_cott).mean())
                r["COTT_A2"] = float(1 - (c_true >= t_cott).mean())
                r["COTT_A3"] = float(1 - (c_pi0 >= t_cott).mean())
                r["TV_pred_pi0"] = float(0.5 * np.abs(np.bincount(Pb.argmax(1), minlength=K) / len(b) - pi0).sum())
                r["TV_true_pi0"] = float(0.5 * np.abs(np.bincount(y[b], minlength=K) / len(b) - pi0).sum())
                r["NN"], r["NN_U"], r["NN_D"] = nn_parts(P_raw[b])
                rows.append(r)
        print(f"  {ds} {model} {f}: done", flush=True)
    return pd.DataFrame(rows)


def run():
    os.makedirs(OUT, exist_ok=True)
    folds = dv.unbiased_units().index
    blocks = sorted({(d, m) for d, m, _ in folds})
    for ds, model in blocks:
        path = f"{OUT}/{ds}__{model}.csv"
        if os.path.exists(path):
            print(f"skip {ds} {model} (exists)", flush=True)
            continue
        print(f"run {ds} {model}", flush=True)
        df = run_block(ds, model, folds)
        if df is None or df.empty:
            print(f"  no data for {ds} {model}", flush=True)
            continue
        df.to_csv(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)   # atomic: a killed run never leaves a partial block


def summary():
    import glob
    r = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f"{OUT}/*.csv"))])
    print("blocks:", r.groupby(["Dataset", "Model"]).ngroups, " folds:", r.groupby(["Dataset", "Model", "fold"]).ngroups)
    d = pd.DataFrame({"Dataset": r.Dataset, "Model": r.Model,
                      "scheme": np.where(r.scheme == "fold", "fold", r.scheme + r.N.astype(str))})
    d["AC err"] = r.conf - r.acc
    d["AC calib"], d["AC invisible"] = r.AC_calib, r.AC_invisible
    for s in ("MC", "NE"):
        d[f"ATC-{s} err"] = (1 - r[f"ATC{s}_DR"]) - r.acc
        d[f"ATC-{s} missed"], d[f"ATC-{s} false alarm"] = r[f"ATC{s}_missed"], r[f"ATC{s}_false_alarm"]
        d[f"ATC-{s} calib"], d[f"ATC-{s} invisible"] = r[f"ATC{s}_calib"], r[f"ATC{s}_invisible"]
    d["COT err"] = (1 - r.COT_cost_pi0) - r.acc
    d["COT d_err"] = r.COT_cost_true - r.COT_cost_argmax
    d["COT d_spur"] = r.COT_cost_pi0 - r.COT_cost_true
    a0 = 1 - r.ATCMC_DR
    d["COTT err"] = r.COTT_A3 - r.acc
    d["COTT thr"] = r.COTT_A1 - a0
    d["COTT d_err"] = r.COTT_A1 - r.COTT_A2
    d["COTT d_spur"] = r.COTT_A2 - r.COTT_A3
    d["TV pred"], d["TV true"] = r.TV_pred_pi0, r.TV_true_pi0
    d["NN"], d["NN U"], d["NN D"] = r.NN, r.NN_U, r.NN_D
    d["acc"] = r.acc
    # signed means: per block, then over blocks
    blk = d.groupby(["scheme", "Dataset", "Model"]).mean().groupby("scheme").mean()
    order = [s if n is None else f"{s}{n}" for s, n in SETTINGS]
    pd.set_option("display.width", 250)
    for cols in (["acc", "AC err", "AC calib", "AC invisible", "ATC-NE err", "ATC-NE missed", "ATC-NE false alarm",
                  "ATC-NE calib", "ATC-NE invisible"],
                 ["COT err", "AC err", "COT d_err", "COT d_spur", "COTT err", "ATC-MC err", "COTT thr", "COTT d_err",
                  "COTT d_spur"],
                 ["TV pred", "TV true", "NN", "NN U", "NN D"]):
        print(blk.reindex(order)[cols].round(3).to_string(), "\n")
    # mean absolute errors and how much of AC's overconfidence COT's error-driven term removes
    absd = d.assign(**{c: d[c].abs() for c in ["AC err", "ATC-NE err", "ATC-MC err", "COT err", "COTT err"]})
    print("MAE:\n", absd.groupby(["scheme", "Dataset", "Model"])[["AC err", "ATC-MC err", "ATC-NE err", "COT err",
                                                                    "COTT err"]].mean().groupby("scheme").mean()
          .reindex(order).round(3).to_string())


# ----------------------------------------------------------------------------
# Number quoted in the paper (Sec. "Where the Estimation Error Comes From")
# ----------------------------------------------------------------------------
def true_mix_mae():
    """MAE of COT and COTT with the labels of each batch in place of the training label mix, per setting. This is a
    diagnostic, not an estimator: it shows what the label-mix correction is worth when the label mix is known."""
    import glob
    r = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f"{OUT}/*.csv"))])
    r["setting"] = np.where(r.scheme == "fold", "fold", r.scheme + r.N.astype(str))
    err = pd.DataFrame({"setting": r.setting, "Dataset": r.Dataset, "Model": r.Model,
                        "COT": ((1 - r.COT_cost_true) - r.acc).abs(), "COTT": (r.COTT_A2 - r.acc).abs(),
                        "COT, training mix": ((1 - r.COT_cost_pi0) - r.acc).abs(),
                        "COTT, training mix": (r.COTT_A3 - r.acc).abs()})
    t = err.groupby(["setting", "Dataset", "Model"]).mean().groupby("setting").mean()
    return t.reindex([s if n is None else f"{s}{n}" for s, n in SETTINGS])


if __name__ == "__main__":
    if sys.argv[1:] == ["summary"]:
        summary()
    elif sys.argv[1:] == ["truemix"]:
        print(true_mix_mae().round(3).to_string())
    else:
        run()
