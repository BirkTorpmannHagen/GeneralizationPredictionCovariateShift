"""Fast equivalent of experiments/pra.collect_re_accuracy_estimation_data (PRE, leave-one-shift-type-out).

Same protocol and the same output schema, but:
  * the detector calibration (threshold, TPR/TNR, the four conditional accuracies) is computed once per
    held-out shift type instead of once per (rate, test fold). It never depended on either. The bootstrap
    estimate of the conditional accuracies (1000 single-row resamples) is replaced by its exact limit
    (the plain conditional mean over the fold), which is the quantity the bootstrap estimates;
  * the per-step pandas work in Simulator.sim (boolean masks, one-row frames, rolling concat + groupby) is a
    numpy loop with running window means;
  * one persistent worker pool per dataset; the feature table reaches the workers by fork (no pickling).

    python -m experiments.pra_fast                     # writes data/<model>/pra_data_fast/<dataset>_pre_results.csv
"""
import os
import zlib
from multiprocessing import Pool, cpu_count

import numpy as np
import pandas as pd
from tqdm import tqdm

from components import OODDetector, Trace
from experiments.pra import _shift_type_of_fold
from experiments.runtime_classification import get_all_ood_detector_data
from rateestimators import ErrorAdjustmentEstimator, SimpleEstimator
from riskmodel import BaseEventTree, DetectorEventTree
from utils import DSD_LUT, SYNTHETIC_SHIFTS, load_data

BINS = 11
N_ITERS = 600
TRACE_LENGTH = 100
OUT_SUBDIR = "pra_data_fast"

_G = {}  # shared with forked workers: fold arrays per fold, calibration per held-out type


class Calibration:
    """Everything the simulator derives from (feature table, calibration folds); independent of rate and test fold."""

    def __init__(self, df, val_folds):
        train_df = df[df["fold"].isin(val_folds) | (df["fold"] == "ind_val")]
        det = OODDetector(train_df, "val_optimal")
        self.thr, self.hi = float(det.threshold), bool(det.higher_is_ood)
        self.tpr, self.tnr = det.get_likelihood()

        def verdict(x):
            return x > self.thr if self.hi else x < self.thr

        def acc(fold):
            f = [fold] if isinstance(fold, str) else list(fold)
            return float(df[df["fold"].isin(f)]["correct_prediction"].mean())

        def cond(fold, monitor_verdict):
            f = [fold] if isinstance(fold, str) else list(fold)
            g = df[df["fold"].isin(f)]
            m = verdict(g["feature"].to_numpy()) == monitor_verdict
            c = g["correct_prediction"].to_numpy()[m]
            return float(c.mean()) if len(c) else 0.0

        self.val_folds = list(val_folds)
        self.ood_val_acc, self.ind_val_acc = acc(self.val_folds), acc("ind_val")
        self.ind_ndsd_acc, self.ind_dsd_acc = cond("ind_val", False), cond("ind_val", True)
        self.ood_ndsd_acc, self.ood_dsd_acc = cond(self.val_folds, False), cond(self.val_folds, True)
        self.estimator = SimpleEstimator if self.tnr + self.tpr <= 1 else ErrorAdjustmentEstimator


def _simulate(calib, ood_test_fold, feature, correct, ind_feature, ind_correct, rate, n=N_ITERS, L=TRACE_LENGTH):
    """Numpy re-implementation of Simulator.sim + simulate_dsd_accuracy_estimation for one (test fold, rate)."""
    det_tree = DetectorEventTree(calib.tpr, calib.tnr, calib.ind_ndsd_acc, calib.ind_dsd_acc,
                                 calib.ood_ndsd_acc, calib.ood_dsd_acc, estimator=calib.estimator)
    base_tree = BaseEventTree(dsd_tpr=calib.tpr, dsd_tnr=calib.tnr, ood_acc=calib.ood_val_acc,
                              ind_acc=calib.ind_val_acc, estimator=calib.estimator)
    det_tree.rate = rate
    det_tree.update_tree()
    shifted = det_tree.rate_estimator.sample(n, rate)
    trace = Trace(L)
    ood_test_acc = float(correct.mean())
    cols = ["Risk Estimate", "E[f(x)=y]", "E[f(x)=y]_zero_ood", "Accuracy", "ood_pred", "is_ood", "Estimated Rate", "t"]
    steps = [[], []]  # per tree (detector, base): one row of `cols` per step with index > L
    for i in range(n):
        if shifted[i]:
            j = np.random.randint(len(feature)); x, c = feature[j], correct[j]
        else:
            j = np.random.randint(len(ind_feature)); x, c = ind_feature[j], ind_correct[j]
        pred = bool(x > calib.thr) if calib.hi else bool(x < calib.thr)
        trace.update(int(pred))
        if i > L:
            det_tree.update_rate(trace.trace)
            base_tree.update_rate(trace.trace)
            det_rate, base_rate = det_tree.rate, base_tree.rate
            ez_det = (1 - det_rate) * (calib.tnr * calib.ind_ndsd_acc + (1 - calib.tnr) * calib.ind_dsd_acc)
            ez_base = (1 - base_rate) * calib.ind_val_acc
            steps[0].append([det_tree.calculate_risk(det_tree.root), det_tree.calculate_expected_accuracy(det_tree.root),
                             ez_det, c, float(pred), float(shifted[i]), det_rate, i])
            steps[1].append([base_tree.calculate_risk(base_tree.root), base_tree.calculate_expected_accuracy(base_tree.root),
                             ez_base, c, float(pred), float(shifted[i]), base_rate, i])
    rows = []
    for name, arr in zip(("Detector Tree", "Base Tree"), steps):
        a = np.asarray(arr, dtype=float)                      # [m, len(cols)]
        cs = np.vstack([np.zeros((1, a.shape[1])), np.cumsum(a, axis=0)])
        win = (cs[L:] - cs[:-L]) / L                          # mean of every window of L consecutive steps
        win = win[1:]                                         # windows start once more than L results exist
        d = dict(zip(cols, win.mean(axis=0)))
        rate_err = np.abs(win[:, cols.index("Estimated Rate")] - rate).mean()
        acc_err = np.abs(win[:, cols.index("E[f(x)=y]")] - win[:, cols.index("Accuracy")]).mean()
        rows.append({"Tree": name, "t": d["t"], "Risk Estimate": d["Risk Estimate"], "True Risk": np.nan,
                     "E[f(x)=y]": d["E[f(x)=y]"], "E[f(x)=y]_zero_ood": d["E[f(x)=y]_zero_ood"],
                     "Accuracy": d["Accuracy"], "ood_pred": d["ood_pred"], "is_ood": d["is_ood"],
                     "Estimated Rate": d["Estimated Rate"], "ind_acc": calib.ind_val_acc,
                     "ood_val_acc": calib.ood_val_acc, "ood_test_acc": ood_test_acc,
                     "tpr": calib.tpr, "tnr": calib.tnr, "Rate Error": rate_err, "Accuracy Error": acc_err})
    return rows


def _task(args):
    held, test_fold, feature_name = args
    np.random.seed(zlib.crc32(f"{held}|{test_fold}".encode()))  # forked workers share one RNG state; decorrelate tasks (and make runs reproducible)
    calib = _G["calib"][held]
    f, c = _G["arr"][test_fold]
    fi, ci = _G["arr"]["ind_test"]
    out = []
    for rate in np.linspace(0, 1, BINS):
        for r in _simulate(calib, test_fold, f, c, fi, ci, rate):
            r.update({"dsd": feature_name, "rate": rate, "test_set": test_fold, "val_set": ",".join(map(str, calib.val_folds)),
                      "heldout_shift_type": held})
            out.append(r)
    return out


def collect_re_accuracy_estimation_data_fast(prefix="data", n_procs=None, datasets=None, out_subdir=OUT_SUBDIR):
    n_procs = n_procs or max(1, cpu_count() - 1)
    best = get_all_ood_detector_data(batch_size=1, filter_organic=False, filter_best=True)
    for dataset in best["Dataset"].unique()[::-1]:
        if datasets is not None and dataset not in datasets:
            continue
        assert best[best["Dataset"] == dataset]["Model"].unique().shape[0] == 1, "Multiple models found for dataset"
        model = best[best["Dataset"] == dataset]["Model"].unique()[0]
        dsd_acc = best[(best["Dataset"] == dataset) & (best["Model"] == model)]
        if dsd_acc.empty:
            continue
        feature_name = dsd_acc["feature_name"].values[0]
        data = load_data(dataset, DSD_LUT[feature_name], batch_size=1, samples=1000, shift="", model=model)
        if data.empty:
            continue
        all_folds = data["fold"].unique().tolist()
        synthetic = [f for f in all_folds if _shift_type_of_fold(f) in SYNTHETIC_SHIFTS]
        organic = [f for f in all_folds if f not in ("train", "ind_val", "ind_test")
                   and _shift_type_of_fold(f) not in SYNTHETIC_SHIFTS and _shift_type_of_fold(f) != "ind"]
        types = sorted({_shift_type_of_fold(f) for f in synthetic})
        if len(types) < 2:
            print(f"[PRE] {dataset}: <2 synthetic shift types available, skipping")
            continue
        _G["arr"] = {f: (g["feature"].to_numpy(), g["correct_prediction"].to_numpy().astype(float))
                     for f, g in data.groupby("fold")}
        _G["calib"] = {}
        tasks = []
        for held in types:
            cal_folds = [f for f in synthetic if _shift_type_of_fold(f) != held]
            if not cal_folds:
                continue
            _G["calib"][held] = Calibration(data, cal_folds)
            tests = [f for f in synthetic if _shift_type_of_fold(f) == held] + list(organic)
            tasks += [(held, t, feature_name) for t in tests]
        with Pool(n_procs) as pool:   # fork: workers see _G without pickling
            results = list(tqdm(pool.imap_unordered(_task, tasks, chunksize=1), total=len(tasks), desc=f"PRE {dataset}/{model}"))
        df = pd.DataFrame([r for out in results for r in out])
        df["Model"] = model
        out_dir = f"{prefix}/{model}/{out_subdir}/"
        os.makedirs(out_dir, exist_ok=True)
        df.to_csv(f"{out_dir}{dataset}_pre_results.csv")
        print(f"[PRE] {dataset}/{model}: {len(df)} rows -> {out_dir}", flush=True)


if __name__ == "__main__":
    collect_re_accuracy_estimation_data_fast()
