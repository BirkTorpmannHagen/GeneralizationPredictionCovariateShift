"""Keeps the inputs that calibrate apart from the inputs that are tested.

The maps from a statistic to accuracy are fitted on synthetic shifts. In every collection so far these are transforms
of in-distribution test inputs, so the test fold is split by input: the inputs whose shifted copies are used for
calibration (the calibration base) are removed from ind_test, and no shifted copy of a remaining test input is used.
Thresholds, temperatures and reference accuracies come from ind_val as before.

    dataset      calibration base                                        ind_test keeps
    ImageNet     the first 5000 test inputs (all synthetic folds)        index >= 5000
    DomainNet    4992 test inputs, listed in domainnet_calibration_base  every other test input
    all others   a fixed pseudo-random half of the test inputs           the other half

A synthetic input keeps the index of the clean input it was made from, which is what makes the split possible. For
DomainNet the synthetic folds are numbered within their own subset; the list maps that numbering to test indices and
was recovered by matching the mildest synthetic fold (fog, lowest intensity) to the test fold in detector-score space
(unique nearest neighbour within the class for all 4992 inputs, same result for both architectures up to 3 inputs).

Every reader of per-sample data goes through keep() (utils.load_data for the detector CSVs, load_npz() for the softmax
and feature dumps), so no analysis sees an unsplit fold.

    PYTHONPATH=. python -m experiments.calibration_base        # verify the split on the data, exit code 1 on failure
"""
import os
import sys

import numpy as np
import pandas as pd

from utils import SYNTHETIC_SHIFTS

IMAGENET_BASE = 5000          # synthetic folds of ImageNet are shifts of the first 5000 test inputs
UNSPLIT = ("Polyp",)          # segmentation, not part of the benchmark
_DOMAINNET = os.path.join(os.path.dirname(__file__), "domainnet_calibration_base.csv")
_cache = {}


class CalibrationBaseError(RuntimeError):
    pass


def is_synthetic(fold):
    return str(fold).split("_")[0] in SYNTHETIC_SHIFTS


def _domainnet_base():
    if "dn" not in _cache:
        _cache["dn"] = pd.read_csv(_DOMAINNET).sort_values("pos")["test_idx"].to_numpy(np.int64)
    return _cache["dn"]


def in_base_half(idx):
    """Fixed pseudo-random half of the indices (a multiplicative hash, so it depends on the index alone)."""
    h = (np.asarray(idx, dtype=np.int64).astype(np.uint64) * np.uint64(2654435761)) % np.uint64(2 ** 32)
    return (h >> np.uint64(15)) % np.uint64(2) == 0


def keep(ds, fold, idx):
    """Boolean mask over the inputs of a fold: False for test inputs that belong to the calibration base and for
    synthetic inputs made from a retained test input."""
    idx = np.asarray(idx)
    every = np.ones(len(idx), bool)
    if ds in UNSPLIT:
        return every
    synthetic = is_synthetic(fold)
    if fold != "ind_test" and not synthetic:
        return every
    idx = idx.astype(np.int64)
    if ds == "ImageNet":
        if synthetic and len(idx) and idx.max() >= IMAGENET_BASE:
            raise CalibrationBaseError(f"ImageNet/{fold}: synthetic input beyond the first {IMAGENET_BASE} test inputs")
        return every if synthetic else idx >= IMAGENET_BASE
    if ds == "DomainNet":
        if synthetic and len(idx) and idx.max() >= len(_domainnet_base()):
            raise CalibrationBaseError(f"DomainNet/{fold}: synthetic input outside the listed calibration base")
        return every if synthetic else ~np.isin(idx, _domainnet_base())
    base = in_base_half(idx)
    return base if synthetic else ~base


def split_frame(ds, df):
    """Rows of a per-sample frame (columns fold, idx) that survive the split."""
    if ds in UNSPLIT:
        return df
    if "idx" not in df.columns:
        raise CalibrationBaseError(f"{ds}: per-sample data without input indices cannot be split")
    mask = np.ones(len(df), bool)
    folds = df["fold"].to_numpy()
    idx = df["idx"].to_numpy()
    for f in pd.unique(folds):
        if f == "ind_test" or is_synthetic(f):
            rows = folds == f
            mask[rows] = keep(ds, f, idx[rows])
    return df[mask]


def load_npz(path, ds, fold=None):
    """A per-sample dump (softmax or features) with the split applied: {array name: array}."""
    fold = os.path.basename(path)[:-4] if fold is None else fold
    z = np.load(path)
    if "idx" not in z.files:
        raise CalibrationBaseError(f"{path}: dump without input indices cannot be split")
    k = keep(ds, fold, z["idx"])
    return {name: z[name][k] for name in z.files}


def base_test_indices(ds, synthetic_idx):
    """Test indices of the clean inputs behind the synthetic inputs with the given indices."""
    synthetic_idx = np.asarray(synthetic_idx, dtype=np.int64)
    return _domainnet_base()[synthetic_idx] if ds == "DomainNet" else synthetic_idx


def check(ds, folds):
    """folds: {fold: (index, label)} after the split. Returns (retained test inputs, calibration base inputs,
    retained test inputs that are also in the base)."""
    test = set(np.asarray(folds["ind_test"][0], dtype=np.int64).tolist()) if "ind_test" in folds else set()
    base = set()
    for f, (idx, _) in folds.items():
        if is_synthetic(f):
            base |= set(base_test_indices(ds, idx).tolist())
    return len(test), len(base), len(test & base)


def report():
    """Verifies on the data that no retained test input has a shifted copy among the calibration folds, for the softmax
    dumps and for the CSVs of every detector, and that the base inputs carry the labels of the test fold."""
    from experiments.label_shift import DSDS, SOFTMAX_DIR
    from utils import _read_feature_csv, is_excluded_block, load_data
    rows = []
    for model in sorted(os.listdir(SOFTMAX_DIR)):
        if not os.path.isdir(os.path.join(SOFTMAX_DIR, model)):
            continue
        for ds in sorted(os.listdir(os.path.join(SOFTMAX_DIR, model))):
            d = os.path.join(SOFTMAX_DIR, model, ds)
            if not os.path.isdir(d) or is_excluded_block(ds, model) or ds in UNSPLIT:
                continue
            raw_test = np.load(os.path.join(d, "ind_test.npz"))
            folds = {fn[:-4]: load_npz(os.path.join(d, fn), ds) for fn in os.listdir(d) if fn.endswith(".npz")}
            n_test, n_base, leak = check(ds, {f: (z["idx"], z["y"]) for f, z in folds.items()})
            worst, agree = leak, 1.0
            for det in DSDS:
                df = load_data(ds, det, batch_size=1, samples=1, model=model, shift="")
                if not len(df):
                    continue
                f = {k: (g["idx"].to_numpy(), g["class"].to_numpy()) for k, g in df.groupby("fold")}
                worst = max(worst, check(ds, f)[2])
                if det == DSDS[0]:   # the clean source of a base input must carry the same label (full test fold)
                    path = f"data/{model}/feature_data/{ds}_normal_{det}.csv"
                    full = _read_feature_csv(path) if os.path.exists(path) else None
                    if full is not None and (full["fold"] == "ind_test").any():
                        t = full[full["fold"] == "ind_test"].drop_duplicates("idx").set_index("idx")["class"]
                        for k, (idx, y) in f.items():
                            if is_synthetic(k):
                                src = t.reindex(base_test_indices(ds, idx)).to_numpy()
                                ok = ~pd.isna(src)
                                agree = min(agree, float((src[ok] == y[ok]).mean()) if ok.mean() > 0.9 else 0.0)
            rows.append({"Dataset": ds, "Model": model, "test inputs (dump)": n_test, "of": len(raw_test["idx"]),
                         "base inputs (dump)": n_base, "test in base (dump)": leak, "test in base (any source)": worst,
                         "base label agreement": agree})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    bad = out[(out["test in base (any source)"] > 0) | (out["base label agreement"] < 1.0)]
    print(f"\n{len(out) - len(bad)} of {len(out)} benchmark blocks: no test input among the calibration inputs" +
          ("" if bad.empty else "; FAILED: " + ", ".join(f"{r.Dataset}/{r.Model}" for r in bad.itertuples())))
    return out, bad


if __name__ == "__main__":
    _, bad = report()
    sys.exit(0 if bad.empty else 1)
