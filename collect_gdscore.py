"""GdScore (Xie et al., TMLR 2025) as published, for every fold. Run on the GPU machine (needs the trained classifiers
and the datasets).

The local analysis approximates GdScore from the stored softmax outputs and the 256-d random projection of the
head-input features (uae_stats.gdscore), with the classifier in evaluation mode. That differs from the published
score in two ways: the L_p norm (p = 0.3) of the gradient is not preserved by the projection, and the reference
implementation runs the classifier in training mode (batch statistics in the normalisation layers, dropout on).
This script computes, on the same inputs and the same batches:

    gd_train   the published score: training mode, gradient of the cross-entropy loss with pseudo-labels with respect
               to the weights of the final linear layer by backpropagation, L_p norm, mean over batches of GD_BATCH
    gd_eval    the same in evaluation mode with the unprojected head inputs (closed form (P - Y)^T H / N)
    gd_proj    the local approximation (evaluation mode, projected head inputs)

-> figures/gdscore_stats.csv, one row per (dataset, model, fold). experiments/ts_baselines.py uses gd_train for the
whole-fold results when this file is present; the three columns together say how good the approximation is.

The inputs of a fold are the ones of the stored softmax dumps (same seeded subsample of SAMPLE_CAP inputs), reduced by
the split of experiments/calibration_base.py: the in-distribution test fold without the calibration base, the
synthetic folds with the calibration base only.

--save-features additionally stores the unprojected head inputs of every input (float16) under
data/features_full/<model>/<dataset>/<fold>.npz, which the exact score on re-drawn small batches would need
(about 8 MB per fold for a ResNet-50).

    python collect_gdscore.py [--datasets CCT PACS ...] [--models resnet vit] [--save-features]
"""
import argparse
import copy
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from experiments.ranking_analysis import CLASSIFICATION as CLASSIF
from experiments.calibration_base import keep as split_keep
from features import _final_linear
from uae_stats import GDSCORE_P, GDSCORE_T, projection_matrix
from utils import SYNTHETIC_SHIFTS

# as in collect_softmax_stats.py (checked in collect()), so that the inputs are those of the stored dumps
BATCH, SAMPLE_CAP, PROJ_DIM, SEED = 16, 2000, 256, 0
MODELS = ["resnet", "vit"]
GD_BATCH = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = "figures/gdscore_stats.csv"
FULL_DIR = "data/features_full"


def _pseudo_labels(P, gen):
    """Predicted class where the confidence is at least GDSCORE_T, a uniformly random class otherwise."""
    conf, pseudo = P.max(1)
    low = conf < GDSCORE_T
    pseudo = pseudo.clone()
    pseudo[low] = torch.randint(0, P.shape[1], (int(low.sum()),), generator=gen).to(pseudo.device)
    return pseudo


def _norm(G):
    return float(torch.norm(G.double(), p=GDSCORE_P))


def _fold_inputs(loader, ds, fold):
    """Inputs, labels and dataset indices of the fold: the seeded subsample of the softmax dumps, then the split."""
    n = len(loader.dataset)
    chosen = None
    if n > SAMPLE_CAP:
        chosen = set(np.random.default_rng(SEED).choice(n, SAMPLE_CAP, replace=False).tolist())
    xs, ys, ids, pos = [], [], [], 0
    for data in loader:
        b = data[0].shape[0]
        sel = [i for i in range(b) if chosen is None or pos + i in chosen]
        pos += b
        if sel:
            xs.append(data[0][sel].cpu())
            ys.append(np.asarray(data[1])[sel])
            ids.append((np.asarray(data[2]) if len(data) > 2 else np.full(b, -1))[sel])
    if not xs:
        return None, None, None
    X, y, idx = torch.cat(xs), np.concatenate(ys), np.concatenate(ids)
    m = np.asarray(split_keep(ds, fold, idx), dtype=bool)
    return X[torch.from_numpy(m)], y[m], idx[m]


def _scores(net, X, proj, gen):
    """(gd_train, gd_eval, gd_proj, H) on shuffled batches of GD_BATCH inputs; H = unprojected head inputs (eval)."""
    lin = _final_linear(net)
    order = torch.randperm(len(X), generator=gen)
    parts = [order[i:i + GD_BATCH] for i in range(0, len(order), GD_BATCH)]
    parts = [p for p in parts if len(p) >= GD_BATCH // 2] or [order]
    cap = {}
    handle = lin.register_forward_hook(lambda m, inp, out: cap.__setitem__("h", inp[0].detach()))
    R = torch.from_numpy(proj).float().to(DEVICE) if proj is not None else None
    state = copy.deepcopy(net.state_dict())   # training-mode forwards update the running statistics
    tr, ev, pr = [], [], []
    H = torch.zeros(len(X), lin.in_features, dtype=torch.float16)
    try:
        for p in parts:
            x = X[p].to(DEVICE)
            # evaluation mode: closed form of the gradient of the final linear layer
            net.eval()
            with torch.no_grad():
                out = net(x)
                out = out[1] if isinstance(out, list) else out
                P = F.softmax(out.float(), 1)
                h = cap["h"].reshape(len(p), -1).float()
                pseudo = _pseudo_labels(P, gen)
                Rm = P.clone()
                Rm[torch.arange(len(p)), pseudo] -= 1.0
                ev.append(_norm(Rm.T @ h / len(p)))
                if R is not None:
                    pr.append(_norm(Rm.T @ (h @ R) / len(p)))
                H[p] = h.cpu().half()
            # training mode, by backpropagation, as in the reference implementation
            net.train()
            net.zero_grad(set_to_none=True)
            with torch.enable_grad():
                out = net(x)
                out = out[1] if isinstance(out, list) else out
                with torch.no_grad():
                    pseudo = _pseudo_labels(F.softmax(out.float(), 1), gen)
                F.cross_entropy(out.float(), pseudo).backward()
            tr.append(_norm(lin.weight.grad))
            net.zero_grad(set_to_none=True)
    finally:
        handle.remove()
        net.load_state_dict(state)
        net.eval()
    return float(np.mean(tr)), float(np.mean(ev)), (float(np.mean(pr)) if pr else np.nan), H.numpy()


def collect(datasets=CLASSIF, models=MODELS, save_features=False):
    import collect_softmax_stats as css   # imported here: needs the testbeds, which exist on the GPU machine only
    from eval_detectors import IMAGENET_TESTBEDS, TESTBEDS
    assert (css.SAMPLE_CAP, css.PROJ_DIM, css.SEED) == (SAMPLE_CAP, PROJ_DIM, SEED)
    os.makedirs("figures", exist_ok=True)
    rows = []
    for ds in datasets:
        ctor = TESTBEDS.get(ds) or IMAGENET_TESTBEDS.get(ds)
        if ctor is None:
            continue
        for model in models:
            gen = torch.Generator().manual_seed(SEED)
            for mode in ["normal"] + SYNTHETIC_SHIFTS:
                try:
                    bench = ctor(model=model, mode=mode, batch_size=BATCH)
                except Exception as e:
                    print(f"[skip] {ds}/{model}/{mode}: {e}", flush=True)
                    continue
                net = bench.classifier.to(DEVICE).eval()
                for p in net.parameters():
                    p.requires_grad_(True)
                loaders = {}
                if mode == "normal":
                    loaders.update(bench.ind_val_loader())
                    loaders.update(bench.ind_test_loader())
                loaders.update(bench.ood_loaders())
                for fold, loader in loaders.items():
                    X, y, idx = _fold_inputs(loader, ds, fold)
                    if X is None or len(X) == 0:
                        continue
                    d = _final_linear(net).in_features
                    proj = projection_matrix(d, PROJ_DIM, SEED)
                    tr, ev, pr, H = _scores(net, X, proj, gen)
                    rows.append({"Dataset": ds, "Model": model, "fold": fold, "N": len(X),
                                 "gd_train": tr, "gd_eval": ev, "gd_proj": pr})
                    if save_features:
                        out = os.path.join(FULL_DIR, model, ds)
                        os.makedirs(out, exist_ok=True)
                        np.savez_compressed(os.path.join(out, f"{fold}.npz"), h=H, idx=idx.astype(np.int64),
                                            y=y.astype(np.int32))
                print(f"[done] {ds}/{model}/{mode}", flush=True)
                _merge_save(rows, OUT, {(r["Dataset"], r["Model"]) for r in rows})
    print(f"GdScore -> {OUT} ({len(rows)} rows)", flush=True)


def _merge_save(new_rows, path, done):   # no rounding: the scores span many orders of magnitude
    new = pd.DataFrame(new_rows)
    if os.path.exists(path):
        old = pd.read_csv(path)
        old = old[[(d, m) not in done for d, m in zip(old["Dataset"], old["Model"])]]
        new = pd.concat([new, old], ignore_index=True)
    new.to_csv(path, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=CLASSIF)
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--save-features", action="store_true")
    a = ap.parse_args()
    try:
        torch.multiprocessing.set_start_method("spawn")
    except RuntimeError:
        pass
    collect(a.datasets, a.models, a.save_features)
