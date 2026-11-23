"""Batch-level view of the label-bias stress test: predicted vs true accuracy of every class-biased batch.

    python -m experiments.label_bias_diagnosis      (after label_shift's inputs exist: figures/perfold_tables.pkl)

Re-runs label_shift.run_block for a few (dataset, model) blocks while recording, for every (natural-shift fold,
scheme, method), the per-batch predicted and true accuracy (label_shift itself only stores fold-level summaries).
Synthetic shifts are calibration data only and are not shown. Points are coloured by natural-shift fold, so the figure
separates a class-mix effect shared by every label-blind method (iWildCam: all points of a fold sit at one height, far
from the diagonal) from a fold-level estimation error (ImageNet: a fold's batches sit off the diagonal as a group).

Writes OODDetectorsAreUAE/figures/label_bias_diagnosis.pdf and figures/label_bias_diagnosis.png.
"""
import os
import pickle

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import experiments.label_shift as L

BLOCKS = [("IWildCam", "resnet", "iWildCam / ResNet"), ("ImageNet", "resnet", "ImageNet / ResNet"),
          ("ImageNet", "vit", "ImageNet / ViT")]
METHODS = [("Ours (DR)", "Ours (DR)"), ("Oracle (fold accuracy)", "Label-blind oracle"), ("ATC-MC", "ATC-MC"),
           ("NuclearNorm", "Nuclear Norm"), ("COT", "COT"), ("MaNo (Taylor)", "MaNo (Taylor)")]
BIASED = ["dir1", "dir01", "k5", "k2", "k1", "hard", "easy"]
FOLD_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cd6", "#eda100"]
OUT_FIG = "OODDetectorsAreUAE/figures"


def capture(ds, model, tables):
    """label_shift rows for one block, each with the per-batch 'pred' and 'true' arrays attached."""
    cap = []
    orig = L._corr

    def corr(a, b):
        cap.append((np.asarray(a, float).copy(), np.asarray(b, float).copy()))
        return orig(a, b)

    L._corr = corr
    try:
        rows, _ = L.run_block(ds, model, tables, np.random.default_rng(L.SEED), categories=("Organic",))
    finally:
        L._corr = orig
    assert len(rows) == len(cap)
    for r, (p, t) in zip(rows, cap):
        r["pred"], r["true"] = p, t
    return rows


def run():
    tables = pickle.load(open(L.CACHE, "rb"))
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(len(BLOCKS), len(METHODS), figsize=(2.15 * len(METHODS), 2.2 * len(BLOCKS)),
                             sharex=True, sharey=True)
    rng = np.random.default_rng(0)
    for i, (ds, model, label) in enumerate(BLOCKS):
        rows = [r for r in capture(ds, model, tables) if r["scheme"] in BIASED]
        print(f"[label_bias_diagnosis] {ds}/{model}: {len(rows)} rows", flush=True)
        for j, (m, mlabel) in enumerate(METHODS):
            ax = axes[i, j]
            rr = [r for r in rows if r["Method"] == m]
            for c, fold in enumerate(sorted({r["fold"] for r in rr})):
                sub = [r for r in rr if r["fold"] == fold]
                T = np.concatenate([r["true"] for r in sub])
                P = np.clip(np.concatenate([r["pred"] for r in sub]), 0, 1)
                k = rng.choice(len(T), min(len(T), 900), replace=False)
                ax.scatter(T[k], P[k], s=3, alpha=0.35, c=FOLD_COLOURS[c % len(FOLD_COLOURS)], rasterized=True,
                           label=fold if j == 0 else None)
            T = np.concatenate([r["true"] for r in rr])
            P = np.clip(np.concatenate([r["pred"] for r in rr]), 0, 1)
            ax.plot([0, 1], [0, 1], "k--", lw=0.7)
            ax.set_title(f"{mlabel}\nMAE {np.abs(P - T).mean():.3f}  bias {(P - T).mean():+.3f}", fontsize=7)
            if j == 0:
                ax.set_ylabel(f"{label}\npredicted batch accuracy")
            if i == len(BLOCKS) - 1:
                ax.set_xlabel("true batch accuracy")
    for i in range(len(BLOCKS)):
        axes[i, 0].legend(frameon=False, fontsize=6, loc="upper left", markerscale=3)
    fig.tight_layout()
    os.makedirs(OUT_FIG, exist_ok=True)
    fig.savefig(f"{OUT_FIG}/label_bias_diagnosis.pdf", bbox_inches="tight", dpi=150)
    fig.savefig("figures/label_bias_diagnosis.png", dpi=95, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT_FIG}/label_bias_diagnosis.pdf")


if __name__ == "__main__":
    matplotlib.use("Agg")
    run()
