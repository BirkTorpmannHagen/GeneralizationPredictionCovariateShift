"""
Sample-size requirements: how does each estimator's error depend on the batch size?

Re-runs the label-shift pipeline (experiments/label_shift.py) with the batch size swept over BATCH_SIZES and the
class mix fixed to the original one ("iid") plus mild label shift ("dir1"). Statistics whose value depends on the
number of samples (Nuclear Norm, COT, MaNo, Dispersion, MDE) are calibrated at the batch size they are evaluated at,
exactly as in label_shift; our detection rate is an unbiased per-sample average and keeps its fold-level map.

Two error targets per batch:
  MAE      : |predicted - accuracy of that batch|  (what a monitor sees; contains binomial sampling noise)
  MAE_fold : |predicted - accuracy of the fold the batch was drawn from|  (the underlying performance)
The label-blind oracle (fold accuracy) bounds the first from below.

Outputs figures/batch_size_rows.csv and, via summarise(), figures/batch_size_summary.csv.
"""
import os

import numpy as np
import pandas as pd

import experiments.label_shift as ls
from experiments.ranking_analysis import CLASSIFICATION, CLASSIFIERS

BATCH_SIZES = [10, 25, 50, 100, 250, 500, 1000]
SCHEMES = ["iid", "dir1"]
N_REP = 30
OUT = f"{ls.FIG}/batch_size_rows.csv"
MAIN = ["Oracle (fold accuracy)", "Ours (DR)", "COT", "NuclearNorm", "LabelShiftL1", "MaNo", "MaNo (Taylor)",
        "Dispersion", "ATC (regressed)", "ATC-MC", "MDE", "DoC", "AC"]


def _memo(fn):
    """Cache the most recent (dataset, model) only: softmax dumps of large blocks (ImageNet) are big."""
    cache = {}

    def wrapped(*args):
        key = args[:2]
        if key not in cache:
            cache.clear()
            cache[key] = fn(*args)
        return cache[key]
    return wrapped


def run(datasets=CLASSIFICATION, models=CLASSIFIERS, batch_sizes=BATCH_SIZES, out=OUT):
    import pickle
    with open(ls.CACHE, "rb") as fh:
        tables = pickle.load(fh)
    # load each block's per-sample data once, not once per batch size
    if not getattr(ls._load_block, "_memoised", False):
        ls._load_block = _memo(ls._load_block)
        ls._softmax_block = _memo(ls._softmax_block)
        ls._load_block._memoised = True
    ls.SCHEMES, ls.N_REP = SCHEMES, N_REP
    rows = []
    for ds in datasets:
        for m in models:
            for n in batch_sizes:
                ls.N_BATCH = n
                rng = np.random.default_rng(ls.SEED)
                try:
                    r, _ = ls.run_block(ds, m, tables, rng)
                except Exception as e:  # missing block / data: report and continue
                    print(f"[batch_size] {ds}/{m} n={n}: skipped ({e})", flush=True)
                    break
                for x in r:
                    x["batch_size"] = n
                rows += r
                print(f"[batch_size] {ds}/{m} n={n}: {len(r)} rows", flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)  # checkpoint after each block
    rows = pd.DataFrame(rows)
    rows.to_csv(out, index=False)
    return rows


PARTS = f"{ls.FIG}/batch_size_parts"


def _run_one(block):
    import matplotlib
    matplotlib.use("Agg")
    ds, m = block
    path = f"{PARTS}/{ds}_{m}.csv"
    rows = run([ds], [m], out=path + ".tmp")
    if len(rows):
        os.replace(path + ".tmp", path)  # a part file exists only for a finished block
    return block, len(rows)


def run_parallel(datasets=CLASSIFICATION, models=CLASSIFIERS, n_procs=6):
    """One (dataset, model) block per worker; results are identical to run() because every
    (block, batch size) uses its own fixed seed. Blocks with a finished part file are skipped."""
    import multiprocessing as mp
    os.makedirs(PARTS, exist_ok=True)
    todo = [(ds, m) for ds in datasets for m in models if not os.path.exists(f"{PARTS}/{ds}_{m}.csv")]
    # biggest blocks first so they do not end up as the tail
    todo.sort(key=lambda b: b[0] != "ImageNet")
    with mp.get_context("spawn").Pool(n_procs, maxtasksperchild=1) as pool:
        for (ds, m), n in pool.imap_unordered(_run_one, todo):
            print(f"[batch_size] done {ds}/{m}: {n} rows", flush=True)
    parts = [pd.read_csv(f"{PARTS}/{f}") for f in sorted(os.listdir(PARTS)) if f.endswith(".csv")]
    rows = pd.concat(parts, ignore_index=True)
    rows.to_csv(OUT, index=False)
    return rows


def summarise(rows=None):
    """Block-mean MAE per (scheme, category, batch size, method), averaged over the (Dataset, Model) blocks,
    plus the smallest batch size at which each method reaches the error our estimator has at n=100."""
    rows = pd.read_csv(OUT) if rows is None else rows
    rows = rows[rows["category"] != "InD"]
    blk = rows.groupby(["scheme", "category", "batch_size", "Dataset", "Model", "Method"])[["MAE", "MAE_fold"]].mean()
    summ = blk.groupby(["scheme", "category", "batch_size", "Method"]).mean().reset_index()
    # "All": fold-weighted within each block (as in the label-shift and ranking tables), then mean over blocks
    allcat = rows.groupby(["scheme", "batch_size", "Dataset", "Model", "Method"])[["MAE", "MAE_fold"]].mean() \
        .groupby(["scheme", "batch_size", "Method"]).mean().reset_index().assign(category="All")
    summ = pd.concat([summ, allcat], ignore_index=True)
    summ.to_csv(f"{ls.FIG}/batch_size_summary.csv", index=False)
    return summ


# Same method -> colour/style mapping as the label-shift figure (experiments/label_shift.paper_assets).
FIG_METHODS = ["Ours (DR)", "NuclearNorm", "COT", "MaNo", "Dispersion", "ATC-MC", "MDE"]
FIG_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cd6", "#b08ad6", "#3fb3c4", "#eda100", "#e87ba4"]
FIG_STYLES = ["-", "--", "-.", (0, (3, 1, 1, 1)), (0, (3, 1)), (0, (1, 1)), ":", (0, (5, 1))]


def figure(summ=None, name="batch_size"):
    """MAE against batch size (log axis) on natural shifts, averaged over (Dataset, Model) blocks.
    Synthetic shifts are calibration data only and are not evaluated.
    Error is against each batch's own accuracy; the label-blind oracle (shaded) is the floor set by sampling noise.
    (a) original class mix; (b) Dirichlet(1) class mix."""
    import matplotlib.pyplot as plt
    from experiments.paper_figures import _save
    summ = pd.read_csv(f"{ls.FIG}/batch_size_summary.csv") if summ is None else summ
    summ = summ[summ["category"] == "Organic"]
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.5), sharey=True)
    panels = [("iid", "MAE", "(a) Original class mix"),
              ("dir1", "MAE", "(b) Dirichlet $\\alpha{=}1$ class mix")]
    for ax, (sch, col, title) in zip(axes, panels):
        d = summ[summ["scheme"] == sch]
        if col == "MAE":
            orc = d[d["Method"] == "Oracle (fold accuracy)"].sort_values("batch_size")
            ax.fill_between(orc["batch_size"], 0, orc[col], color="#e4e3df", lw=0, label="Label-blind oracle")
        for k, m in enumerate(FIG_METHODS):
            y = d[d["Method"] == m].sort_values("batch_size")
            if y.empty:
                continue
            ax.plot(y["batch_size"], y[col], color=FIG_COLORS[k], ls=FIG_STYLES[k], marker="o", ms=3, lw=1.4,
                    label=ls.METHOD_TEX[m].replace("$^\\ddagger$", ""))
        ax.set_xscale("log")
        bs = sorted(d["batch_size"].unique())
        ax.set_xticks(bs)
        ax.set_xticklabels([str(b) for b in bs], fontsize=7)
        ax.minorticks_off()
        ax.set_xlabel("Batch size")
        ax.set_ylim(0, None)
        ax.grid(color="#e4e3df", lw=0.6)
        ax.set_title(title, fontsize=8, loc="left")
    axes[0].set_ylabel("MAE (natural shifts)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.24))
    fig.tight_layout()
    _save(fig, name)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    run_parallel()
    figure(summarise())


def run_block_sizes(ds, m, sizes):
    """One (block, set of batch sizes) job writing its own part file, for splitting a slow block across cores.
    Identical results to run(): every (block, batch size) uses its own fixed seed."""
    import matplotlib
    matplotlib.use("Agg")
    tag = "_".join(str(n) for n in sizes)
    path = f"{PARTS}/{ds}_{m}_n{tag}.csv"
    rows = run([ds], [m], batch_sizes=sizes, out=path + ".tmp")
    if len(rows):
        os.replace(path + ".tmp", path)
    return path
