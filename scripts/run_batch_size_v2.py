"""Small-batch accuracy estimation on the current 14 blocks (batch sizes 10-100; original mix, Dirichlet(1), single class).

Re-uses experiments.batch_size (the label-shift pipeline with the batch size swept). Module globals are patched at
import time so that spawned workers see them too. Part files go to figures/batch_size_v2_parts; the merged rows to
figures/batch_size_v2_rows.csv.

    PYTHONPATH=. python scripts/run_batch_size_v2.py
"""
import multiprocessing as mp
import os

import pandas as pd

import experiments.batch_size as bs
from experiments.ranking_analysis import CLASSIFICATION, CLASSIFIERS
from utils import is_excluded_block

SIZES = [10, 25, 50, 100]
bs.SCHEMES = ["iid", "dir1", "k1"]
bs.PARTS = "figures/batch_size_v2_parts"
OUT = "figures/batch_size_v2_rows.csv"


def job(block):
    ds, m = block
    if os.path.exists(f"{bs.PARTS}/{ds}_{m}_n{'_'.join(map(str, SIZES))}.csv"):
        return block, "cached"
    return block, bs.run_block_sizes(ds, m, SIZES)


if __name__ == "__main__":
    os.makedirs(bs.PARTS, exist_ok=True)
    todo = [(ds, m) for ds in CLASSIFICATION for m in CLASSIFIERS if not is_excluded_block(ds, m)]
    todo.sort(key=lambda b: b[0] != "ImageNet")
    with mp.get_context("spawn").Pool(6, maxtasksperchild=1) as pool:
        for block, res in pool.imap_unordered(job, todo):
            print(f"[batch_size_v2] done {block}: {res}", flush=True)
    parts = [pd.read_csv(f"{bs.PARTS}/{f}") for f in sorted(os.listdir(bs.PARTS)) if f.endswith(".csv")]
    pd.concat(parts, ignore_index=True).to_csv(OUT, index=False)
    print("written", OUT)
