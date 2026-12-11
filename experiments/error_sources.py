"""Sources of estimation error: every natural batch against a clean control batch with the same labels.

For a natural batch B and a batch B_c of in-distribution inputs with the labels of B (same class mix, same size), the
error of any estimator e with respect to the true accuracy a splits exactly into

    e(B) - a(B)  =  [e(B_c) - a(B_c)]  +  [(e(B) - e(B_c)) - (a(B) - a(B_c))]
                     error on clean inputs   missed drop

The first term is what the estimator reports about inputs with nothing wrong at this class mix and batch size; the
second is the part of the accuracy drop caused by the covariate shift that the estimate does not follow. Neither needs
anything method-specific, so both exist for every estimator.

    PYTHONPATH=. python -m experiments.error_sources            # run (resumable, one part file per block)
    PYTHONPATH=. python -m experiments.error_sources summary    # print the block-mean terms
    PYTHONPATH=. python -m experiments.error_sources paper      # tables and figure of the paper

The run repeats the small-batch run of scripts/run_batch_size_v2.py (same seeds, same order of batch sizes) with the
control switched on, so the errors on the natural batches are those of the results table, and adds whole folds.
"""
import multiprocessing as mp
import os
import pickle
import sys

import numpy as np
import pandas as pd

import experiments.batch_size as bs
import experiments.label_shift as ls
from experiments.ranking_analysis import CLASSIFICATION, CLASSIFIERS, EXCLUDED_NATURAL_FOLDS
from utils import is_excluded_block

SIZES = [10, 25, 100]            # 10 first: the first call for a block draws the fold subsets, as in the original run
WHOLE = 0                        # batch_size value of the whole-fold rows
SCHEMES = ["iid", "dir1", "k1"]
PARTS = "figures/error_sources_parts"
OUT = "figures/error_sources_rows.csv"


def _job(block):
    import matplotlib
    matplotlib.use("Agg")
    ds, m = block
    path = f"{PARTS}/{ds}_{m}.csv"
    if os.path.exists(path):
        return block, "cached"
    ls.CONTROL = True
    bs.SCHEMES = SCHEMES
    rows = bs.run([ds], [m], batch_sizes=SIZES, out=path + ".tmp")
    if not len(rows) or set(rows["batch_size"]) != set(SIZES):
        return block, "failed"
    rows = rows[rows["category"].isin(["Organic", "InD"])]
    # whole folds: natural folds only, every map fitted on whole calibration folds
    ls.N_BATCH, ls.SCHEMES = None, ["iid"]
    with open(ls.CACHE, "rb") as fh:
        tables = pickle.load(fh)
    whole, _ = ls.run_block(ds, m, tables, np.random.default_rng(ls.SEED), ls.EVAL_CATEGORIES)
    whole = pd.DataFrame(whole)
    whole["batch_size"] = WHOLE
    pd.concat([rows, whole], ignore_index=True).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)  # a part file exists only for a finished block
    return block, f"{len(rows) + len(whole)} rows"


def run(n_procs=6, blocks=None):
    os.makedirs(PARTS, exist_ok=True)
    todo = blocks or [(ds, m) for ds in CLASSIFICATION for m in CLASSIFIERS if not is_excluded_block(ds, m)]
    todo.sort(key=lambda b: b[0] != "ImageNet")  # biggest blocks first
    with mp.get_context("spawn").Pool(n_procs, maxtasksperchild=1) as pool:
        for block, res in pool.imap_unordered(_job, todo):
            print(f"[error_sources] {block}: {res}", flush=True)
    parts = [pd.read_csv(f"{PARTS}/{f}") for f in sorted(os.listdir(PARTS)) if f.endswith(".csv")]
    rows = pd.concat(parts, ignore_index=True)
    rows.to_csv(OUT, index=False)
    print("written", OUT, len(rows))
    return rows


# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------
B = ["Dataset", "Model"]
PAPER = "OODDetectorsAreUAE"
N_DRAWS = 20000
DETECTORS = ["kNN", "ViM", "Mahalanobis", "Entropy", "MSP", "Energy", "GradNorm", "ReAct", "UniformCE"]
UAE_PER_SAMPLE = ["ATC-NE", "ATC-MC", "ATC-Dist", "ATC-DistCS", "ATC (regressed)", "AC", "DoC"]
NONLINEAR = ["MaNo", "MDE"]       # nonlinear functions of per-sample averages
BATCH_LEVEL = ["COT (native)", "COTT", "COT", "MLLS", "BBSE", "COT-MLLS", "COTT-MLLS", "COT-BBSE", "COTT-BBSE", "NuclearNorm", "LabelShiftL1", "Dispersion",
               "GdScore"]
METHODS = DETECTORS + UAE_PER_SAMPLE + NONLINEAR + BATCH_LEVEL
TEX = {"UniformCE": "Uniform-CE", "ATC (regressed)": "ATC-ER", "COT (native)": "COT", "COT": "COT-ER",
       "NuclearNorm": "Nuclear Norm", "LabelShiftL1": r"Label-marginal $L_1$"}
# (class mix, batch size) of the main table and of the figure; WHOLE = whole folds
MAIN = [("iid", WHOLE), ("iid", 100), ("k1", 100), ("iid", 10)]
REST = [("iid", 25), ("dir1", 100), ("dir1", 25), ("dir1", 10), ("k1", 25), ("k1", 10)]


def load(path=OUT):
    """Natural-shift rows with the two terms of the error of every estimator.

    clean   error of the estimate on the clean control batches (clean_bias)
    missed  bias - clean: the part of the accuracy drop caused by the shift that the estimate does not follow
    drop    accuracy of the clean control minus accuracy of the natural batches: the drop the shift causes
    mix     accuracy of the in-distribution test fold minus accuracy of the clean control: what an estimate that
            ignores the class mix gets wrong on the clean batches"""
    r = pd.read_csv(path)
    r = r[(r["category"] == "Organic") & ~r["fold"].isin(EXCLUDED_NATURAL_FOLDS)].copy()
    r["Method"] = r["Method"].str.replace("^DR:", "", regex=True)
    r["clean"] = r["clean_bias"]
    r["missed"] = r["bias"] - r["clean_bias"]
    r["drop"] = r["clean_true"] - r["true"]
    r["mix"] = r["pool_acc"] - r["clean_true"]
    return r


def blocks(r, col):
    """{(class mix, batch size): blocks x methods} of block means (folds are averaged within a block first)."""
    k = ["scheme", "batch_size"]
    blk = r.groupby(k + B + ["fold", "Method"])[col].mean().groupby(k + B + ["Method"]).mean().unstack("Method")
    return {key: g.droplevel([0, 1]) for key, g in blk.groupby(level=[0, 1])}


def summary(r=None):
    """Mean over the blocks of every quantity, per configuration: {(class mix, batch size): methods x quantities}."""
    r = load() if r is None else r
    cols = ["clean", "missed", "bias", "MAE", "clean_MAE", "drop", "mix", "uncovered"]
    per = {c: blocks(r, c) for c in cols}
    return {key: pd.DataFrame({c: per[c][key].mean() for c in cols}) for key in per["clean"]}


def p_smaller(blk, m, ref, rope=0.0, seed=0):
    """P(block-mean of m is smaller than that of ref by more than rope), Bayesian bootstrap over the blocks."""
    d = (blk[m] - blk[ref]).dropna().to_numpy()
    w = np.random.default_rng(seed).dirichlet(np.ones(len(d)), N_DRAWS)
    return float((w @ d < -rope).mean())


def statements(r=None):
    """Numbers quoted in the text."""
    r = load() if r is None else r
    s = summary(r)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    for key in MAIN + REST:
        print(f"\n== {key}")
        print(s[key].loc[[m for m in METHODS if m in s[key].index]].round(3))
    # posterior probabilities
    miss, cmae, clean = blocks(r, "missed"), blocks(r, "clean_MAE"), blocks(r, "clean")
    print("\nP(kNN misses less than ...)")
    for key in MAIN:
        print(key, {m: round(p_smaller(miss[key], "kNN", m), 2) for m in METHODS if m != "kNN"})
    print("\nP(kNN has the lower MAE on clean inputs than ...)")
    for key in MAIN + REST:
        print(key, {m: round(p_smaller(cmae[key], "kNN", m), 2) for m in ["COT (native)", "COTT", "COT", "ATC-NE", "NuclearNorm"]})
    # spurious drop: -clean; P(the spurious drop of a detector or per-sample method is smaller than that of ref)
    print("\nP(error on clean inputs closer to zero than COTT / COT / ATC-NE), per configuration")
    for key in MAIN + REST:
        a = clean[key].abs()
        print(key, {m: tuple(round(p_smaller(a, m, ref, rope=0.01), 2) for ref in ["COTT", "COT (native)", "ATC-NE"] if ref != m)
                    for m in DETECTORS + ["ATC-NE", "MaNo", "MDE"]})
    print("\nmissed drop: range over configurations per method")
    allm = pd.DataFrame({key: s[key]["missed"] for key in MAIN + REST})
    print(allm.loc[METHODS].round(3))
    print("\nclean: range over configurations per method")
    allc = pd.DataFrame({key: s[key]["clean"] for key in MAIN + REST})
    print(allc.loc[METHODS].round(3))
    return s


# ----------------------------------------------------------------------------
# Paper assets
# ----------------------------------------------------------------------------
GROUPS = [("Per-sample statistics: \\gls{ood} detectors", DETECTORS),
          ("Per-sample statistics: \\gls{uae} methods", UAE_PER_SAMPLE),
          ("Nonlinear functions of per-sample averages", NONLINEAR),
          ("Batch-level statistics", BATCH_LEVEL)]
SIZE_TEX = {WHOLE: "Whole folds", 100: "100 inputs", 25: "25 inputs", 10: "10 inputs"}
MIX_SHORT = {"dir1": "Dirichlet", "k1": "single class"}


def _sgn(v):
    return f"${v:+.3f}$".replace("-", "{-}") if abs(v) >= 0.0005 else "$0.000$"


def _config_tex(key):
    mix, n = key
    return SIZE_TEX[n] if mix == "iid" else f"{SIZE_TEX[n].replace(' inputs', '')}, {MIX_SHORT[mix]}"


def _terms_table(s, configs, caption, label, env="table", size="\\footnotesize", sep="3.5pt"):
    """Clean and missed term of every estimator in the given configurations (rows ordered by the missed drop on whole
    folds, within each group), with the two reference rows."""
    n = 1 + 2 * len(configs)
    first = s[MAIN[0]]
    L = [f"\\begin{{{env}}}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
         f"\\vspace{{3pt}}{size}\\setlength{{\\tabcolsep}}{{{sep}}}", f"\\begin{{tabular}}{{l{'cc' * len(configs)}}}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{_config_tex(k)}}}" for k in configs) + " \\\\",
         "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(configs))),
         "Estimator" + " & Clean & Missed" * len(configs) + " \\\\", "\\midrule"]
    ref = {k: s[k].loc[[m for m in METHODS if m in s[k].index], ["mix", "drop"]].mean() for k in configs}
    L.append("Ignores the class mix & " + " & ".join(f"{_sgn(ref[k]['mix'])} & $0.000$" for k in configs) + " \\\\")
    L.append("Ignores the shift & " + " & ".join(f"$0.000$ & {_sgn(ref[k]['drop'])}" for k in configs) + " \\\\")
    for title, grp in GROUPS:
        L += ["\\midrule", f"\\multicolumn{{{n}}}{{l}}{{\\textit{{{title}}}}} \\\\"]
        for m in sorted([m for m in grp if m in first.index], key=lambda m: first.loc[m, "missed"]):
            L.append(TEX.get(m, m) + " & " + " & ".join(f"{_sgn(s[k].loc[m, 'clean'])} & {_sgn(s[k].loc[m, 'missed'])}" for k in configs) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}", ""]
    return "\n".join(L)


CAPTION = ("Sources of the estimation error on natural shifts, for every estimator. Each natural batch is compared with "
           "a clean control, a batch of in-distribution inputs with the same labels and hence the same class mix and "
           "size. Clean: error of the estimate on the control; a negative value is a drop in accuracy reported on clean "
           "inputs. Missed: the remaining error, the part of the accuracy drop caused by the shift that the estimate "
           "does not follow. The two add up to the mean signed error of the estimator. Means over the natural-shift "
           "folds of a block and over the 14 blocks. Reference rows: an estimate that follows the shift exactly but "
           "ignores the class mix, and one that ignores the shift. Rows are ordered by the missed drop on whole folds "
           "within each group. -ER: equal-resource variant.")
CAPTION_REST = ("Sources of the estimation error in the configurations not shown in \\Cref{tab:error_analysis}; "
                "columns and rows as there.")
CAPTION_MAE = ("\\gls{mae} of every estimator on the clean control batches, i.e. on in-distribution inputs with the "
               "class mix and size of the natural batches. Means over the natural-shift folds of a block and over the "
               "14 blocks.")


def paper_tables(r=None, name="tab_error_analysis"):
    r = load() if r is None else r
    s = summary(r)
    out = {name: _terms_table(s, MAIN, CAPTION, "tab:error_analysis"),
           "tab_error_sources_rest": _terms_table(s, REST, CAPTION_REST, "tab:error_sources_rest", env="table*",
                                                  size="\\scriptsize", sep="1.5pt")}
    # MAE on the clean control, all configurations
    conf = [("iid", WHOLE)] + [(mix, n) for mix in ("iid", "dir1", "k1") for n in (100, 25, 10)]
    L = ["\\begin{table*}[t]", "\\centering", f"\\caption{{{CAPTION_MAE}}}", "\\label{tab:clean_mae}",
         "\\vspace{3pt}\\footnotesize\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{lc|ccccccccc}", "\\toprule",
         " & Whole & \\multicolumn{3}{c}{Original class mix} & \\multicolumn{3}{c}{Dirichlet $\\alpha{=}1$} & \\multicolumn{3}{c}{Single class} \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}",
         "Inputs & fold & 100 & 25 & 10 & 100 & 25 & 10 & 100 & 25 & 10 \\\\"]
    for title, grp in GROUPS:
        L += ["\\midrule", f"\\multicolumn{{11}}{{l}}{{\\textit{{{title}}}}} \\\\"]
        for m in sorted([m for m in grp if m in s[MAIN[0]].index], key=lambda m: s[("iid", 100)].loc[m, "clean_MAE"]):
            L.append(TEX.get(m, m) + " & " + " & ".join(f"{s[k].loc[m, 'clean_MAE']:.3f}" for k in conf) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    out["tab_clean_mae"] = "\n".join(L)
    for k, v in out.items():
        with open(f"{PAPER}/tables/{k}.tex", "w") as fh:
            fh.write(v)
        print("written", f"{PAPER}/tables/{k}.tex")
    return out


# groups, colours and markers as in the sensitivity figure of the label-shift section
FIG_GROUPS = [("OOD detectors", DETECTORS, "#2a78d6", "o"),
              ("Per-sample (UAE)", UAE_PER_SAMPLE, "#1baf7a", "s"),
              ("Nonlinear in per-sample averages", NONLINEAR, "#a12a6a", "D"),
              ("Batch-level", BATCH_LEVEL, "#eb6834", "^")]
FIG_TITLES = {("iid", WHOLE): "Whole folds", ("iid", 100): "100 inputs", ("k1", 100): "100 inputs, single class",
              ("iid", 10): "10 inputs"}
# Direct labels: method -> preferred side of the marker. The table carries the values of every estimator; the figure
# names those the text discusses.
FIG_LABELS = {"kNN": "E", "ATC-NE": "E", "AC": "E", "COT (native)": "W", "COTT": "W", "NuclearNorm": "W"}
FIG_LABELS_EXTRA = {("k1", 100): {"MDE": "E", "MaNo": "W"}}
_DIRS = {"E": (1, 0), "W": (-1, 0), "N": (0, 1), "S": (0, -1), "NE": (1, 1), "NW": (-1, 1), "SE": (1, -1), "SW": (-1, -1)}
_ORDER = {"E": ["E", "NE", "SE", "N", "S", "W", "NW", "SW"], "W": ["W", "NW", "SW", "N", "S", "E", "NE", "SE"]}


def _place_labels(ax, pts, labels, fontsize, color, line_color):
    """Greedy label placement: each label takes the nearest position around its marker, starting on its preferred
    side, at which it overlaps no marker and no label placed before it; a thin line joins it to the marker when it
    ends up more than a few points away. pts: {method: (x, y)} of every marker of the panel; labels: {method: (text,
    preferred side)}."""
    fig = ax.figure
    rend = fig.canvas.get_renderer()
    k = fig.dpi / 72.0                                           # pixels per point
    px = {m: ax.transData.transform(v) for m, v in pts.items()}
    lo, hi = ax.transAxes.transform((0, 0)), ax.transAxes.transform((1, 1))
    rad = 3.0 * k
    boxes = [(x - rad, y - rad, x + rad, y + rad) for x, y in px.values()]
    hit = lambda a, b: a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
    for m, (text, side) in labels.items():
        probe = ax.text(0, 0, text, fontsize=fontsize)
        e = probe.get_window_extent(rend)
        probe.remove()
        w, h = e.width + 1.5 * k, e.height + 0.5 * k
        x, y = px[m]
        best = None
        for r in (5, 9, 14, 20, 27, 35, 45, 57):
            for d in _ORDER[side]:
                dx, dy = _DIRS[d]
                n = (dx * dx + dy * dy) ** 0.5
                ax_, ay_ = x + dx / n * r * k, y + dy / n * r * k   # point of the box nearest to the marker
                box = (ax_ - (w if dx < 0 else w / 2 if dx == 0 else 0), ay_ - (h if dy < 0 else h / 2 if dy == 0 else 0))
                box = (box[0], box[1], box[0] + w, box[1] + h)
                if box[0] < lo[0] or box[1] < lo[1] or box[2] > hi[0] or box[3] > hi[1] or any(hit(box, o) for o in boxes):
                    continue
                best = (box, r, dx, dy)
                break
            if best:
                break
        if best is None:
            continue
        box, r, dx, dy = best
        boxes.append(box)
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        inv = ax.transData.inverted()
        ax.annotate(text, pts[m], xytext=inv.transform((cx, cy)), ha="center", va="center", fontsize=fontsize, color=color,
                    zorder=5, bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.9),
                    arrowprops=dict(arrowstyle="-", color=line_color, lw=0.4, shrinkA=0, shrinkB=3) if r > 5 else None)


def paper_figure(r=None, path=None):
    """One panel per configuration of the main table: error on clean inputs against missed drop. An estimator at the
    origin is exact; along a diagonal the two terms add up to the same net error, so an estimator far out on the zero
    diagonal is accurate only because a drop reported on clean inputs offsets a missed one."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = summary(load() if r is None else r)
    xs = np.concatenate([s[k].loc[METHODS, "clean"].to_numpy() for k in MAIN])
    ys = np.concatenate([s[k].loc[METHODS, "missed"].to_numpy() for k in MAIN])
    x0, x1 = np.floor(xs.min() * 10) / 10 - 0.03, 0.21
    y0, y1 = min(-0.03, ys.min() - 0.03), np.ceil(ys.max() * 10) / 10 + 0.03
    ink, soft, grid = "#0b0b0b", "#52514e", "#dddcd6"
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "font.family": "serif", "axes.edgecolor": soft,
                         "xtick.color": soft, "ytick.color": soft, "axes.labelcolor": ink})
    fig, axes = plt.subplots(2, 2, figsize=(6.0, 5.0), sharex=True, sharey=True)
    for i, (ax, key) in enumerate(zip(axes.ravel(), MAIN)):
        t = s[key]
        for c in np.arange(-0.6, 0.61, 0.1):   # lines of equal net error: clean + missed = c
            zero = abs(c) < 1e-9
            ax.plot([x0, x1], [c - x0, c - x1], color=soft if zero else grid, lw=0.9 if zero else 0.5, zorder=1)
        ax.axvline(0, color=grid, lw=0.8, zorder=1)
        ax.axhline(0, color=grid, lw=0.8, zorder=1)
        for name, grp, col, mk in FIG_GROUPS:
            g = [m for m in grp if m in t.index]
            ax.scatter(t.loc[g, "clean"], t.loc[g, "missed"], s=26, marker=mk, color=col, edgecolor="white", linewidth=0.7,
                       zorder=3, label=name)
        ax.set_title(FIG_TITLES[key], fontsize=8.5, color=ink)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.tick_params(length=2.5, width=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if i == 0:
            xm = x0 + 0.2
            ax.text(xm, -xm + 0.015, "net error 0", rotation=-45, rotation_mode="anchor", fontsize=6.5, color=soft,
                    ha="center", va="bottom", zorder=2)
    for ax in axes[-1]:
        ax.set_xlabel("Error on clean inputs")
    for ax in axes[:, 0]:
        ax.set_ylabel("Missed drop")
    fig.tight_layout(w_pad=0.8, h_pad=0.7)
    fig.canvas.draw()                       # fixes the transforms that the label placement measures in
    for ax, key in zip(axes.ravel(), MAIN):
        t = s[key].loc[[m for m in METHODS if m in s[key].index]]
        lab = {**FIG_LABELS, **FIG_LABELS_EXTRA.get(key, {})}
        _place_labels(ax, {m: (t.loc[m, "clean"], t.loc[m, "missed"]) for m in t.index},
                      {m: (TEX.get(m, m), side) for m, side in lab.items() if m in t.index}, 6.5, ink, soft)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.015), ncol=4, fontsize=7, frameon=False, handletextpad=0.3,
               columnspacing=1.6)
    path = path or f"{PAPER}/figures/error_sources.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("written", path)
    return path


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        run()
    elif cmd == "block":     # one block in this process, e.g. for a check: block PACS resnet
        os.makedirs(PARTS, exist_ok=True)
        print(_job((sys.argv[2], sys.argv[3])))
    elif cmd == "summary":
        statements()
    elif cmd == "paper":
        paper_tables()
        paper_figure()
