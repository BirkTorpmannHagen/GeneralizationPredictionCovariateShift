"""Why the estimator transfers poorly to ImageNet-R / ImageNet-A: score vs accuracy on the synthetic calibration folds,
the line fitted to them, and where the organic folds actually lie.

    python -m experiments.imagenet_diagnosis      (after paper_figures has written figures/perfold_tables.pkl)

Each panel: synthetic folds (one colour per shift family), the least-squares line through all of them (the calibration
map applied to organic folds), ImageNet-R / -A (red), in-distribution test (green), and an arrow from the line's
prediction for each organic fold (clipped to [0, 1], as in the evaluation) to its true accuracy.

Writes OODDetectorsAreUAE/figures/imagenet_transfer.pdf and figures/imagenet_transfer.png.
"""
import os
import pickle

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression

CACHE = "figures/perfold_tables.pkl"
OUT_FIG = "OODDetectorsAreUAE/figures"
PANELS = {
    "resnet": [("msp", "mean", "mean MSP"), ("vim", "dr95", "detection rate, ViM (selected)"),
               ("grad_magnitude", "mean", "mean GradNorm")],
    "vit": [("msp", "mean", "mean MSP"), ("vim", "dr95", "detection rate, ViM (fails the validity check)"),
            ("knn", "mean", "mean kNN distance")],
}
FAMILY_COLOURS = ["#2a78d6", "#1baf7a", "#eda100", "#8a5cd6", "#3fb3c4", "#e87ba4", "#9a9994", "#5b3a29", "#0b0b0b"]


def _panel(ax, pf, xlabel, title):
    syn = pf[(pf["category"] == "Synthetic") & (pf["shift_type"] != "ind")]
    ind_acc = float(pf.loc[pf["fold"] == "ind_val", "Accuracy"].iloc[0])
    reg = LinearRegression().fit(syn[["stat"]].values, syn["gap"].values)
    r2 = reg.score(syn[["stat"]].values, syn["gap"].values)
    for k, (fam, g) in enumerate(sorted(syn.groupby("shift_type"))):
        ax.scatter(g["stat"], g["Accuracy"], s=7, alpha=0.6, color=FAMILY_COLOURS[k % len(FAMILY_COLOURS)], label=fam)
    xs = np.linspace(min(syn["stat"].min(), pf["stat"].min()), max(syn["stat"].max(), pf["stat"].max()), 100)
    ax.plot(xs, np.clip(ind_acc - reg.predict(xs.reshape(-1, 1)), 0, 1), color="#0b0b0b", lw=1.1, ls="--",
            label="line fitted to the synthetic folds")
    it = pf[pf["fold"] == "ind_test"]
    ax.scatter(it["stat"], it["Accuracy"], s=55, marker="s", color="#1baf7a", edgecolor="#0b0b0b", zorder=4, label="InD test")
    errs = []
    for name, mk in (("ImageNet-R", "o"), ("ImageNet-A", "^")):
        o = pf[pf["fold"] == name]
        if o.empty:
            continue
        x, y = float(o["stat"].iloc[0]), float(o["Accuracy"].iloc[0])
        pred = float(np.clip(ind_acc - reg.predict([[x]])[0], 0, 1))
        ax.annotate("", xy=(x, y), xytext=(x, pred), arrowprops=dict(arrowstyle="->", color="#eb6834", lw=1.2))
        ax.scatter([x], [pred], s=30, marker=mk, facecolor="none", edgecolor="#eb6834", zorder=4)
        ax.scatter([x], [y], s=70, marker=mk, color="#eb6834", edgecolor="#0b0b0b", zorder=5, label=name)
        errs.append(f"{name[-1]}: {abs(pred - y):.2f}")
    ax.set_title(f"{title}  (fit $R^2$ = {r2:.2f})\nerror on organic folds  " + ", ".join(errs), fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(color="#e4e3df", lw=0.6)


def run():
    tables = pickle.load(open(CACHE, "rb"))
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.0))
    for i, (model, panels) in enumerate(PANELS.items()):
        for j, (det, agg, xlabel) in enumerate(panels):
            pf = tables[("ImageNet", model, det, agg)]
            _panel(axes[i, j], pf, xlabel, f"ImageNet / {'ResNet-101' if model == 'resnet' else 'ViT-B/16'}")
            if j == 0:
                axes[i, j].set_ylabel("true fold accuracy")
    h, l = axes[0, 0].get_legend_handles_labels()
    keep = {k: v for k, v in zip(l, h)}
    fig.legend(keep.values(), keep.keys(), loc="lower center", ncol=8, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    os.makedirs(OUT_FIG, exist_ok=True)
    fig.savefig(f"{OUT_FIG}/imagenet_transfer.pdf", bbox_inches="tight")
    fig.savefig("figures/imagenet_transfer.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT_FIG}/imagenet_transfer.pdf")


if __name__ == "__main__":
    matplotlib.use("Agg")
    run()
