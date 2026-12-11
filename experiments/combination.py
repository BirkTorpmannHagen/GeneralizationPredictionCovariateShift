"""
Does combining an OOD-detector statistic with a confidence-based UAE statistic beat both?

The two families fail in different places (detectors where feature distances do not transfer, softmax-based methods
where the model is confidently wrong), and both overestimate accuracy on natural shifts. Per natural-shift fold we
combine our selected detector's detection rate with the temperature-scaled COT / COTT / ATC statistics:

    mean(a, b)        average of the two accuracy estimates
    min(a, b)         the lower of the two estimates (both families err towards overestimating accuracy)
    joint(a, b)       one linear map from both statistics to the accuracy drop, fitted on the synthetic shifts

No natural-shift label is used by any rule. Evaluation: block-mean MAE on natural shifts over the 14 (dataset,
architecture) blocks, paired Wilcoxon over blocks against the better of the two components and against the best
single method. Output: figures/combination.csv.
"""
import pickle

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LinearRegression

from experiments.ranking_analysis import (CLASSIFICATION, CLASSIFIERS, EXCLUDED_NATURAL_FOLDS, select_detector,
                                          valid_candidates)
from experiments import ts_baselines

FIG = "figures"
B = ["Dataset", "Model"]


def fold_table():
    """Per (dataset, model, fold): selected detector's DR, TS statistics, fold accuracy, category."""
    with open(f"{FIG}/perfold_tables.pkl", "rb") as f:
        t = pickle.load(f)
    s = pd.read_csv(ts_baselines.STATS)
    out = []
    for ds in CLASSIFICATION:
        for m in CLASSIFIERS:
            cands = valid_candidates({d: pf for (a, b, d, agg), pf in t.items() if (a, b, agg) == (ds, m, "dr95")}, "dr95")
            if not cands:
                continue
            pools = {d: pf[(pf["category"] == "Synthetic") & (pf["shift_type"] != "ind")] for d, pf in cands.items()}
            det = select_detector(pools)
            pf = cands[det][["fold", "shift_type", "category", "stat", "gap", "Accuracy"]].rename(columns={"stat": "dr"})
            ind_acc = float((pf["Accuracy"] + pf["gap"]).median())
            g = s[(s["Dataset"] == ds) & (s["Model"] == m)]
            iv = g[g["fold"] == "ind_val"].iloc[0]
            j = pf.merge(g[["fold", "ac", "atc_mc", "atc_ne", "cot_err", "cott_err", "true_acc"]], on="fold")
            j = j.assign(Dataset=ds, Model=m, detector=det, ind_acc=ind_acc, ind_acc_sm=float(iv["true_acc"]))
            out.append(j)
    return pd.concat(out, ignore_index=True)


def estimates(tab):
    """Accuracy estimates of every single method and combination on the natural-shift folds of one block."""
    rows = []
    for (ds, m), g in tab.groupby(B):
        syn = g[(g["category"] == "Synthetic") & (g["shift_type"] != "ind")]
        nat = g[(g["category"] == "Organic") & ~g["fold"].isin(("train", "ind_val", "ind_test") + EXCLUDED_NATURAL_FOLDS)]
        ia = float(g["ind_acc"].iloc[0])

        def fit(cols):
            reg = LinearRegression().fit(syn[cols].to_numpy(float), syn["gap"].to_numpy(float))
            return np.clip(ia - reg.predict(nat[cols].to_numpy(float)), 0, 1)
        e = {"Detector (ours)": fit(["dr"]),
             "COT": np.clip(1 - nat["cot_err"].to_numpy(float), 0, 1),
             "COTT": np.clip(1 - nat["cott_err"].to_numpy(float), 0, 1),
             "ATC-MC": nat["atc_mc"].to_numpy(float), "ATC-NE": nat["atc_ne"].to_numpy(float),
             "COT-ER": fit(["cot_err"])}
        for u in ("COT", "COTT", "ATC-MC"):
            e[f"mean(Detector, {u})"] = (e["Detector (ours)"] + e[u]) / 2
            e[f"min(Detector, {u})"] = np.minimum(e["Detector (ours)"], e[u])
        e["min(COT, ATC-MC)"] = np.minimum(e["COT"], e["ATC-MC"])
        e["min(COTT, ATC-MC)"] = np.minimum(e["COTT"], e["ATC-MC"])
        e["min(Detector, COT, ATC-MC)"] = np.minimum.reduce([e["Detector (ours)"], e["COT"], e["ATC-MC"]])
        e["mean(Detector, COT, ATC-MC)"] = (e["Detector (ours)"] + e["COT"] + e["ATC-MC"]) / 3
        e["joint(DR, COT cost)"] = fit(["dr", "cot_err"])
        e["joint(DR, COTT rate)"] = fit(["dr", "cott_err"])
        e["joint(DR, ATC rate)"] = fit(["dr", "atc_mc"])
        e["joint(DR, COT cost, ATC rate)"] = fit(["dr", "cot_err", "atc_mc"])
        acc = nat["Accuracy"].to_numpy(float)
        for k, v in e.items():
            for f, p, a in zip(nat["fold"], v, acc):
                rows.append({"Dataset": ds, "Model": m, "fold": f, "Method": k, "pred": p, "acc": a, "err": p - a,
                             "MAE": abs(p - a)})
    return pd.DataFrame(rows)


def run():
    r = estimates(fold_table())
    blk = r.pivot_table(index=B, columns="Method", values="MAE", aggfunc="mean")
    bias = r.groupby("Method")["err"].mean()
    singles = ["Detector (ours)", "COT", "COTT", "ATC-MC", "ATC-NE", "COT-ER"]
    best_single = blk[singles].mean().idxmin()
    out = []
    for k in blk.columns:
        d = blk[k] - blk[best_single]
        out.append({"Method": k, "mae": blk[k].mean(), "median": blk[k].median(), "worst_block": blk[k].max(),
                    "bias": bias[k], "better_than_best_single": int((d < 0).sum()),
                    "p_vs_best_single": wilcoxon(d).pvalue if (d != 0).any() else np.nan,
                    "better_than_detector": int((blk[k] < blk["Detector (ours)"]).sum())})
    out = pd.DataFrame(out).sort_values("mae")
    out.to_csv(f"{FIG}/combination.csv", index=False)
    r.to_csv(f"{FIG}/combination_rows.csv", index=False)
    return out, blk, best_single


if __name__ == "__main__":
    out, blk, best = run()
    pd.set_option("display.width", 250)
    print("best single method:", best)
    print(out.round(3).to_string(index=False))
    print(blk[["Detector (ours)", "COT", "COTT", "ATC-MC", "min(Detector, COT)", "min(Detector, COTT)",
               "mean(Detector, COT)", "joint(DR, COT cost)"]].round(3).to_string())
