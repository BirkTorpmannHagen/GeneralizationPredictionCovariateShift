"""
Ablation: what does calibrating on synthetic shifts add?

Every statistic that can be read as an accuracy estimate without synthetic data is evaluated twice on the natural
shifts, at the same calibration level as its counterpart:

  no synthetic calibration   the statistic is mapped to accuracy by its own definition. In-distribution validation
                             data may be used (labels for ATC's threshold, DoC's offset and our base accuracy), but
                             no shifted data of any kind.
  synthetic calibration      a linear map from the same statistic to the accuracy drop, fitted on the synthetic shifts.

Pairs (uncalibrated -> calibrated):
  flag rate, selected detector   ind_acc * (1 - DR) / (1 - DR_ind_val)   -> Ours (DR)
  flag rate, kNN                 same, detector fixed (no synthetic data anywhere) -> detection-rate map for kNN
  flag rate, mean of detectors   same, averaged over the nine detectors  -> their detection-rate maps
  mean confidence                AC, DoC                                 -> regressed mean max-softmax
  thresholded confidence         ATC-MC                                  -> ATC (regressed)
  optimal transport              COT (native: 1 - transport cost)        -> COT (regressed)

Paired two-sided Wilcoxon signed-rank test over the (Dataset, Model) blocks.
Outputs figures/calibration_ablation.csv and OODDetectorsAreUAE/tables/tab_calibration_ablation.tex.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments.ablations import clip_predicted_gap, ind_acc_of
from experiments.ranking_analysis import (CLASSIFICATION, CLASSIFIERS, OURS, UNCALIBRATED, _nested_selection_rows,
                                          _perfold_tables, natural_eval_rows)
from utils import DSD_PRINT_LUT

FIG = "figures"
PAPER = "OODDetectorsAreUAE"
B = ["Dataset", "Model"]


def _uncalibrated_detector_rows(tables):
    """Raw flag rate of every detector as an accuracy estimate (no fitted map)."""
    rows = []
    for (ds, m, det, agg), pf in tables.items():
        if agg != "dr95":
            continue
        iv = pf.loc[pf["fold"] == "ind_val", "stat"]
        ind_acc = ind_acc_of(pf)
        if iv.empty or ind_acc is None:
            continue
        base = float(iv.iloc[0])
        for _, r in pf[pf["category"] == "Organic"].iterrows():
            pred = float(clip_predicted_gap(ind_acc * max(float(r["stat"]) - base, 0.0) / max(1.0 - base, 1e-9), ind_acc))
            rows.append({"Dataset": ds, "Model": m, "feature_name": DSD_PRINT_LUT.get(det, det), "fold": r["fold"],
                         "shift_type": r["shift_type"], "category": "Organic", "observed_gap": float(r["gap"]),
                         "predicted_gap": pred, "MAE": abs(pred - float(r["gap"]))})
    return natural_eval_rows(pd.DataFrame(rows))


def _block(rows):
    """Block-mean MAE and bias (predicted accuracy - true accuracy) per (Dataset, Model)."""
    r = rows.assign(bias=rows["observed_gap"] - rows["predicted_gap"]) if "predicted_gap" in rows else rows
    return r.groupby(B)[["MAE"] + (["bias"] if "bias" in r else [])].mean()


def run(tables=None):
    tables = _perfold_tables(CLASSIFICATION, CLASSIFIERS) if tables is None else tables
    sel = natural_eval_rows(_nested_selection_rows(tables, "dr95", with_uncalibrated=True))
    unc_det = _uncalibrated_detector_rows(tables)
    det = natural_eval_rows(pd.read_csv(f"{FIG}/ranking_detector_rows.csv"))
    met = natural_eval_rows(pd.read_csv(f"{FIG}/ranking_method_rows.csv"))
    cal_det = det[det["Method"] == "Ours-dr95"]

    def M(name):
        return met[met["Method"] == name]
    pairs = [
        ("Flag rate, selected detector (ours)", "Ours (DR)", sel[sel["Method"] == UNCALIBRATED], sel[sel["Method"] == OURS]),
        ("Flag rate, kNN", "kNN detection-rate map", unc_det[unc_det["feature_name"] == "kNN"],
         cal_det[cal_det["feature_name"] == "kNN"]),
        ("Flag rate, mean of 9 detectors", "their detection-rate maps", unc_det, cal_det),
        ("Mean confidence: AC", "regressed mean max-softmax", M("AC"),
         det[(det["Method"] == "Ours-mean") & (det["feature_name"] == "MSP")]),
        ("Mean confidence: DoC", "regressed mean max-softmax", M("DoC"),
         det[(det["Method"] == "Ours-mean") & (det["feature_name"] == "MSP")]),
        ("Thresholded confidence: ATC-MC", "ATC-ER", M("ATC-MC"), M("Reg-ATC")),
        ("Optimal transport: COT", "COT-ER", M("COT (native)"), M("COT")),
    ]
    out = []
    for name, cal_name, u, c in pairs:
        if u.empty or c.empty:
            continue
        bu, bc = _block(u), _block(c)
        j = bu.join(bc, lsuffix="_u", rsuffix="_c", how="inner")
        d = j["MAE_c"] - j["MAE_u"]
        out.append({"statistic": name, "calibrated_as": cal_name, "n_blocks": len(j),
                    "mae_uncal": j["MAE_u"].mean(), "mae_cal": j["MAE_c"].mean(), "delta": d.mean(),
                    "bias_uncal": j["bias_u"].mean() if "bias_u" in j else np.nan,
                    "bias_cal": j["bias_c"].mean() if "bias_c" in j else np.nan,
                    "blocks_improved": int((d < 0).sum()),
                    "p": float(wilcoxon(d).pvalue) if (d != 0).any() else np.nan})
    out = pd.DataFrame(out)
    out.to_csv(f"{FIG}/calibration_ablation.csv", index=False)
    return out


def paper_table(res=None):
    res = pd.read_csv(f"{FIG}/calibration_ablation.csv") if res is None else res
    lines = []
    for _, r in res.iterrows():
        lo = min(r["mae_uncal"], r["mae_cal"])
        u, c = f"{r['mae_uncal']:.3f}", f"{r['mae_cal']:.3f}"
        u = rf"\textbf{{{u}}}" if r["mae_uncal"] == lo else u
        c = rf"\textbf{{{c}}}" if r["mae_cal"] == lo else c
        p = "$<0.001$" if r["p"] < 1e-3 else f"{r['p']:.3f}"
        lines.append(f"{r['statistic']} & {u} & {r['bias_uncal']:+.3f} & {c} & {r['bias_cal']:+.3f} & "
                     f"{r['delta']:+.3f} & {int(r['blocks_improved'])}/{int(r['n_blocks'])} & {p} \\\\")
    n = int(res["n_blocks"].max())
    body = rf"""\begin{{table}}[t]
\centering
\caption{{Effect of calibrating on synthetic shifts, on natural shifts. Each statistic is evaluated without any
shifted calibration data (mapped to accuracy by its own definition; in-distribution validation data only) and with a
linear map fitted on the synthetic shifts. For the flag rate, the uncalibrated estimate counts every flag above the
in-distribution base rate as one lost correct prediction. MAE and bias (predicted minus true accuracy) are means over
{n} dataset--architecture blocks; $\Delta$ is calibrated minus uncalibrated MAE; Improved: blocks in which calibration
lowers the MAE; $p$: paired two-sided Wilcoxon signed-rank test over blocks.}}
\label{{tab:calibration_ablation}}
\small
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lccccccc}}
\toprule
 & \multicolumn{{2}}{{c}}{{No synthetic calibration}} & \multicolumn{{2}}{{c}}{{Synthetic calibration}} & & & \\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}
Statistic & MAE $\downarrow$ & Bias & MAE $\downarrow$ & Bias & $\Delta$MAE & Improved & $p$ \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}}}
\end{{table}}
"""
    path = f"{PAPER}/tables/tab_calibration_ablation.tex"
    with open(path, "w") as f:
        f.write(body)
    print("wrote", path)


if __name__ == "__main__":
    r = run()
    print(r.round(3).to_string(index=False))
    paper_table(r)
