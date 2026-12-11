"""
Appendix tables and figures of the paper, in the terminology of the main text: every OOD detector is an estimator in
its own right (no selected "ours" row), kNN is the detector used where a single one has to be shown, and the UAE
methods carry the names of the main table (COT, COT-ER, ATC-ER, ...).

  tables/label_shift.tex               MAE by batch composition, every detector and UAE method
  tables/tab_calibration_ablation.tex  with and without the linear map on synthetic shifts
  tables/tab_uae_differences.tex       MAE difference to the two reference UAE methods with 95% intervals
  figures/signed_rho_dr95.csv          signed correlation of detection rate and accuracy on the synthetic shifts (numbers only)

Run: python -m experiments.appendix_assets
"""
import numpy as np
import pandas as pd

FIG = "figures"
PAPER = "OODDetectorsAreUAE"
B = ["Dataset", "Model"]
DETECTORS = ["kNN", "Mahalanobis", "ViM", "Energy", "ReAct", "Entropy", "UniformCE", "GradNorm", "MSP"]
# label-shift rows: internal name -> name in the paper
LS_UAE = {"COTT": "COTT", "COT (native)": "COT", "COT": "COT-ER", "ATC-NE": "ATC-NE", "ATC-MC": "ATC-MC",
          "ATC (regressed)": "ATC-ER", "NuclearNorm": "Nuclear Norm", "LabelShiftL1": "Label-marginal $L_1$",
          "MaNo": "MaNo", "MDE": "MDE", "Dispersion": "Dispersion", "AC": "AC", "DoC": "DoC", **{k: k for k in ("MLLS", "BBSE", "COT-MLLS", "COTT-MLLS", "COT-BBSE", "COTT-BBSE")},
          "ATC-Dist": "ATC-Dist", "ATC-DistCS": "ATC-DistCS", "GdScore": "GdScore"}
ORACLE = "Oracle (fold accuracy)"


def _write(name, body):
    path = f"{PAPER}/tables/{name}.tex"
    with open(path, "w") as f:
        f.write(body)
    print("wrote", path)


# ----------------------------------------------------------------------------
# Label shift
# ----------------------------------------------------------------------------
def _label_shift_blocks():
    from experiments.label_shift import natural_rows
    rows = natural_rows(pd.read_csv(f"{FIG}/label_shift_rows.csv"))
    return rows.groupby(B + ["Method", "scheme"])["MAE"].mean().reset_index()


def label_shift_table():
    from experiments.label_shift import SCHEMES, SCHEME_TEX
    blk = _label_shift_blocks()
    piv = blk.pivot_table(index="Method", columns="scheme", values="MAE").reindex(columns=SCHEMES)
    det = [f"DR:{d}" for d in DETECTORS if f"DR:{d}" in piv.index]
    uae = [m for m in LS_UAE if m in piv.index]
    best = piv.loc[det + uae].min()
    name = lambda m: "Label-blind oracle" if m == ORACLE else (m[3:].replace("UniformCE", "Uniform-CE") if m.startswith("DR:") else LS_UAE[m])

    def row(m):
        cells = [rf"\textbf{{{v:.3f}}}" if m != ORACLE and np.isclose(v, best[s]) else f"{v:.3f}" for s, v in piv.loc[m].items()]
        return f"{name(m)} & " + " & ".join(cells) + r" \\"
    body = "\n".join([rf"\begin{{tabular}}{{l{'c' * len(SCHEMES)}}}", r"\toprule",
                      " & " + " & ".join(SCHEME_TEX[s] for s in SCHEMES) + r" \\", r"\midrule", row(ORACLE), r"\midrule"]
                     + [row(m) for m in det] + [r"\midrule"] + [row(m) for m in uae] + [r"\bottomrule", r"\end{tabular}", ""])
    _write("label_shift", body)
    return piv.loc[[ORACLE] + det + uae].rename(index=name)


def sensitivity_by_scheme():
    """Label-shift sensitivity (movement beyond the label-blind oracle) per shifted class mix, mean over blocks."""
    from experiments.detector_vs_uae import BIASED, sensitivity_units
    return pd.DataFrame({s: sensitivity_units(s).groupby(level=B).mean().mean() for s in BIASED})


# ----------------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------------
def calibration_table():
    from experiments.calibration_analysis import _calib_metrics, with_accuracy
    from experiments.detector_vs_uae import SELECTED, SELECTED_UAE, combined_rows
    rows = combined_rows()
    rows = rows[~rows["Method"].isin([SELECTED, SELECTED_UAE])]
    met = with_accuracy(rows).groupby("Method").apply(_calib_metrics).sort_values("binned_CE")
    return met


def calibration_ablation_table(tables=None):
    from experiments import calibration_ablation as ca
    res = ca.run(tables)
    res = res[~res["statistic"].str.contains("selected detector")].copy()
    res["statistic"] = res["statistic"].replace({"Flag rate, kNN": "Detection rate: kNN",
                                                 "Flag rate, mean of 9 detectors": "Detection rate: mean of the nine detectors"})
    lines = []
    for _, r in res.iterrows():
        lo = min(r["mae_uncal"], r["mae_cal"])
        u, c = [rf"\textbf{{{v:.3f}}}" if v == lo else f"{v:.3f}" for v in (r["mae_uncal"], r["mae_cal"])]
        p = "$<0.001$" if r["p"] < 1e-3 else f"{r['p']:.3f}"
        lines.append(f"{r['statistic']} & {u} & {r['bias_uncal']:+.3f} & {c} & {r['bias_cal']:+.3f} & {r['delta']:+.3f} & "
                     f"{int(r['blocks_improved'])}/{int(r['n_blocks'])} & {p} \\\\")
    nl = "\n"
    _write("tab_calibration_ablation", rf"""\begin{{table}}[t]
\centering
\caption{{Effect of calibrating on synthetic shifts, on natural shifts. Each statistic is evaluated without any
shifted calibration data (mapped to accuracy by its own definition; in-distribution validation data only) and with a
linear map fitted on the synthetic shifts. For the detection rate, the uncalibrated estimate counts every detection
above the in-distribution base rate as one lost correct prediction. For AC and DoC the calibrated counterpart is the
linear map of the mean maximum softmax probability, for \gls{{atc}}-MC it is \gls{{atc}}-ER, and for COT it is COT-ER.
\gls{{mae}} and bias (predicted minus true accuracy) are means over {int(res['n_blocks'].max())} dataset--architecture
blocks; $\Delta$ is calibrated minus uncalibrated \gls{{mae}}; Improved: blocks in which calibration lowers the
\gls{{mae}}; $p$: paired two-sided Wilcoxon signed-rank test over blocks.}}
\label{{tab:calibration_ablation}}
\small
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lccccccc}}
\toprule
 & \multicolumn{{2}}{{c}}{{No synthetic calibration}} & \multicolumn{{2}}{{c}}{{Synthetic calibration}} & & & \\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}
Statistic & MAE $\downarrow$ & Bias & MAE $\downarrow$ & Bias & $\Delta$MAE & Improved & $p$ \\
\midrule
{nl.join(lines)}
\bottomrule
\end{{tabular}}}}
\end{{table}}
""")
    return res


# ----------------------------------------------------------------------------
# Differences to the reference UAE methods, with intervals
# ----------------------------------------------------------------------------
def differences_table(res=None):
    from experiments.detector_vs_uae import SELECTED, SELECTED_UAE, TEX, combined_rows, two_config_summary
    res = two_config_summary() if res is None else res
    fam = combined_rows().groupby("Method")["family"].first()
    refs = list(dict.fromkeys([res["plain"]["ref"], res["biased"]["ref"]]))
    order = [m for m in res["plain"]["mae"].sort_values().index if m not in (SELECTED, SELECTED_UAE)]
    T = lambda m: TEX.get(m, m)

    def cell(k, ref, m):
        if m == ref:
            return "--"
        b = res[k]["vs"][ref].loc[m]
        return f"${b['diff']:+.3f}$ {{\\scriptsize[${b['lo']:+.3f}$, ${b['hi']:+.3f}$]}}"
    row = lambda m: f"{T(m)} & " + " & ".join(cell(k, r, m) for k in ("plain", "biased") for r in refs) + r" \\"
    nl = "\n"
    head = " & ".join(rf"\multicolumn{{{len(refs)}}}{{c}}{{{t}}}" for t in ("Original class mix", "Label shift"))
    sub = " & ".join(f"vs.\\ {T(r)}" for r in refs)
    _write("tab_uae_differences", rf"""\begin{{table*}}[t]
\centering
\caption{{Difference in \gls{{mae}} between every method and the most accurate \gls{{uae}} methods on whole folds and
under label shift ({' and '.join(T(r) for r in refs)}), on whole folds with the original class mix and under label shift
(batches of 100 inputs, mean over the seven shifted class mixes of \Cref{{app:label_shift}}):
mean over the {res['plain']['n_blocks']} dataset--architecture blocks and 95\% credible interval from the Bayesian
bootstrap over blocks. Negative values favour the method of the row.}}
\label{{tab:uae_differences}}
\footnotesize\renewcommand{{\arraystretch}}{{0.9}}
\begin{{tabular}}{{l{'c' * (2 * len(refs))}}}
\toprule
 & {head} \\
\cmidrule(lr){{2-{1 + len(refs)}}}\cmidrule(lr){{{2 + len(refs)}-{1 + 2 * len(refs)}}}
Method & {sub} & {sub} \\
\midrule
{nl.join(row(m) for m in order if fam[m] == 'OOD')}
\midrule
{nl.join(row(m) for m in order if fam[m] == 'UAE')}
\bottomrule
\end{{tabular}}
\end{{table*}}
""")
    return res


# ----------------------------------------------------------------------------
# OOD detection: larger batches
# ----------------------------------------------------------------------------
def signed_correlations():
    """Signed Spearman correlation between detection rate and accuracy over the synthetic shifts, for every (dataset,
    architecture, detector): the numbers quoted in the appendix. No figure is written: the detection-rate scatter, the
    signed-correlation plot and the sequence-length figure are no longer part of the paper."""
    from scipy.stats import spearmanr
    from experiments import paper_figures as pf
    from utils import DSD_PRINT_LUT
    t = pf.tables()
    recs = []
    for (d, m, det, agg), pfold in t.items():
        if agg != "dr95":
            continue
        syn = pfold[(pfold["category"] == "Synthetic") & (pfold["shift_type"] != "ind")]
        if syn["stat"].nunique() > 1:
            recs.append({"Dataset": d, "Model": m, "det": DSD_PRINT_LUT.get(det, det),
                         "rho": -spearmanr(syn["stat"], syn["gap"])[0]})   # rho(detection rate, accuracy)
    r = pd.DataFrame(recs).dropna()
    r.to_csv(f"{FIG}/signed_rho_dr95.csv", index=False)
    return t, r


if __name__ == "__main__":
    import warnings
    import matplotlib
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore")
    from experiments import ood_detection as o
    pd.set_option("display.width", 250)
    t, r = signed_correlations()
    print("signed rho: n", len(r), "wrong sign", int((r["rho"] > 0).sum()), "median per dataset",
          r.groupby("Dataset")["rho"].median().round(2).to_dict())
    print("wrong sign by detector:", r[r["rho"] > 0]["det"].value_counts().to_dict())
    print("\n== label shift MAE\n", label_shift_table().round(3).to_string())
    print("\n== sensitivity by scheme\n", sensitivity_by_scheme().round(3).to_string())
    print("\n== calibration\n", calibration_table()[["bias", "slope", "R2", "binned_CE", "missed_rate"]].round(3).to_string())
    print("\n== calibration ablation\n", calibration_ablation_table(t).round(3).to_string())
    differences_table()
    C = o.similarity()
    fam = pd.Series({m: o.family(m) for m in C.index})
    off = lambda a, b: np.median([C.loc[i, j] for i in fam[fam == a].index for j in fam[fam == b].index if i != j])
    print("\nmedian agreement OOD-OOD", round(off("OOD", "OOD"), 2), "UAE-UAE", round(off("UAE", "UAE"), 2), "OOD-UAE", round(off("OOD", "UAE"), 2))
