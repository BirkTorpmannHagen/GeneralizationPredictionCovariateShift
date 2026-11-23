"""
Hierarchical Bayesian comparison (experiments/bayesian_test.py) of our estimator against each method under label
shift, per batch composition (scheme). Data: figures/label_shift_rows.csv (re-batched folds, MAE per fold).

Synthetic shifts are calibration data only, so only natural (organic) shift folds are evaluated (scope "natural").
Units within a dataset are (model, natural-shift fold), as in bayesian_test.py; groups are datasets.

Outputs figures/bayes_hier_label_shift.csv.
"""
import pandas as pd

from experiments.ranking_analysis import EXCLUDED_NATURAL_FOLDS

from experiments.bayesian_test import ROPE, probs, rhat, sample
from experiments.label_shift import COMPARE, OURS, SCHEMES

FIG = "figures"


SCOPES = ("natural",)


def units(rows, scheme, scope="natural"):
    if scope != "natural":
        raise ValueError("synthetic folds are calibration data only; scope must be 'natural'")
    r = rows[(rows["scheme"] == scheme) & (rows["category"] == "Organic") & ~rows["fold"].isin(EXCLUDED_NATURAL_FOLDS)]
    return r.pivot_table(index=["Dataset", "Model", "fold"], columns="Method", values="MAE", aggfunc="mean")


def run(rope=ROPE):
    rows = pd.read_csv(f"{FIG}/label_shift_rows.csv",
                       usecols=["Dataset", "Model", "Method", "scheme", "fold", "category", "MAE"])
    out = []
    for scope in SCOPES:
        for sch in SCHEMES:
            u = units(rows, sch, scope)
            for m in [c for c in COMPARE if c in u.columns]:
                d = (u[OURS] - u[m]).dropna()
                gs = [g.to_numpy() for _, g in d.groupby(level="Dataset")]
                post = sample(gs)
                pb, pe, pw = probs(post["delta0"], rope)
                blk = u[[OURS, m]].groupby(level=["Dataset", "Model"]).mean().mean()
                out.append({"scope": scope, "scheme": sch, "method": m, "n_groups": len(gs), "n_units": len(d),
                            "mae_ours": float(blk[OURS]), "mae_method": float(blk[m]),
                            "delta0_mean": float(post["delta0"].mean()),
                            "p_ours_better": pb, "p_equiv": pe, "p_method_better": pw,
                            "rhat": max(rhat(post["delta0"]), rhat(post["sigma0"]))})
            print(f"[bayes-ls] {scope} {sch} done", flush=True)
    out = pd.DataFrame(out)
    out.to_csv(f"{FIG}/bayes_hier_label_shift.csv", index=False)
    return out


if __name__ == "__main__":
    run()


# ----------------------------------------------------------------------------
# Label-induced bias shift relative to the oracle
# ----------------------------------------------------------------------------
ORACLE = "Oracle (fold accuracy)"


def bias_shift_units(rows, scheme, scope="natural"):
    """|label-induced change in bias, relative to the label-blind oracle| per (Dataset, Model, natural-shift fold):
        | (bias_m[scheme] - bias_m[iid]) - (bias_oracle[scheme] - bias_oracle[iid]) |
    Differencing against the original mix removes each method's covariate-shift bias on that family, and
    differencing against the oracle removes the change in true accuracy that the class mix causes; what remains is
    how much the method's estimate reacts to the class mix beyond what the accuracy itself does."""
    if scope != "natural":
        raise ValueError("synthetic folds are calibration data only; scope must be 'natural'")
    r = rows[(rows["category"] == "Organic") & ~rows["fold"].isin(EXCLUDED_NATURAL_FOLDS)]
    b = r[r["scheme"].isin(["iid", scheme])].pivot_table(
        index=["Dataset", "Model", "fold", "Method"], columns="scheme", values="bias", aggfunc="mean")
    ch = (b[scheme] - b["iid"]).unstack("Method")
    return (ch.drop(columns=ORACLE).sub(ch[ORACLE], axis=0)).abs()


def run_bias_shift(rope=ROPE):
    rows = pd.read_csv(f"{FIG}/label_shift_rows.csv",
                       usecols=["Dataset", "Model", "Method", "scheme", "fold", "category", "bias"])
    out = []
    for scope in SCOPES:
        for sch in [s for s in SCHEMES if s != "iid"]:
            u = bias_shift_units(rows, sch, scope)
            for m in [c for c in COMPARE if c in u.columns]:
                d = (u[OURS] - u[m]).dropna()
                gs = [g.to_numpy() for _, g in d.groupby(level="Dataset")]
                post = sample(gs)
                pb, pe, pw = probs(post["delta0"], rope)
                blk = u[[OURS, m]].groupby(level=["Dataset", "Model"]).mean()
                per_ds = u[[OURS, m]].groupby(level="Dataset").mean()
                out.append({"scope": scope, "scheme": sch, "method": m, "n_units": len(d),
                            "shift_ours": float(blk[OURS].mean()), "shift_method": float(blk[m].mean()),
                            "datasets_ours_smaller": int((per_ds[OURS] < per_ds[m]).sum()),
                            "n_datasets": len(per_ds),
                            "p_ours_better": pb, "p_equiv": pe, "p_method_better": pw,
                            "rhat": max(rhat(post["delta0"]), rhat(post["sigma0"]))})
            print(f"[bayes-ls-shift] {scope} {sch} done", flush=True)
    out = pd.DataFrame(out)
    out.to_csv(f"{FIG}/bayes_hier_label_bias_shift.csv", index=False)
    return out
