"""
Hierarchical Bayesian comparison of our estimator against each UAE baseline on natural (organic) shifts.

Model (Corani, Benavoli, Demsar, Mangili, Zaffalon 2017, "Statistical comparison of classifiers through Bayesian
hierarchical modelling", Machine Learning 106), adapted to non-overlapping test folds (no cross-validation
correlation, rho = 0):

    x_ij   ~ N(delta_i, sigma_i^2)          unit j of group i: MAE(ours) - MAE(method) on one natural-shift fold
                                            for one model (negative = ours better)
    delta_i ~ t_nu(delta_0, sigma_0)        group-level mean difference (group = dataset by default)
    delta_0 ~ U(-1, 1)                      MAEs are accuracies, so differences lie in [-1, 1]
    sigma_0 ~ U(0, S0),  sigma_i ~ U(0, S)  vague uniform scale priors (S0, S = 1000 x the empirical scale)
    nu      ~ Gamma(2, 0.1), nu > 1         Juarez & Steel (2010) prior on the degrees of freedom

The t distribution is written as a normal scale mixture (lambda_i ~ Gamma(nu/2, nu/2)), which makes every
conditional except those of the scales and nu conjugate; those three are 1-D and sampled by slice sampling.

Reported for each comparison, with a region of practical equivalence (ROPE) of +-ROPE accuracy:
    p_ours_better = P(delta_0 < -ROPE), p_equiv = P(|delta_0| <= ROPE), p_method_better = P(delta_0 > ROPE)
on the posterior of the mean difference delta_0 (as in Corani et al.), and the same three probabilities for the
difference on a new, unseen dataset (posterior predictive delta_new ~ t_nu(delta_0, sigma_0)), which also carries
the between-dataset spread.

Outputs figures/bayes_hier_organic.csv.
"""
import numpy as np
import pandas as pd

FIG = "figures"
OURS = "Ours-dr95 (nested sel.)"
ROPE = 0.01
N_SAMPLES, BURN, CHAINS = 6000, 2000, 4
SEED = 0


# ----------------------------------------------------------------------------
# Sampler
# ----------------------------------------------------------------------------
def _slice(logp, x0, lo, hi, rng, w=None, max_steps=60):
    """Univariate slice sampler (stepping out + shrinkage) on (lo, hi)."""
    w = w if w is not None else max((hi - lo) / 10.0, 1e-6) if np.isfinite(hi) else max(abs(x0), 1.0)
    y = logp(x0) - rng.exponential()
    left = x0 - w * rng.random()
    right = left + w
    for _ in range(max_steps):
        if left <= lo or logp(left) < y:
            break
        left -= w
    for _ in range(max_steps):
        if right >= hi or logp(right) < y:
            break
        right += w
    left, right = max(left, lo), min(right, hi)
    for _ in range(200):
        x1 = left + (right - left) * rng.random()
        if logp(x1) >= y:
            return x1
        if x1 < x0:
            left = x1
        else:
            right = x1
    return x0


def _logp_scale(ss, n, upper):
    """log p(sigma | .) for a U(0, upper) prior and n normal residuals with sum of squares ss."""
    def f(s):
        if s <= 0 or s >= upper:
            return -np.inf
        return -n * np.log(s) - ss / (2 * s * s)
    return f


def _logp_nu(lam):
    from scipy.special import gammaln
    m = len(lam)
    sl, sll = lam.sum(), np.log(lam).sum()

    def f(nu):
        if nu <= 1:
            return -np.inf
        h = nu / 2.0
        # Gamma(2, rate 0.1) prior + prod_i Gamma(lambda_i | nu/2, rate nu/2)
        return (np.log(nu) - 0.1 * nu) + m * (h * np.log(h) - gammaln(h)) + (h - 1) * sll - h * sl
    return f


def sample(groups, n_samples=N_SAMPLES, burn=BURN, chains=CHAINS, seed=SEED):
    """groups: list of 1-D arrays of differences. Returns dict of posterior draws (pooled over chains)."""
    groups = [np.asarray(g, float) for g in groups]
    m = len(groups)
    n = np.array([len(g) for g in groups])
    means = np.array([g.mean() for g in groups])
    within = np.mean([g.std(ddof=1) if len(g) > 1 else 0.0 for g in groups])
    scale_w = within if within > 0 else max(np.abs(np.concatenate(groups)).mean(), 1e-3)
    scale_b = means.std(ddof=1) if m > 1 and means.std(ddof=1) > 0 else scale_w
    S, S0 = 1000 * scale_w, 1000 * scale_b
    out = {k: [] for k in ("delta0", "sigma0", "nu", "delta_new")}
    for c in range(chains):
        rng = np.random.default_rng(seed + c)
        d0 = float(np.clip(means.mean() + rng.normal(0, scale_b), -0.99, 0.99))
        s0, nu = scale_b * (0.5 + rng.random()), 5.0
        di = means + rng.normal(0, scale_w / 3, m)
        si = np.full(m, scale_w)
        lam = np.ones(m)
        for it in range(burn + n_samples):
            # delta_i | . : normal (likelihood n_i obs, prior N(d0, s0^2/lam_i))
            prec = n / si ** 2 + lam / s0 ** 2
            mu = (np.array([g.sum() for g in groups]) / si ** 2 + lam * d0 / s0 ** 2) / prec
            di = mu + rng.normal(size=m) / np.sqrt(prec)
            # sigma_i | .
            for i, g in enumerate(groups):
                si[i] = _slice(_logp_scale(((g - di[i]) ** 2).sum(), len(g), S), si[i], 0.0, S, rng, w=scale_w)
            # lambda_i | . : Gamma((nu+1)/2, rate (nu + (d_i - d0)^2 / s0^2) / 2)
            lam = rng.gamma((nu + 1) / 2.0, 2.0 / (nu + (di - d0) ** 2 / s0 ** 2))
            # delta_0 | . : normal truncated to (-1, 1)
            p0 = lam.sum() / s0 ** 2
            m0 = (lam * di).sum() / lam.sum()
            for _ in range(1000):
                d0 = m0 + rng.normal() / np.sqrt(p0)
                if -1 < d0 < 1:
                    break
            # sigma_0 | . : residuals (d_i - d0) * sqrt(lam_i)
            s0 = _slice(_logp_scale((lam * (di - d0) ** 2).sum(), m, S0), s0, 0.0, S0, rng, w=scale_b)
            # nu | .
            nu = _slice(_logp_nu(lam), nu, 1.0, np.inf, rng, w=5.0)
            if it >= burn:
                out["delta0"].append(d0)
                out["sigma0"].append(s0)
                out["nu"].append(nu)
                out["delta_new"].append(d0 + s0 * rng.standard_t(nu))
    return {k: np.array(v) for k, v in out.items()}


def rhat(draws, chains=CHAINS):
    """Split-free Gelman-Rubin R-hat over equal-length chains (draws pooled in chain order)."""
    x = np.asarray(draws).reshape(chains, -1)
    n = x.shape[1]
    w = x.var(axis=1, ddof=1).mean()
    b = n * x.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * w + b / n) / w)) if w > 0 else np.nan


def probs(x, rope=ROPE):
    return float((x < -rope).mean()), float((np.abs(x) <= rope).mean()), float((x > rope).mean())


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def organic_units(rows=None):
    """Per (Dataset, Model, fold) MAE on natural shifts, methods as columns (same filter as ranking_analysis)."""
    rows = pd.read_csv(f"{FIG}/ranking_method_rows.csv") if rows is None else rows
    from experiments.ranking_analysis import natural_eval_rows
    o = natural_eval_rows(rows)
    return o.pivot_table(index=["Dataset", "Model", "fold"], columns="Method", values="MAE", aggfunc="mean")


def compare_all(units=None, group=("Dataset",), rope=ROPE, label="dataset"):
    units = organic_units() if units is None else units
    out = []
    for m in [c for c in units.columns if c != OURS]:
        d = (units[OURS] - units[m]).dropna()
        gs = [g.to_numpy() for _, g in d.groupby(level=list(group) if len(group) > 1 else group[0])]
        post = sample(gs)
        pb, pe, pw = probs(post["delta0"], rope)
        nb, ne, nw = probs(post["delta_new"], rope)
        out.append({"grouping": label, "rope": rope, "method": m, "n_groups": len(gs), "n_units": len(d),
                    "mean_diff": float(d.mean()), "delta0_mean": float(post["delta0"].mean()),
                    "delta0_lo": float(np.quantile(post["delta0"], 0.025)),
                    "delta0_hi": float(np.quantile(post["delta0"], 0.975)),
                    "p_ours_better": pb, "p_equiv": pe, "p_method_better": pw,
                    "pnew_ours_better": nb, "pnew_equiv": ne, "pnew_method_better": nw,
                    "rhat_delta0": rhat(post["delta0"]), "rhat_sigma0": rhat(post["sigma0"])})
        print(f"[bayes] {label} rope={rope} {m}: P(ours better)={pb:.3f} P(equiv)={pe:.3f} P(worse)={pw:.3f}",
              flush=True)
    return pd.DataFrame(out)


def run():
    units = organic_units()
    res = [compare_all(units, ("Dataset",), ROPE, "dataset"),
           compare_all(units, ("Dataset", "Model"), ROPE, "dataset_model")]
    for r in (0.005, 0.02):
        res.append(compare_all(units, ("Dataset",), r, "dataset"))
    res = pd.concat(res, ignore_index=True)
    res.to_csv(f"{FIG}/bayes_hier_organic.csv", index=False)
    return res




# ----------------------------------------------------------------------------
# Paper table
# ----------------------------------------------------------------------------
PAPER = "OODDetectorsAreUAE"


def paper_table(res=None, grouping="dataset", rope=ROPE):
    """LaTeX table: per baseline, natural-shift MAE, mean difference, and the three posterior probabilities
    (P(ours better), P(practically equivalent), P(baseline better)) on delta_0."""
    from experiments.paper_figures import METHOD_TEX
    res = pd.read_csv(f"{FIG}/bayes_hier_organic.csv") if res is None else res
    r = res[(res["grouping"] == grouping) & (res["rope"] == rope)].copy()
    units = organic_units()
    mae = units.groupby(level=["Dataset", "Model"]).mean().mean()  # block-mean MAE, as in the ranking table
    r["mae"] = r["method"].map(mae)
    r = r.sort_values("mae")
    tex = {**METHOD_TEX, "MaNo (Taylor)": "MaNo (Taylor)$^\\ddagger$"}
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Comparison method & MAE & $\Delta$MAE & $P(\text{ours better})$ & $P(\text{equivalent})$ & "
             r"$P(\text{method better})$ \\", r"\midrule",
             rf"Ours (DR) & {mae[OURS]:.3f} & & & & \\", r"\midrule"]
    for _, x in r.iterrows():
        pb = f"{x.p_ours_better:.2f}"
        pb = rf"\textbf{{{pb}}}" if x.p_ours_better >= 0.95 else pb
        lines.append(rf"{tex.get(x.method, x.method)} & {x.mae:.3f} & {mae[OURS] - x.mae:+.3f} & {pb} & "
                     rf"{x.p_equiv:.2f} & {x.p_method_better:.2f} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path = f"{PAPER}/tables/bayes_organic.tex"
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    paper_table(run())
