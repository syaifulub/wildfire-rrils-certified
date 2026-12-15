"""v9 statistics: Hodges-Lehmann estimates for paired comparisons, split-sample selective rollout, exact checks."""
import glob, json
import numpy as np, pandas as pd
from scipy.stats import norm
import analysis_v7 as AV
import analysis_v8 as A8

RAW, TAB = AV.RAW, AV.TAB


def hl_nz(x, y, alpha=0.05):
    """Hodges-Lehmann estimate over the scenarios in which the two methods differ (zero differences dropped, as in the
    Wilcoxon test with zero_method='wilcox'), with the confidence interval from inverting that same signed-rank test.
    The estimate and interval are therefore consistent with the reported Wilcoxon p-value."""
    d = np.asarray(x, float) - np.asarray(y, float); d = d[np.abs(d) > 1e-9]
    if len(d) == 0:
        return 0.0, 0.0, 0.0, 0
    e, lo, hi = hl(d, np.zeros_like(d), alpha)
    return e, lo, hi, len(d)


def hl(x, y, alpha=0.05):
    """Hodges-Lehmann estimate of the median paired difference x - y (median of the Walsh averages, all pairs i <= j,
    ties included) and its 1-alpha confidence interval by inverting the signed-rank test (normal approximation)."""
    d = np.asarray(x, float) - np.asarray(y, float); n = len(d)
    iu = np.triu_indices(n)
    w = np.sort(((d[:, None] + d[None, :]) / 2.0)[iu]); N = len(w)
    k = int(np.floor(n * (n + 1) / 4 - norm.ppf(1 - alpha / 2) * np.sqrt(n * (n + 1) * (2 * n + 1) / 24)))
    k = max(k, 0)
    return float(np.median(w)), float(w[k]), float(w[N - k - 1])


def hl_table(W, base, others, family_holm=True):
    rows = []
    for m in others:
        est, lo, hi, nd = hl_nz(W[m].values, W[base].values)
        p, r = AV.wil(W[m].values, W[base].values)
        rows.append(dict(method=m, hl=est, hl_lo=lo, hl_hi=hi, n_diff=nd, p=p, mean_diff=(W[m] - W[base]).mean(),
                         hl_pct=100 * est / W[base].mean(), hl_lo_pct=100 * lo / W[base].mean(), hl_hi_pct=100 * hi / W[base].mean()))
    T = pd.DataFrame(rows).set_index("method")
    if family_holm:
        T["p_holm"] = AV.holm(T.p.values)
    T["agree"] = ((T.hl_lo > 0) | (T.hl_hi < 0)) == (T.p < 0.05)
    return T


def exact_checks():
    E = pd.read_csv(f"{RAW}/v9exactcheck_exact.csv")
    E["true_gap"] = 100 * (E.J_impl - E.J_opt) / E.J_opt
    E["slack"] = 100 * (E.J_opt - E.LB) / E.J_opt
    E["cert"] = 100 * (E.J_impl - E.LB) / E.J_impl
    E["optimal"] = E.true_gap < 1e-7
    G = E.groupby("m").agg(states=("t", "size"), K=("K", "mean"), mip_mean=("mip_s", "mean"), mip_max=("mip_s", "max"),
                           solved=("status", lambda s: (s == 0).mean()), cert_mean=("cert", "mean"), cert_max=("cert", "max"),
                           gap_mean=("true_gap", "mean"), gap_max=("true_gap", "max"), opt_share=("optimal", "mean"),
                           slack_mean=("slack", "mean"), slack_max=("slack", "max"))
    G["slack_share_of_cert"] = 100 * E.groupby("m").apply(lambda d: d.slack.sum() / max(d.cert.sum(), 1e-12))
    G.to_csv(f"{TAB}/v9_exact_checks.csv")
    return G, E
