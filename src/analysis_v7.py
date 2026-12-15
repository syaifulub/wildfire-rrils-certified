"""Statistics for the v7 manuscript (original simulator)."""
import glob, json, os
import numpy as np, pandas as pd
from scipy import stats

_OUT = os.environ.get("ORIG_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results")); RAW = os.path.join(_OUT, "raw"); TAB = os.path.join(_OUT, "tables"); os.makedirs(TAB, exist_ok=True)
STORED = os.environ.get("WILDFIRE_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "data", "Wildfire_RRILS_All_Experiment_Data")).rstrip("/") + "/"
GR = [10, 15, 20, 30]; PR = ["Moderate", "Severe", "Extreme"]
M10 = ["Greedy", "ILS-adapted", "FPSO-inspired", "PSO", "GWO", "DE", "RH-PSO", "Exact-1S", "RR-ILS", "RR-ILS-Rollout"]; OPT9 = M10[1:]
rng_b = np.random.default_rng(20261130); NB = 10000


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - k) * p[i])); adj[i] = run
    return adj


def wil(a, b):
    d = np.asarray(a) - np.asarray(b); nz = d[d != 0]
    if len(nz) == 0:
        return 1.0, 0.0
    pv = stats.wilcoxon(a, b, zero_method="wilcox").pvalue
    r = stats.rankdata(np.abs(nz)); wp = r[nz < 0].sum(); wm = r[nz > 0].sum()
    return float(pv), float((wp - wm) / (wp + wm))     # r > 0: first argument has lower loss


def bmean(x, seed=20251130):
    """Percentile bootstrap interval of the mean; seeded per call so that each interval is reproducible on its own."""
    x = np.asarray(x); idx = np.random.default_rng(seed).integers(0, len(x), (NB, len(x))); return np.percentile(x[idx].mean(1), [2.5, 97.5])


def load_main():
    stored = pd.read_csv(STORED + "E1_Full_Multiscale/wildfire_final8_all_2880episodes.csv")
    stored = stored[stored.algorithm != "RR-ILS"].assign(source="stored", epochs=np.nan, opt_time_s=np.nan)
    m7 = pd.concat([pd.read_csv(f"{RAW}/main7_{g}_{p}.csv") for g in GR for p in PR]).assign(source="here")
    mn = pd.concat([pd.read_csv(f"{RAW}/mainnew_{g}_{p}.csv") for g in GR for p in PR]).assign(source="here")
    cols = ["grid", "profile", "run", "algorithm", "weighted_loss", "loss_per_node", "burned_fraction", "containment_rate",
            "containment_time", "travel_effort", "runtime_s", "opt_time_s", "epochs", "cert_gap_mean", "cert_gap_max", "source"]
    a = pd.concat([stored.reindex(columns=cols), m7.reindex(columns=cols), mn.reindex(columns=cols)], ignore_index=True)
    a["block"] = a.grid.astype(str) + "_" + a.profile + "_" + a.run.astype(str)
    W = a.pivot(index="block", columns="algorithm", values="weighted_loss")[M10]
    assert W.shape == (1200, 10) and not W.isna().any().any(), W.shape
    return a, W


def main_stats():
    a, W = load_main(); NBL = len(W)
    here = a[a.run >= 30]                                   # runtimes: only episodes timed on this machine
    ov = []
    for m in M10:
        x = W[m].values; lo, hi = bmean(x); sub = a[a.algorithm == m]; hs = here[here.algorithm == m]
        ov.append(dict(method=m, mean_loss=x.mean(), ci_lo=lo, ci_hi=hi, P90=np.percentile(x, 90), P95=np.percentile(x, 95),
                       containment=sub.containment_rate.mean(), loss_per_cell=sub.loss_per_node.mean(), burned_frac=sub.burned_fraction.mean(),
                       travel=sub.travel_effort.mean(), runtime=hs.opt_time_s.mean()))   # optimizer wall-clock time per episode, as reported in the paper
    ov = pd.DataFrame(ov).set_index("method")
    ov.loc[OPT9, "avg_rank"] = W[OPT9].rank(axis=1).mean()
    ov["rel_loss"] = W.div(W[OPT9].min(axis=1), axis=0).mean()
    ov["reduction_vs_greedy_pct"] = 100 * (ov.loc["Greedy", "mean_loss"] - ov.mean_loss) / ov.loc["Greedy", "mean_loss"]
    fr9 = stats.friedmanchisquare(*[W[m].values for m in OPT9])

    def family(focal, others, Wx):
        out = []
        for m in others:
            p, r_ = wil(Wx[focal].values, Wx[m].values); d = Wx[focal].values - Wx[m].values
            idx = rng_b.integers(0, len(d), (NB, len(d))); bm = d[idx].mean(1)
            out.append(dict(focal=focal, comparator=m, mean_diff=d.mean(), pct=100 * d.mean() / Wx[m].mean(), diff_ci_lo=np.percentile(bm, 2.5),
                            diff_ci_hi=np.percentile(bm, 97.5), p_raw=p, r_rb=r_, wins=int((d < 0).sum()), ties=int((d == 0).sum()), losses=int((d > 0).sum())))
        out = pd.DataFrame(out); out["p_holm"] = holm(out.p_raw); return out
    fam_ro = family("RR-ILS-Rollout", [m for m in M10 if m != "RR-ILS-Rollout"], W)
    fam_rr = family("RR-ILS", [m for m in M10 if m not in ("RR-ILS", "RR-ILS-Rollout")], W)
    allp = []
    for i, x in enumerate(OPT9):
        for y in OPT9[i + 1:]:
            p, r_ = wil(W[x].values, W[y].values); allp.append(dict(a=x, b=y, p_raw=p, r_rb=r_, mean_a=W[x].mean(), mean_b=W[y].mean()))
    allp = pd.DataFrame(allp); allp["p_holm"] = holm(allp.p_raw)
    cond = []
    for g in GR:
        for p in PR:
            Wc = W[[b.startswith(f"{g}_{p}_") for b in W.index]]; mm = Wc[OPT9].mean().sort_values()
            pr, rr_ = wil(Wc["RR-ILS-Rollout"].values, Wc["RR-ILS"].values)
            cond.append(dict(grid=g, profile=p, n=len(Wc), best=mm.index[0], best_loss=mm.iloc[0], rollout=Wc["RR-ILS-Rollout"].mean(), rrils=Wc["RR-ILS"].mean(),
                             exact1s=Wc["Exact-1S"].mean(), ro_vs_rr_pct=100 * (Wc["RR-ILS-Rollout"].mean() - Wc["RR-ILS"].mean()) / Wc["RR-ILS"].mean(),
                             p_ro_vs_rr=pr, rrb=rr_))
    cond = pd.DataFrame(cond); cond["p_ro_vs_rr_holm"] = holm(cond.p_ro_vs_rr)
    p_ex, r_ex = wil(W["Exact-1S"].values, W["RR-ILS"].values)
    cert = []
    for m in ["RR-ILS", "Exact-1S", "RR-ILS-Rollout"]:
        d = a[a.algorithm == m]
        cert.append(dict(method=m, n=len(d), mean_cert_gap_pct=100 * d.cert_gap_mean.mean(), max_cert_gap_pct=100 * d.cert_gap_max.max(),
                         episodes_cert_zero=float((d.cert_gap_max < 1e-6).mean())))
    cert = pd.DataFrame(cert)
    first = W[[int(b.split("_")[-1]) < 30 for b in W.index]]; rest = W[[int(b.split("_")[-1]) >= 30 for b in W.index]]
    rep = pd.DataFrame({"runs0-29": first.mean(), "runs30-99": rest.mean()})
    rep_p = {nm: wil(Ws["RR-ILS-Rollout"].values, Ws["RR-ILS"].values)[0] for nm, Ws in [("runs0-29", first), ("runs30-99", rest)]}
    # original RR-ILS (stored) vs new RR-ILS on runs 0-29
    so = pd.read_csv(STORED + "E1_Full_Multiscale/wildfire_final8_all_2880episodes.csv"); so = so[so.algorithm == "RR-ILS"]
    so["block"] = so.grid.astype(str) + "_" + so.profile + "_" + so.run.astype(str)
    orr = so.set_index("block").weighted_loss.reindex(first.index)
    p_mg, r_mg = wil(first["RR-ILS"].values, orr.values)
    ept = here.groupby("algorithm").apply(lambda d: d.opt_time_s.sum() / d.epochs.sum() if d.epochs.notna().all() else np.nan)
    omn = dict(friedman9_chi2=float(fr9.statistic), friedman9_p=float(fr9.pvalue), exact_vs_rr_p=p_ex, exact_vs_rr_rrb=r_ex,
               exact_rr_ties=int((W["Exact-1S"] == W["RR-ILS"]).sum()), n_blocks=NBL, rep_p=rep_p,
               mg_vs_orig_p=p_mg, mg_vs_orig_mean_new=float(first["RR-ILS"].mean()), mg_vs_orig_mean_old=float(orr.mean()),
               mg_vs_orig_ties=int((first["RR-ILS"].values == orr.values).sum()),
               opt_s_per_epoch={k: float(v) for k, v in ept.dropna().items()})
    for name, df in [("overall", ov), ("family_rollout", fam_ro), ("family_rrils", fam_rr), ("allpairs", allp), ("conditions", cond),
                     ("certificates", cert), ("replication", rep)]:
        df.to_csv(f"{TAB}/{name}.csv")
    json.dump(omn, open(f"{TAB}/omnibus.json", "w"), indent=1)
    return dict(a=a, W=W, ov=ov, fam_ro=fam_ro, fam_rr=fam_rr, allp=allp, cond=cond, cert=cert, rep=rep, omn=omn)


def _pivot(df, col="tag"):
    df = df.copy(); df["block"] = df.grid.astype(str) + "_" + df.profile + "_" + df.run.astype(str)
    return df.pivot(index="block", columns=col, values="weighted_loss")


def loo_stats(a):
    loo = pd.concat([pd.read_csv(f"{RAW}/loo_{g}_{p}.csv") for g in GR for p in PR])
    W = _pivot(loo)
    base = a[(a.algorithm == "RR-ILS") & (a.run < 30)].copy(); base["block"] = base.grid.astype(str) + "_" + base.profile + "_" + base.run.astype(str)
    W["RR-ILS"] = base.set_index("block").weighted_loss.reindex(W.index)
    rows = []
    for v in ["RR-ILS w/o MG start", "RR-ILS w/o swap", "RR-ILS w/o front", "RR-ILS w/o Psi"]:
        p, r_ = wil(W[v].values, W["RR-ILS"].values); d = W[v] - W["RR-ILS"]
        g = loo[loo.tag == v]
        rows.append(dict(variant=v, mean=W[v].mean(), diff=d.mean(), pct=100 * d.mean() / W["RR-ILS"].mean(), ties=int((d == 0).sum()),
                         p=p, cert_mean_pct=100 * g.cert_gap_mean.mean(), cert_max_pct=100 * g.cert_gap_max.max()))
    T = pd.DataFrame(rows); T["p_holm"] = holm(T.p)
    fr = stats.friedmanchisquare(*[W[c].values for c in ["RR-ILS"] + list(T.variant)])
    rr_cert = 100 * base.cert_gap_mean.mean()
    T.to_csv(f"{TAB}/loo.csv", index=False)
    return T, dict(chi2=float(fr.statistic), p=float(fr.pvalue), rr_mean=float(W["RR-ILS"].mean()), rr_cert_pct=float(rr_cert))


def nested_cert():
    fs = glob.glob(f"{RAW}/nested_*.csv")
    if not fs:
        return None
    d = pd.concat([pd.read_csv(f) for f in fs])
    return d.groupby("algorithm").agg(n=("weighted_loss", "size"), loss=("weighted_loss", "mean"), cert_mean_pct=("cert_gap_mean", lambda x: 100 * x.mean()),
                                      cert_max_pct=("cert_gap_max", lambda x: 100 * x.max()))


def misspec_stats(a):
    base = a[(a.algorithm.isin(["RR-ILS", "RR-ILS-Rollout"])) & (a.run < 30)].copy(); base["tag"] = base.algorithm + "|0"
    ms = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RAW}/misspec*_*.csv")])
    W = _pivot(pd.concat([base, ms]))
    rows = []
    for lev in [0, 1, 2, 3]:
        x, y = W[f"RR-ILS|{lev}"].values, W[f"RR-ILS-Rollout|{lev}"].values; d = x - y
        p, r_ = wil(y, x); idx = rng_b.integers(0, len(d), (NB, len(d))); bm = d[idx].mean(1)
        rows.append(dict(level=lev, n=len(d), rrils=x.mean(), rollout=y.mean(), diff=d.mean(), ci_lo=np.percentile(bm, 2.5), ci_hi=np.percentile(bm, 97.5),
                         rel=100 * d.mean() / x.mean(), p=p, rbc=r_))
    T = pd.DataFrame(rows); T["p_holm"] = holm(T.p)
    deg = {lev: dict(rrils=100 * (W[f"RR-ILS|{lev}"].mean() / W["RR-ILS|0"].mean() - 1), rollout=100 * (W[f"RR-ILS-Rollout|{lev}"].mean() / W["RR-ILS-Rollout|0"].mean() - 1))
           for lev in [1, 2, 3]}
    T.to_csv(f"{TAB}/misspec.csv", index=False)
    return T, W, deg


def lookahead_stats(a):
    la = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RAW}/lookahead_*.csv")])
    base = a[(a.algorithm.isin(["RR-ILS", "RR-ILS-Rollout"])) & (a.run < 30)].copy(); base["tag"] = base.algorithm.replace({"RR-ILS-Rollout": "default"})
    allc = pd.concat([la, base]); W = _pivot(allc)
    RT = allc.groupby("tag").apply(lambda d: d.opt_time_s.sum() / d.epochs.sum())
    order = ["default", "H1", "H2", "H6", "L2", "L8", "L16", "M4", "M8", "M32", "base_op", "base_rrils", "Flat-UCB"]
    rows = []
    for c in order:
        x = W[c].values; dr = x - W["RR-ILS"].values
        p_d = wil(x, W["default"].values)[0] if c != "default" else np.nan
        p_r = wil(x, W["RR-ILS"].values)[0]; lo, hi = bmean(dr)
        rows.append(dict(config=c, mean=x.mean(), vs_default_pct=100 * (x.mean() / W["default"].mean() - 1), p_vs_default=p_d,
                         vs_rrils=dr.mean(), vs_rrils_pct=100 * dr.mean() / W["RR-ILS"].mean(), ci_lo=lo, ci_hi=hi, p_vs_rrils=p_r, s_per_epoch=RT[c]))
    T = pd.DataFrame(rows)
    T.loc[T.config != "default", "p_vs_default_holm"] = holm(T.loc[T.config != "default", "p_vs_default"])
    T["p_vs_rrils_holm"] = holm(T.p_vs_rrils)
    T.to_csv(f"{TAB}/lookahead.csv", index=False)
    return T, W, RT


def fleet_stats(a):
    rows = []
    for m in [6, 12, 18, 24]:
        for g in [20, 30]:
            if m == 6:
                d6 = pd.read_csv(f"{RAW}/fleet6_{g}.csv")
                base = a[(a.grid == g) & (a.profile == "Extreme") & (a.run < 30) & a.algorithm.isin(["Greedy", "RR-ILS", "RR-ILS-Rollout"])]
                d = pd.concat([d6, base.assign(fleet=6)])
            else:
                d = pd.read_csv(f"{RAW}/fleet{m}_{g}.csv")
            for alg, x in d.groupby("algorithm"):
                rows.append(dict(m=m, grid=g, algorithm=alg, loss=x.weighted_loss.mean(), cert_mean_pct=100 * x.cert_gap_mean.mean(),
                                 contain=x.containment_rate.mean()))
            Wd = d.pivot_table(index="run", columns="algorithm", values="weighted_loss")
            rows.append(dict(m=m, grid=g, algorithm="p_ro_vs_rr", loss=wil(Wd["RR-ILS-Rollout"].values, Wd["RR-ILS"].values)[0]))
    F = pd.DataFrame(rows); F.to_csv(f"{TAB}/fleet.csv", index=False)
    return F
