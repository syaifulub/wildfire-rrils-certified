"""v15: look-ahead diagnostics by landscape type, and fuel-mapping sensitivity on the real landscapes."""
import glob, os, sys, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import analysis_v7 as AV, analysis_v9 as A9
OUTD = os.environ.get("ORIG_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results")); RAW = f"{OUTD}/raw"; TAB = f"{OUTD}/tables"


def diag():
    D = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RAW}/v15diag_*_diag.csv")])
    D["pot"] = D.qref_rr - D.qref_min; D["pot_rel"] = 100 * D.pot / D.qref_rr.clip(lower=1e-9)
    D["spread_rel"] = 100 * (D.qref_max - D.qref_min) / D.qref_rr.clip(lower=1e-9)
    D["real"] = D.qref_rr - D.qref_ch; D["est"] = D.q16_rr - D.q16_ch; D["dev"] = D.chosen != 0
    D["signif"] = D.pot > 2 * D.se_ref_best
    rows = []
    for land, d in D.groupby("land"):
        dv = d[d.dev]
        rows.append(dict(land=land, epochs=len(d), pot_rel_median=d.pot_rel.median(), pot_rel_mean=d.pot_rel.mean(),
                         pot_rel_p90=d.pot_rel.quantile(.9), pot_signif=d.signif.mean(), spread_rel_median=d.spread_rel.median(),
                         rr_is_best=(d.best_ref == 0).mean(), dev_share=d.dev.mean(), chosen_is_best=(d.chosen == d.best_ref).mean(),
                         est_dev=dv.est.mean(), real_dev=dv.real.mean(), real_dev_se=dv.real.std(ddof=1) / np.sqrt(len(dv)),
                         real_dev_rel=100 * (dv.real / dv.qref_rr.clip(lower=1e-9)).mean(), real_neg=(dv.real < 0).mean()))
    S = pd.DataFrame(rows).set_index("land")
    # scenario-level comparison: mean relative potential gain per episode, paired by scenario across landscapes
    E = D.groupby(["land", "grid", "profile", "run"]).pot_rel.mean().unstack("land").dropna()
    tests = {}
    for a, b in [("corr", "iid"), ("real", "iid"), ("corr", "real")]:
        e, lo, hi, n = A9.hl_nz(E[a].values, E[b].values)
        tests[f"{a}-{b}"] = dict(hl=e, lo=lo, hi=hi, p=AV.wil(E[a].values, E[b].values)[0], n=len(E))
    S.to_csv(f"{TAB}/v15_diag_by_land.csv"); json.dump(tests, open(f"{TAB}/v15_diag_tests.json", "w"), indent=1)
    return S, tests, D


def fuel():
    import analysis_v13 as A13
    base = pd.read_csv(f"{RAW}/v13_base_real.csv").assign(fuelmap="ordinal")
    parts = [base] + [pd.read_csv(f) for f in sorted(glob.glob(f"{RAW}/v15fuel_*.csv"))]
    rows = []
    for fm, w in pd.concat(parts).groupby("fuelmap"):
        P = w.pivot_table(index=["grid", "profile", "run"], columns="tag", values="weighted_loss").dropna(); res = []
        for a, b in A13.CONTRASTS:
            e, lo, hi, n = A9.hl_nz(P[a].values, P[b].values)
            res.append(dict(fuelmap=fm, a=a, mean_b=P[b].mean(), hl_pct=100 * e / P[b].mean(), lo_pct=100 * lo / P[b].mean(), hi_pct=100 * hi / P[b].mean(),
                            p=AV.wil(P[a].values, P[b].values)[0]))
        ph = AV.holm(np.array([r["p"] for r in res]))
        for r, q in zip(res, ph):
            r["p_holm"] = q
        rows += res
    F = pd.DataFrame(rows); F.to_csv(f"{TAB}/v15_fuelmap.csv", index=False)
    return F


def horizon():
    """Potential and measured look-ahead gains by horizon (H = 3 from v15, 6 and 10 from v16) and landscape, runs 0-24."""
    parts = []
    for f in glob.glob(f"{RAW}/v15diag_*_diag.csv"):
        d = pd.read_csv(f); parts.append(d[d.run < 25].assign(Hh=3))
    for f in glob.glob(f"{RAW}/v16diag_H*_diag.csv"):
        H = int(os.path.basename(f).split("_")[1][1:]); parts.append(pd.read_csv(f).assign(Hh=H))
    D = pd.concat(parts)
    D["pot"] = D.qref_rr - D.qref_min; D["pot_rel"] = 100 * D.pot / D.qref_rr.clip(lower=1e-9)
    D["real"] = D.qref_rr - D.qref_ch; D["dev"] = D.chosen != 0; D["signif"] = D.pot > 2 * D.se_ref_best
    E = {}
    for f in glob.glob(f"{RAW}/v15diag_*.csv") + glob.glob(f"{RAW}/v16diag_H*.csv"):
        if f.endswith("_diag.csv"):
            continue
        e = pd.read_csv(f); H = 3 if "v15" in f else int(os.path.basename(f).split("_")[1][1:])
        for r in e[e.run < 25].itertuples():
            E[(H, r.land, r.grid, r.profile, r.run)] = r.weighted_loss
    rows = []
    for (H, land), d in D.groupby(["Hh", "land"]):
        ep = d.groupby(["grid", "profile", "run"]).agg(pot=("pot", "sum"), real=("real", "sum")).reset_index()
        ep["loss"] = [E[(H, land, g, p, r)] for g, p, r in zip(ep.grid, ep.profile, ep.run)]
        dv = d[d.dev]
        rows.append(dict(H=H, land=land, epochs=len(d), pot_rel_median=d.pot_rel.median(), pot_rel_mean=d.pot_rel.mean(),
                         pot_signif=d.signif.mean(), real_dev=dv.real.mean(), real_dev_se=dv.real.std(ddof=1) / np.sqrt(len(dv)),
                         ep_pot_share=100 * (ep.pot / ep.loss).mean(), ep_real_share=100 * (ep.real / ep.loss).mean(), loss=ep.loss.mean()))
    S = pd.DataFrame(rows).sort_values(["H", "land"])
    tests = {}
    for H, d in D.groupby("Hh"):
        Ep = d.groupby(["land", "grid", "profile", "run"]).pot_rel.mean().unstack("land").dropna()
        for a, b in [("corr", "iid"), ("real", "iid")]:
            e, lo, hi, n = A9.hl_nz(Ep[a].values, Ep[b].values)
            tests[f"H{H}:{a}-{b}"] = dict(hl=e, lo=lo, hi=hi, p=AV.wil(Ep[a].values, Ep[b].values)[0], n=len(Ep))
    S.to_csv(f"{TAB}/v16_diag_horizon.csv", index=False); json.dump(tests, open(f"{TAB}/v16_diag_horizon_tests.json", "w"), indent=1)
    return S, tests


def real_power():
    """Look-ahead contrasts on the real landscapes with 600 scenarios per world (runs 0-49 from v13, 50-149 from v17).
    Primary family: rollout and split-sample rollout against RR-ILS on the two worlds, Holm over the four."""
    rows = []
    for st in ["base", "rweather"]:
        a = pd.read_csv(f"{RAW}/v13_{st}_real.csv"); fpath = f"{RAW}/v17real_{st}.csv"
        if not os.path.exists(fpath):
            continue
        b = pd.read_csv(fpath); d = pd.concat([a, b])
        d = d[d.tag.isin(["RR-ILS@6", "Rollout@6", "Rollout-SS@6"])]
        P = d.pivot_table(index=["grid", "profile", "run"], columns="tag", values="weighted_loss").dropna()
        for x in ["Rollout@6", "Rollout-SS@6"]:
            e, lo, hi, n = A9.hl_nz(P[x].values, P["RR-ILS@6"].values); dd = P[x] - P["RR-ILS@6"]; mb = P["RR-ILS@6"].mean()
            rows.append(dict(struct=st, a=x, n=len(P), mean_rr=mb, pct=100 * dd.mean() / mb, hl_pct=100 * e / mb, lo_pct=100 * lo / mb, hi_pct=100 * hi / mb,
                             win=int((dd < -1e-9).sum()), tie=int((dd.abs() <= 1e-9).sum()), loss=int((dd > 1e-9).sum()), p=AV.wil(P[x].values, P["RR-ILS@6"].values)[0]))
    R = pd.DataFrame(rows)
    if len(R):
        R["p_holm"] = AV.holm(R.p.values)
    R.to_csv(f"{TAB}/v17_real_power.csv", index=False)
    return R


def real_replication():
    """Independent replication on the real landscapes: the 400 scenarios added after the inconclusive 200-scenario result
    (runs 50-149 of v17), analysed alone, with the four contrasts and their Holm adjustment fixed beforehand."""
    rows = []
    for st in ["base", "rweather"]:
        d = pd.read_csv(f"{RAW}/v17real_{st}.csv")
        d = d[d.tag.isin(["RR-ILS@6", "Rollout@6", "Rollout-SS@6"])]
        P = d.pivot_table(index=["grid", "profile", "run"], columns="tag", values="weighted_loss").dropna()
        for x in ["Rollout@6", "Rollout-SS@6"]:
            e, lo, hi, n = A9.hl_nz(P[x].values, P["RR-ILS@6"].values); dd = P[x] - P["RR-ILS@6"]; mb = P["RR-ILS@6"].mean()
            rows.append(dict(struct=st, a=x, n=len(P), pct=100 * dd.mean() / mb, hl_pct=100 * e / mb, lo_pct=100 * lo / mb, hi_pct=100 * hi / mb,
                             win=int((dd < -1e-9).sum()), tie=int((dd.abs() <= 1e-9).sum()), loss=int((dd > 1e-9).sum()),
                             p=AV.wil(P[x].values, P["RR-ILS@6"].values)[0]))
    R = pd.DataFrame(rows); R["p_holm"] = AV.holm(R.p.values)
    R.to_csv(f"{TAB}/v17_real_replication.csv", index=False)
    return R
