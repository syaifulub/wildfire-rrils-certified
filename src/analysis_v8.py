"""Statistics for the v8 extensions: new one-step methods and selective rollout on the 1200 test scenarios,
look-ahead diagnostics, and the fleet extension (12 and 18 resources)."""
import glob, os, json
import numpy as np, pandas as pd
import analysis_v7 as AV

RAW, TAB = AV.RAW, AV.TAB
GR, PR = [10, 15, 20, 30], ["Moderate", "Severe", "Extreme"]
NEW = ["MG-Greedy", "MG-LS", "CG-RR-ILS(0.01%)", "CG-RR-ILS(0.1%)", "RR-ILS-2S", "RR-ILS-Rollout-S"]


def _blk(d):
    d = d.copy(); d["block"] = d.grid.astype(str) + "_" + d.profile + "_" + d.run.astype(str); return d


def per_epoch_time(d):
    return d.opt_time_s.sum() / d.epochs.sum()


def main_new():
    a, W = AV.load_main()
    nv = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RAW}/v8main_*.csv")])
    nv = nv[nv.tag != "RR-ILS-2S"]                       # superseded by the corrected two-step runs (v8main2s_*)
    f2 = glob.glob(f"{RAW}/v8main2s_*.csv")
    nv = _blk(pd.concat([nv] + [pd.read_csv(f) for f in f2]))
    Wn = nv.pivot(index="block", columns="tag", values="weighted_loss").loc[W.index]
    WW = pd.concat([W, Wn], axis=1)
    here = a[a.source == "here"]
    rows = []
    for m in ["RR-ILS", "Exact-1S", "RR-ILS-Rollout"] + NEW:
        x = WW[m].values; d = x - WW["RR-ILS"].values; lo, hi = AV.bmean(d)
        sub = nv[nv.tag == m] if m in NEW else here[here.algorithm == m]
        p = AV.wil(x, WW["RR-ILS"].values)[0] if m != "RR-ILS" else np.nan
        pr = AV.wil(x, WW["RR-ILS-Rollout"].values)[0] if m == "RR-ILS-Rollout-S" else np.nan
        st = sub.dropna(subset=["cg_stage1_frac"]) if "cg_stage1_frac" in sub else sub.iloc[:0]
        rows.append(dict(method=m, mean=x.mean(), diff=d.mean(), pct=100 * d.mean() / WW["RR-ILS"].mean(), ci_lo=100 * lo / WW["RR-ILS"].mean(),
                         ci_hi=100 * hi / WW["RR-ILS"].mean(), win=int((d < -1e-9).sum()), tie=int((abs(d) <= 1e-9).sum()), loss=int((d > 1e-9).sum()),
                         p=p, p_vs_rollout=pr, cert_mean=100 * sub.cert_gap_mean.mean(), cert_max=100 * sub.cert_gap_max.max(),
                         s_per_epoch=per_epoch_time(sub), contain=sub.containment_rate.mean(),
                         stage1=(st.cg_stage1_frac * st.epochs).sum() / st.epochs.sum() if len(st) else np.nan))
    T = pd.DataFrame(rows).set_index("method")
    idx = [m for m in T.index if m != "RR-ILS"]
    T.loc[idx, "p_holm"] = AV.holm(T.loc[idx, "p"].values)
    T.to_csv(f"{TAB}/v8_main_new.csv")
    # by condition for the two-step surrogate and the selective rollout
    g = WW.index.str.split("_")
    cond = pd.Series([f"{x[0]}_{x[1]}" for x in g], index=WW.index)
    C = []
    for c, ix in cond.groupby(cond).groups.items():
        r = dict(cond=c, rr=WW.loc[ix, "RR-ILS"].mean())
        for m in ["RR-ILS-2S", "RR-ILS-Rollout", "RR-ILS-Rollout-S", "CG-RR-ILS(0.01%)"]:
            r[m] = 100 * (WW.loc[ix, m].mean() / r["rr"] - 1); r["p_" + m] = AV.wil(WW.loc[ix, m].values, WW.loc[ix, "RR-ILS"].values)[0]
        C.append(r)
    C = pd.DataFrame(C); C.to_csv(f"{TAB}/v8_conditions.csv", index=False)
    return T, WW, nv, C


def diag():
    D = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RAW}/v8diag_*_diag.csv")])
    E = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RAW}/v8diag_*.csv") if not f.endswith("_diag.csv")])
    D["pot"] = D.qref_rr - D.qref_min                     # gain of the best candidate over the RR-ILS allocation (reference paths)
    D["real"] = D.qref_rr - D.qref_ch                     # gain of the candidate chosen with M paths, measured on independent paths
    D["est"] = D.q16_rr - D.q16_ch                        # gain the rollout believed it had
    D["pot_rel"] = 100 * D.pot / D.qref_rr.clip(lower=1e-9)
    D["spread_rel"] = 100 * (D.qref_max - D.qref_min) / D.qref_rr.clip(lower=1e-9)
    D["dev"] = D.chosen != 0
    D["sel_dev"] = D.dev & (D.t16 >= 1.645)
    D["noise16"] = D.sd_path_rr / 4.0                     # standard error of one candidate's estimate with M = 16
    dv = D[D.dev]
    S = dict(n_epochs=len(D), n_episodes=len(E), dev_share=D.dev.mean(), sel_dev_share=D.sel_dev.mean(),
             pot_mean=D.pot.mean(), pot_rel_median=D.pot_rel.median(), pot_rel_mean=D.pot_rel.mean(), pot_rel_p90=D.pot_rel.quantile(.9),
             pot_signif_share=(D.pot > 2 * D.se_ref_best).mean(),
             spread_rel_median=D.spread_rel.median(), noise16_over_spread_median=(D.noise16 / (D.qref_max - D.qref_min).clip(lower=1e-9)).median(),
             chosen_is_best=(D.chosen == D.best_ref).mean(), rr_is_best=(D.best_ref == 0).mean(),
             est_gain_dev_mean=dv.est.mean(), real_gain_dev_mean=dv.real.mean(), real_gain_dev_se=dv.real.std(ddof=1) / np.sqrt(len(dv)),
             real_neg_share_dev=(dv.real < 0).mean(), real_gain_seldev_mean=D[D.sel_dev].real.mean(), n_seldev=int(D.sel_dev.sum()),
             real_gain_seldev_se=D[D.sel_dev].real.std(ddof=1) / np.sqrt(max(1, D.sel_dev.sum())),
             pot_episode_sum_mean=D.groupby(["grid", "profile", "run"]).pot.sum().mean(), episode_loss_mean=E.weighted_loss.mean(),
             real_episode_sum_mean=D.groupby(["grid", "profile", "run"]).real.sum().mean())
    S = {k: float(v) for k, v in S.items()}
    byg = D.groupby("grid").agg(epochs=("t", "size"), dev=("dev", "mean"), pot_rel_med=("pot_rel", "median"), pot_rel_mean=("pot_rel", "mean"),
                                chosen_best=("chosen", lambda x: np.nan), real=("real", "mean"))
    byg["chosen_best"] = D.groupby("grid").apply(lambda d: (d.chosen == d.best_ref).mean())
    byg["ep_loss"] = E.groupby("grid").weighted_loss.mean()
    byg["pot_ep_sum"] = D.groupby(["grid", "profile", "run"]).pot.sum().groupby("grid").mean()
    json.dump(S, open(f"{TAB}/v8_diag_summary.json", "w"), indent=1); byg.to_csv(f"{TAB}/v8_diag_by_grid.csv")
    return S, byg, D, E


def fleet_ext():
    F = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RAW}/v8fleet*_*.csv")])
    algs = ["Greedy", "ILS-adapted", "PSO", "DE", "MG-Greedy", "MG-LS", "RR-ILS", "CG-RR-ILS(0.01%)", "CG-RR-ILS(0.1%)", "RR-ILS-Rollout"]
    rows, tests = [], []
    for (m, g), d in F.groupby(["fleet", "grid"]):
        Wd = _blk(d).pivot(index="block", columns="tag", values="weighted_loss")
        for al in algs:
            x = d[d.tag == al]
            st = x.dropna(subset=["cg_stage1_frac"])
            rows.append(dict(m=m, grid=g, method=al, loss=x.weighted_loss.mean(), pct=100 * (Wd[al].mean() / Wd["RR-ILS"].mean() - 1),
                             cert=100 * x.cert_gap_mean.mean(), contain=x.containment_rate.mean(), s_per_epoch=per_epoch_time(x),
                             stage1=(st.cg_stage1_frac * st.epochs).sum() / st.epochs.sum() if len(st) else np.nan))
        ps = []
        for al in [a_ for a_ in algs if a_ != "RR-ILS"]:
            p, r_ = AV.wil(Wd["RR-ILS"].values, Wd[al].values)
            dd = Wd[al].values - Wd["RR-ILS"].values
            ps.append(dict(m=m, grid=g, method=al, p=p, r=r_, win=int((dd > 1e-9).sum()), tie=int((abs(dd) <= 1e-9).sum()), loss=int((dd < -1e-9).sum())))
        ps = pd.DataFrame(ps); ps["p_holm"] = AV.holm(ps.p.values); tests.append(ps)
    R = pd.DataFrame(rows); Tt = pd.concat(tests)
    R.to_csv(f"{TAB}/v8_fleet.csv", index=False); Tt.to_csv(f"{TAB}/v8_fleet_tests.csv", index=False)
    return R, Tt, F
