"""v10 statistics: scaling map (A2), delta-optimal selection test (A3), SAA look-ahead (A5), preventive variant (A6)."""
import glob, json
import numpy as np, pandas as pd
import analysis_v7 as AV, analysis_v9 as A9
RAW, TAB = AV.RAW, AV.TAB


def _cmp(P, a, b):
    e, lo, hi, n = A9.hl_nz(P[a].values, P[b].values); d = P[a] - P[b]
    return dict(a=a, b=b, n=len(d), mean_a=P[a].mean(), mean_b=P[b].mean(), pct=100 * d.mean() / P[b].mean(), hl=e, hl_lo=lo, hl_hi=hi, n_diff=n,
                win=int((d < -1e-9).sum()), tie=int((d.abs() <= 1e-9).sum()), loss=int((d > 1e-9).sum()), p=AV.wil(P[a].values, P[b].values)[0])


def scaling():
    d = pd.read_csv(f"{RAW}/v10scaling.csv")
    for c in ["J_opt", "LB", "J_cg", "mip_s", "bound_s", "cg_s", "mip_status"]:
        if c not in d:
            d[c] = np.nan
    d["mip_ok"] = d.mip_status == 0
    Jo = d.J_opt.where(d.mip_ok)  # optimum only where the MIP proved optimality
    d["gap_rr_opt"] = 100 * (d.J_rrils - Jo) / Jo
    d["gap_ls_opt"] = 100 * (d.J_mgls - Jo) / Jo
    d["cert_rr"] = 100 * (d.J_rrils - d.LB) / d.J_rrils
    best = np.minimum(d.J_rrils, d.J_mgls)
    d["cert_best"] = 100 * (best - d.LB) / best
    d["ls_vs_rr"] = 100 * (d.J_mgls - d.J_rrils) / d.J_rrils
    G = d.groupby(["types", "m"]).agg(K=("K", "mean"), combos=("combos", "first"), y_vars=("y_vars", "mean"), mip_s=("mip_s", "mean"), mip_ok=("mip_ok", "mean"),
                                      bound_s=("bound_s", "mean"), cg_s=("cg_s", "mean"), rrils_s=("rrils_s", "mean"), mgls_s=("mgls_s", "mean"),
                                      gap_rr=("gap_rr_opt", "mean"), gap_ls=("gap_ls_opt", "mean"), cert_rr=("cert_rr", "mean"), cert_best=("cert_best", "mean"), ls_vs_rr=("ls_vs_rr", "mean"), n=("run", "size"),
                                      mip_tried=("mip_s", lambda x: x.notna().mean()), bound_tried=("bound_s", lambda x: x.notna().mean()))
    G.to_csv(f"{TAB}/v10_scaling.csv"); return G, d


def delta_test():
    D = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RAW}/v10delta12_30_*.csv")])
    F = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RAW}/v8fleet12_30_*.csv")])
    E = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RAW}/v9exact12_30_*.csv")])
    A = pd.concat([D, F[F.tag.isin(["RR-ILS", "CG-RR-ILS(0.01%)"])], E])
    P = A.pivot_table(index=["profile", "run"], columns="tag", values="weighted_loss").dropna()
    Bc = A.pivot_table(index=["profile", "run"], columns="tag", values="burned_cells").loc[P.index]
    rows = [_cmp(P, x, "RR-ILS") for x in ["Exact-1S", "Exact-delta-risk", "Exact-delta-random"]]
    rows += [_cmp(P, "Exact-delta-risk", "Exact-1S"), _cmp(P, "Exact-delta-random", "Exact-1S"), _cmp(P, "Exact-delta-risk", "Exact-delta-random")]
    T = pd.DataFrame(rows); T["p_holm"] = AV.holm(T.p.values)
    T["cells_diff"] = [(Bc[r.a] - Bc[r.b]).mean() for r in T.itertuples()]
    cert = A.groupby("tag").cert_gap_mean.mean() * 100
    tpe = A.groupby("tag").opt_time_s.sum() / A.groupby("tag").epochs.sum()
    T.to_csv(f"{TAB}/v10_delta.csv", index=False); return T, cert, tpe, P


def saa():
    S = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RAW}/v10saa_*.csv")])
    a, W = AV.load_main()
    base = a[a.algorithm.isin(["RR-ILS", "RR-ILS-Rollout", "Exact-1S"]) & (a.run < 15)]
    ss = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RAW}/v9ss_*.csv")]); ss = ss[ss.run < 15].assign(algorithm="RR-ILS-Rollout-SS")
    A = pd.concat([S.assign(algorithm="SAA"), base, ss])
    P = A.pivot_table(index=["grid", "profile", "run"], columns="algorithm", values="weighted_loss").dropna()
    rows = [_cmp(P, "SAA", b) for b in ["RR-ILS", "RR-ILS-Rollout", "RR-ILS-Rollout-SS", "Exact-1S"]] + [_cmp(P, "RR-ILS-Rollout", "RR-ILS"), _cmp(P, "RR-ILS-Rollout-SS", "RR-ILS")]
    T = pd.DataFrame(rows); T["p_holm"] = AV.holm(T.p.values)
    tpe = S.opt_time_s.sum() / S.epochs.sum(); cert = 100 * S.cert_gap_mean.mean()
    T.to_csv(f"{TAB}/v10_saa.csv", index=False); return T, tpe, cert, P


def preventive():
    E = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RAW}/v10prev_*.csv") if not f.endswith("_diag.csv")])
    Dg = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RAW}/v10prev_*_diag.csv")])
    P = E.pivot_table(index=["grid", "profile", "run"], columns="tag", values="weighted_loss").dropna()
    rows = [_cmp(P, "P-onestep", "P-active"), _cmp(P, "P-rollout", "P-active"), _cmp(P, "P-rollout", "P-onestep")]
    T = pd.DataFrame(rows); T["p_holm"] = AV.holm(T.p.values)
    fs = E.groupby("tag").frontier_share.mean(); tpe = E.groupby("tag").opt_time_s.sum() / E.groupby("tag").epochs.sum()
    Dg["pot_rel"] = 100 * (Dg.qref_0 - Dg.qref_min) / Dg.qref_0.clip(lower=1e-9)
    Dg["real"] = Dg.qref_0 - Dg.qref_ch; Dg["est"] = Dg.q16_0 - Dg.q16_ch; dv = Dg[Dg.chosen != 0]
    S = dict(epochs=len(Dg), pot_rel_median=Dg.pot_rel.median(), pot_rel_mean=Dg.pot_rel.mean(), pot_signif=(Dg.qref_0 - Dg.qref_min > 2 * Dg.se_best).mean(),
             dev_share=(Dg.chosen != 0).mean(), est_dev=dv.est.mean(), real_dev=dv.real.mean(), real_dev_se=dv.real.std(ddof=1) / np.sqrt(max(len(dv), 1)),
             frontier_in_best=(Dg.best_ref.values != 0).mean(), chosen_best=(Dg.chosen == Dg.best_ref).mean(),
             frontier_chosen=(Dg.frontier_in_ch > 0).mean())
    T.to_csv(f"{TAB}/v10_preventive.csv", index=False); json.dump({k: float(v) for k, v in S.items()}, open(f"{TAB}/v10_preventive_diag.json", "w"), indent=1)
    return T, fs, tpe, S, P
