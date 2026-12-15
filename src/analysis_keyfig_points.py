"""Points of Fig. 2 (certified_gap_vs_loss.png), written to tables/v10_keyfig_points.csv.

For each one-step heuristic and experiment: mean certified gap of its allocations (%), and the Hodges-Lehmann estimate of
its paired loss difference to RR-ILS over the scenarios in which the two differ (% of the RR-ILS mean), with the 95%
interval from inverting the signed-rank test. `sig` = significant after Holm adjustment within the experiment's family.
  m = 6:  main benchmark, 1200 scenarios (family: the nine methods compared with RR-ILS in tables/v9_main_table.csv)
  m = 12, 18: fleet experiments on 20x20 and 30x30, 300 scenarios each (family: the nine methods of tables/v8_fleet_tests.csv);
          Exact-1S with 12 resources on 30x30 (family: four contrasts, as in tables/v9_exact12_summary.json).
Usage: python analysis_keyfig_points.py
"""
import glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis_v7 as AV, analysis_v8 as A8, analysis_v9 as A9

RAW, TAB = AV.RAW, AV.TAB


def _pct(W, m, base="RR-ILS"):
    e, lo, hi, _ = A9.hl_nz(W[m].values, W[base].values)
    mu = W[base].mean()
    return 100 * e / mu, 100 * lo / mu, 100 * hi / mu


def points():
    rows = []
    # six resources, main benchmark
    T, WW, nv, _ = A8.main_new()
    ss = A8._blk(pd.concat([pd.read_csv(f) for f in glob.glob(f"{RAW}/v9ss_*.csv")]))
    WW = WW.join(ss.pivot(index="block", columns="tag", values="weighted_loss"))
    fam = ["Exact-1S", "RR-ILS-Rollout", "MG-Greedy", "MG-LS", "CG-RR-ILS(0.01%)", "CG-RR-ILS(0.1%)", "RR-ILS-2S",
           "RR-ILS-Rollout-S", "RR-ILS-Rollout-SS"]
    ph = dict(zip(fam, AV.holm(np.array([AV.wil(WW[m].values, WW["RR-ILS"].values)[0] for m in fam]))))
    for m in ["MG-Greedy", "MG-LS", "CG-RR-ILS(0.01%)", "CG-RR-ILS(0.1%)", "Exact-1S"]:
        hl, lo, hi = _pct(WW, m)
        rows.append(dict(m=6, grid="all", method=m, cert=T.loc[m, "cert_mean"], hl=hl, lo=lo, hi=hi, sig=bool(ph[m] < 0.05)))
    # fleets of 12 and 18 resources
    R, Tt, F = A8.fleet_ext()
    for (m, g), d in F.groupby(["fleet", "grid"]):
        Wd = A8._blk(d).pivot(index="block", columns="tag", values="weighted_loss")
        for al in ["ILS-adapted", "PSO", "DE", "MG-Greedy", "MG-LS", "CG-RR-ILS(0.01%)", "CG-RR-ILS(0.1%)"]:
            hl, lo, hi = _pct(Wd, al)
            cert = R[(R.m == m) & (R.grid == g) & (R.method == al)].cert.iloc[0]
            p_h = Tt[(Tt.m == m) & (Tt.grid == g) & (Tt.method == al)].p_holm.iloc[0]
            rows.append(dict(m=m, grid=str(g), method=al, cert=cert, hl=hl, lo=lo, hi=hi, sig=bool(p_h < 0.05)))
        if (m, g) == (12, 30):
            ex = A8._blk(pd.concat([pd.read_csv(f) for f in glob.glob(f"{RAW}/v9exact12_30_*.csv")]))
            Wd = Wd.join(ex.pivot(index="block", columns="tag", values="weighted_loss"))
            hl, lo, hi = _pct(Wd, "Exact-1S")
            ps = [AV.wil(Wd[o].values, Wd["Exact-1S"].values)[0] for o in ["RR-ILS", "CG-RR-ILS(0.01%)", "MG-LS", "ILS-adapted"]]
            rows.append(dict(m=12, grid="30", method="Exact-1S", cert=100 * ex.cert_gap_mean.mean(), hl=hl, lo=lo, hi=hi,
                             sig=bool(AV.holm(np.array(ps))[0] < 0.05)))
    K = pd.DataFrame(rows)
    K.to_csv(f"{TAB}/v10_keyfig_points.csv", index=False)
    return K


if __name__ == "__main__":
    print(points().round(3).to_string())
