"""Structural robustness (v13): paired comparisons against RR-ILS in each of the ten worlds."""
import glob, os, sys, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import analysis_v7 as AV, analysis_v9 as A9
OUTD = os.environ.get("ORIG_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results")); RAW = f"{OUTD}/raw"; TAB = f"{OUTD}/tables"
GR, PR, RUNS = [20, 30], ["Severe", "Extreme"], range(50)
CONTRASTS = [("MG-Greedy@12", "RR-ILS@12"), ("DE@12", "RR-ILS@12"), ("Rollout@6", "RR-ILS@6"), ("Rollout-SS@6", "RR-ILS@6")]


def base_iid():
    rows = []
    for g in GR:
        for p in PR:
            f = pd.read_csv(f"{RAW}/v8fleet12_{g}_{p}.csv"); f = f[f.tag.isin(["RR-ILS", "MG-Greedy", "DE"])].copy(); f["tag"] = f.tag + "@12"
            mn = pd.read_csv(f"{RAW}/mainnew_{g}_{p}.csv"); mn = mn[mn.tag.isin(["RR-ILS", "RR-ILS-Rollout"])].copy()
            mn["tag"] = mn.tag.map({"RR-ILS": "RR-ILS@6", "RR-ILS-Rollout": "Rollout@6"})
            ss = pd.read_csv(f"{RAW}/v9ss_{g}_{p}.csv").assign(tag="Rollout-SS@6")
            rows += [f, mn, ss]
    d = pd.concat(rows)[["grid", "profile", "run", "tag", "weighted_loss", "burned_cells", "containment_rate"]]
    return d[d.run.isin(RUNS)].assign(struct="base", land="iid")


def load():
    parts = [base_iid()]
    for f in sorted(glob.glob(f"{RAW}/v13_*.csv")):
        parts.append(pd.read_csv(f)[["grid", "profile", "run", "tag", "weighted_loss", "burned_cells", "containment_rate", "struct", "land"]])
    return pd.concat(parts)


def analyse():
    D = load(); out = []
    for (st, land), w in D.groupby(["struct", "land"]):
        P = w.pivot_table(index=["grid", "profile", "run"], columns="tag", values="weighted_loss").dropna()
        res = []
        for a, b in CONTRASTS:
            e, lo, hi, n = A9.hl_nz(P[a].values, P[b].values); d = P[a] - P[b]
            res.append(dict(struct=st, land=land, a=a, b=b, n=len(P), mean_b=P[b].mean(), pct=100 * d.mean() / P[b].mean(),
                            hl=e, hl_lo=lo, hl_hi=hi, hl_pct=100 * e / P[b].mean(), lo_pct=100 * lo / P[b].mean(), hi_pct=100 * hi / P[b].mean(),
                            win=int((d < -1e-9).sum()), tie=int((d.abs() <= 1e-9).sum()), loss=int((d > 1e-9).sum()), p=AV.wil(P[a].values, P[b].values)[0]))
        ph = AV.holm(np.array([r["p"] for r in res]))
        for r, q in zip(res, ph):
            r["p_holm"] = q
        cont = w.groupby("tag").containment_rate.mean()
        for r in res:
            r["cont_b"] = cont[r["b"]]
        out += res
    T = pd.DataFrame(out)
    # multiplicity across all worlds and contrasts, reported beside the per-world Holm adjustment
    T["p_holm_all"] = AV.holm(T.p.values)
    p = T.p.values; n = len(p); o = np.argsort(p); q = np.empty(n); prev = 1.0
    for rank in range(n - 1, -1, -1):
        i = o[rank]; prev = min(prev, p[i] * n / (rank + 1)); q[i] = prev
    T["q_bh_all"] = q
    T.to_csv(f"{TAB}/v13_robustness.csv", index=False)
    return T, D


if __name__ == "__main__":
    T, D = analyse(); pd.set_option("display.width", 250)
    print(T.round(3).to_string())
