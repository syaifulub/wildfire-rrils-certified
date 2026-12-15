import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, orig_ext as X, v13_ext as V
PRO = json.load(open(os.path.join(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results"), "raw", "chosen_params_orig.json")))['rollout']
# 1. struct=base, land=iid reproduces the original episode exactly
for alg, m, P in [("RR-ILS", 6, None), ("RR-ILS-Rollout", 6, PRO), ("MG-Greedy", 12, None), ("DE", 12, None)]:
    for g, p, r in [(20, "Severe", 3), (30, "Extreme", 1)]:
        a = X.episode(dict(grid=g, profile=p, run=r, alg=alg, m=m, P=P))
        b = V.episode_struct(dict(grid=g, profile=p, run=r, alg=alg, m=m, P=P, struct="base", land="iid"))
        assert abs(a['weighted_loss'] - b['weighted_loss']) < 1e-9 and a['burned_cells'] == b['burned_cells'], (alg, g, p, r, a['weighted_loss'], b['weighted_loss'])
print("base/iid reproduces X.episode: OK")
# 2. corr landscape keeps marginals and hotspots
W = X.module(6); sc = X.build_scenario_ext(W, 30, "Severe", 2, W.MAX_STEPS[30]); sc.update(grid=30, profile="Severe", run_id=2)
c = V.corr_landscape(W, sc)
for k in ["fuel", "slope"]:
    print(k, "iid range", sc[k].min().round(3), sc[k].max().round(3), "corr range", c[k].min().round(3), c[k].max().round(3))
def moran(z):
    zc = z - z.mean(); num = (zc[1:, :] * zc[:-1, :]).sum() + (zc[:, 1:] * zc[:, :-1]).sum(); den = (zc ** 2).sum()
    n_pairs = zc[1:, :].size + zc[:, 1:].size
    return (z.size / n_pairs) * num / den
for k in ["fuel", "slope", "value"]:
    print(k, "Moran I iid %.2f corr %.2f" % (moran(sc[k]), moran(c[k])))
print("ignitions unchanged:", np.array_equal(sc['active'], c['active']))
# 3. timing and loss level of every simulator (RR-ILS, 6 resources)
for land in ["iid", "corr"]:
    for st in V.STRUCTS:
        t0 = time.time(); L = [V.episode_struct(dict(grid=30, profile="Severe", run=r, alg="RR-ILS", struct=st, land=land))['weighted_loss'] for r in range(4)]
        print(land, st, "mean loss %.1f" % np.mean(L), "%.1fs/ep" % ((time.time() - t0) / 4))
