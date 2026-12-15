import os
import sys, time, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, orig_ext as X, v13_ext as V, v14_real as R
for g in [20, 30]:
    w = R.windows(g); print(g, len(w), collections.Counter(n for n, _, _ in w))
W = X.module(6)
codes = collections.Counter()
for name in R.LANDS:
    L = R.landscape(name)
    for (n, y0, x0) in R.windows(30):
        if n == name:
            c = L["codes"][y0:y0 + 30, x0:x0 + 30]; codes.update(c.astype(int).ravel().tolist())
print("fuel codes in 30x30 windows:", codes.most_common(12))
sc = X.build_scenario_ext(W, 30, "Severe", 0, W.MAX_STEPS[30]); sc.update(grid=30, profile="Severe", run_id=0)
r = R.real_landscape(W, sc)
print(r['real_window'], "fuel share", (r['fuel'] > 0).mean().round(3), "mean sp", r['sp'][r['sp'] > 0].mean().round(3), "orig mean sp", sc['sp'][sc['sp'] > 0].mean().round(3), "wa", round(r['wa'], 3))
for st in ["base", "rweather"]:
    t0 = time.time(); L = []
    for run in range(6):
        e = V.episode_struct(dict(grid=30, profile="Severe", run=run, alg="RR-ILS", struct=st, land="real")); L.append(e['weighted_loss'])
    print(st, "mean loss %.1f" % np.mean(L), "%.2fs/ep" % ((time.time() - t0) / 6), e['window'])
