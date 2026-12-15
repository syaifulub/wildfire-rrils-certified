import os
import sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, orig_ext as X, v13_ext as V
PRO = json.load(open(os.path.join(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results"), "raw", "chosen_params_orig.json")))['rollout']
# real/ordinal unchanged after refactoring: compare with stored v13_base_real episodes
st = pd.read_csv(os.path.join(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results"), "raw", "v13_base_real.csv"))
for r in [0, 7]:
    e = V.episode_struct(dict(grid=20, profile="Severe", run=r, alg="RR-ILS", m=12, struct="base", land="real"))
    old = st[(st.grid == 20) & (st.profile == "Severe") & (st.run == r) & (st.tag == "RR-ILS@12")].weighted_loss.iloc[0]
    assert abs(e['weighted_loss'] - old) < 1e-9, (e['weighted_loss'], old)
print("real/ordinal reproduces v13: OK")
a = X.episode(dict(grid=30, profile="Extreme", run=1, alg="RR-ILS", m=6))
b = V.episode_struct(dict(grid=30, profile="Extreme", run=1, alg="RR-ILS", m=6, struct="base", land="iid"))
assert abs(a['weighted_loss'] - b['weighted_loss']) < 1e-9; print("base/iid reproduces X.episode: OK")
for fm in ["uniform", "twoclass"]:
    e = V.episode_struct(dict(grid=20, profile="Severe", run=0, alg="RR-ILS", m=6, struct="base", land="real", fuelmap=fm)); print(fm, e['weighted_loss'])
t0 = time.time(); e = V.episode_struct(dict(grid=30, profile="Extreme", run=0, alg="Rollout-diag", m=6, P={**PRO, "diag_Mref": 256}, struct="base", land="corr"))
print("diag episode %.1fs, epochs with diag %d" % (time.time() - t0, len(e.get('diag', []))))
