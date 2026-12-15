import os
import sys, time, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orig_ext as X
RAW = os.path.join(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results"), "raw")
PRO = json.load(open(f"{RAW}/chosen_params_orig.json"))["rollout"]
ref = pd.read_csv(f"{RAW}/mainnew_20_Severe.csv"); ok = True
for r in [0, 7]:
    e = X.episode(dict(grid=20, profile="Severe", run=r, alg="RR-ILS-Rollout-S", P={**PRO, "split_z": 1e9}))
    s = ref[(ref.algorithm == "RR-ILS") & (ref.run == r)].weighted_loss.iloc[0]
    print("split-inf==RR-ILS", r, e["weighted_loss"], s); ok &= abs(e["weighted_loss"] - s) < 1e-9
    e = X.episode(dict(grid=20, profile="Severe", run=r, alg="RR-ILS-Rollout", P=PRO))
    s = ref[(ref.algorithm == "RR-ILS-Rollout") & (ref.run == r)].weighted_loss.iloc[0]; ok &= abs(e["weighted_loss"] - s) < 1e-9
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wildfire_exact_h1_rrils.py")).read()
mip = pd.read_csv(f"{RAW}/mip_scaling.csv")
for m in [6, 8, 10, 12]:
    W = X.module(m); ns = {"np": np, "wf": W}
    exec(src[src.index("def advance_no_suppression"):src.index("def fire_cell_cost")], ns)
    diffs, secs = [], []
    for r in range(10 if m < 12 else 5):
        sc = X.build_scenario_ext(W, 30, "Extreme", r, W.MAX_STEPS[30]); active, locs = ns["advance_no_suppression"](sc, 2); cap = W.CANDIDATE_CAPS[30]
        S = X.OrigSurrogate(W, sc, active, locs, cap)
        J, st, sec = X.exact_typecount(S, 600)
        row = mip[(mip.m == m) & (mip.run == r)].iloc[0]; secs.append(sec)
        if m < 12:
            diffs.append(abs(J - row.J_exact) / row.J_exact)
        else:
            print(f"m=12 run={r}: J*={J:.6f} status={st} {sec:.1f}s  RR-ILS {row.J_rrils:.6f} LB {row.bound:.6f}  true gap {100*(row.J_rrils-J)/J:.4f}%  slack {100*(J-row.bound)/J:.4f}%")
    if m < 12:
        print(f"m={m}: max rel diff to set partitioning {max(diffs):.2e}, mean {np.mean(secs):.2f}s max {np.max(secs):.2f}s"); ok &= max(diffs) < 1e-7
print("ALL OK" if ok else "CHECK FAILED")
