import os
import sys, time, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orig_ext as X, v10_ext as V
ok = True
# (1) P-active with no protection reproduces the exact one-step policy of the original simulator
for g, p, r in [(20, "Severe", 0), (30, "Extreme", 1)]:
    e1 = X.episode(dict(grid=g, profile=p, run=r, alg="Exact-1S-TC"))
    e2 = V.episode_prev(dict(grid=g, profile=p, run=r, alg="P-active"))
    print("P-active==Exact-1S-TC", g, p, r, e1["weighted_loss"], e2["weighted_loss"]); ok &= abs(e1["weighted_loss"] - e2["weighted_loss"]) < 1e-9
# (2) delta-optimal allocations
W = X.module(12)
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wildfire_exact_h1_rrils.py")).read(); ns = {"np": np, "wf": W}
exec(src[src.index("def advance_no_suppression"):src.index("def fire_cell_cost")], ns)
sc = X.build_scenario_ext(W, 30, "Extreme", 0, W.MAX_STEPS[30]); active, locs = ns["advance_no_suppression"](sc, 2)
S = X.OrigSurrogate(W, sc, active, locs, W.CANDIDATE_CAPS[30])
t0 = time.time(); a, J0, Ja = V.delta_alloc(S, 1e-3, "risk"); print("delta risk", J0, Ja, (Ja - J0) / J0, time.time() - t0, "risk cover", S.rho[a].sum(), "vs exact", S.rho[V.exact_alloc(S)[0]].sum())
a, J0, Jr = V.delta_alloc(S, 1e-3, "random", seed=1); print("delta random", (Jr - J0) / J0)
ok &= (Ja - J0) / J0 <= 1e-3 + 1e-9
# (3) SAA timing
W6 = X.module(6); W6.ALG_OFFSET.setdefault("SAA", 239)
sc6 = X.build_scenario_ext(W6, 30, "Severe", 0, W6.MAX_STEPS[30])
st = (sc6['active'].copy(), sc6['burned'].copy(), np.zeros((30, 30), np.int64), sc6['locs'].copy())
t0 = time.time(); c, S6 = V.saa_choose(W6, sc6, st, W6.CANDIDATE_CAPS[30], 30, "Severe", 0, 0, dict(L=4, N=8)); print("SAA epoch time", round(time.time() - t0, 2))
# (4) preventive variant
for alg, P in [("P-onestep", {}), ("P-rollout", dict(L=4, H=3, M=16, diag_Mref=32))]:
    t0 = time.time(); e = V.episode_prev(dict(grid=20, profile="Severe", run=0, alg=alg, P=P))
    print(alg, e["weighted_loss"], "frontier share", round(e["frontier_share"], 3), "time", round(time.time() - t0, 1), "diag rows", len(e.get("diag", [])))
# (5) custom fleets
for P_, m in [(3, 24), (5, 24), (7, 24), (5, 48)]:
    pw, en, sp = V.fleet(P_, m); Wc = V.module_custom(pw, en, sp)
    ns = {"np": np, "wf": Wc}; exec(src[src.index("def advance_no_suppression"):src.index("def fire_cell_cost")], ns)
    scc = X.build_scenario_ext(Wc, 30, "Extreme", 0, Wc.MAX_STEPS[30]); act, lc = ns["advance_no_suppression"](scc, 2)
    Sc = X.OrigSurrogate(Wc, scc, act, lc, Wc.CANDIDATE_CAPS[30]); C, T = V.n_combos(Sc)
    print("fleet", P_, m, "types", T, "combos", C)
print("ALL OK" if ok else "CHECK FAILED")
