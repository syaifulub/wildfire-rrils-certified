import sys, os, time, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orig_ext as X
RAW = os.path.join(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results"), "raw")
PRO = json.load(open(f"{RAW}/chosen_params_orig.json"))["rollout"]
ok = True
# (a) reproduction of stored episodes after the code changes
ref = pd.read_csv(f"{RAW}/mainnew_20_Severe.csv")
for alg in ["RR-ILS", "RR-ILS-Rollout"]:
    for r in [0, 7]:
        e = X.episode(dict(grid=20, profile="Severe", run=r, alg=alg, P=PRO if "Roll" in alg else None))
        s = ref[(ref.algorithm == alg) & (ref.run == r)].weighted_loss.iloc[0]
        print("repro", alg, r, e["weighted_loss"], s); ok &= abs(e["weighted_loss"] - s) < 1e-9
# (b) selective rollout with an unreachable threshold reproduces RR-ILS; (c) diag run reproduces the rollout
for r in [0, 7]:
    e = X.episode(dict(grid=20, profile="Severe", run=r, alg="RR-ILS-Rollout-S", P={**PRO, "select_z": 1e9}))
    s = ref[(ref.algorithm == "RR-ILS") & (ref.run == r)].weighted_loss.iloc[0]
    print("sel-inf==RR-ILS", r, e["weighted_loss"], s); ok &= abs(e["weighted_loss"] - s) < 1e-9
    e = X.episode(dict(grid=20, profile="Severe", run=r, alg="Rollout-diag", P={**PRO, "diag_Mref": 32}))
    s = ref[(ref.algorithm == "RR-ILS-Rollout") & (ref.run == r)].weighted_loss.iloc[0]
    print("diag==Rollout", r, e["weighted_loss"], s, len(e.get("diag", []))); ok &= abs(e["weighted_loss"] - s) < 1e-9
# (d) MG-LS against exact optima of the scaling states; (e) two-step surrogate: diminishing returns and bound <= MIP optimum
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wildfire_exact_h1_rrils.py")).read()
mip = pd.read_csv(f"{RAW}/mip_scaling.csv")
rng = np.random.default_rng(1)
for m in [6, 8, 10]:
    W = X.module(m); ns = {"np": np, "wf": W}
    exec(src[src.index("def advance_no_suppression"):src.index("def fire_cell_cost")], ns)
    gaps = []
    for r in range(10):
        sc = X.build_scenario_ext(W, 30, "Extreme", r, W.MAX_STEPS[30]); active, locs = ns["advance_no_suppression"](sc, 2); cap = W.CANDIDATE_CAPS[30]
        S = X.OrigSurrogate(W, sc, active, locs, cap)
        a, _ = X.local_search(S, X.mg_greedy(S)); Jex = mip[(mip.m == m) & (mip.run == r)].J_exact.iloc[0]
        gaps.append(100 * (S.J(a) - Jex) / Jex)
        if m == 6 and r < 3:
            for gam in [0.5, 1.0]:
                md = X.two_step_model(W, sc, gam); S2 = X.OrigSurrogate(W, md, active, locs, cap)
                # diminishing returns of the benefit h_i(0)-h_i(u) in u for every candidate (grid of loads)
                us = np.linspace(0, 3, 61); H = np.array([[S2.h(i, u) for u in us] for i in range(S2.K)])
                d1 = np.diff(H, axis=1); viol = (np.diff(d1, axis=1) < -1e-12).sum()   # h convex & nonincreasing => benefit concave
                ae, res, nv = X.exact_onestep(S2); Jx = S2.J(ae); lb = X.lagrangian_bound(S2, Jx)
                aa, _ = X.local_search(S2, X.mg_greedy(S2))
                print(f"2S gamma={gam} run={r}: monotone={np.all(d1 <= 1e-12)} convexity_viol={viol} bound<=opt={lb <= Jx + 1e-9} gap_bound={100*(Jx-lb)/Jx:.4f}% MG-LS gap={100*(S2.J(aa)-Jx)/Jx:.4f}%")
                ok &= bool(np.all(d1 <= 1e-12)) and viol == 0 and lb <= Jx + 1e-9
    print(f"MG-LS vs exact m={m}: mean gap {np.mean(gaps):.4f}% max {np.max(gaps):.4f}% optimal {np.sum(np.array(gaps) < 1e-9)}/10")
# (f) CG-RR-ILS episode: certified allocations and stage counts
for m, g in [(6, 30), (12, 30)]:
    t0 = time.time(); e = X.episode(dict(grid=g, profile="Extreme", run=3, alg="CG-RR-ILS", m=m, cert=True))
    e2 = X.episode(dict(grid=g, profile="Extreme", run=3, alg="RR-ILS", m=m, cert=True))
    print(f"CG m={m}: loss {e['weighted_loss']:.2f} (RR-ILS {e2['weighted_loss']:.2f}) cert {100*e['cert_gap_mean']:.4f}% (RR-ILS {100*e2['cert_gap_mean']:.4f}%) stage1 {e['cg_stage1_frac']:.2f} opt_time {e['opt_time_s']:.2f}s (RR-ILS {e2['opt_time_s']:.2f}s)")
print("ALL OK" if ok else "SOME CHECK FAILED")
