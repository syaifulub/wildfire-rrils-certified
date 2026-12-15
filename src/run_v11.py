"""v11: (B) RR-ILS with a budget scaled to the fleet size on the scaling-map states; (D2) delta-optimal selection
test extended to runs 50-99 per profile. Resumable."""
import os, sys, time
from multiprocessing import get_context
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import orig_ext as X, v10_ext as V
OUT = os.path.join(os.environ.get("ORIG_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results")), "raw"); T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:7.0f}s] {m}", flush=True)


def budget_state(P_, m, r):
    pw, en, sp = V.fleet(P_, m); W = V.module_custom(pw, en, sp)
    src = open(os.path.join(HERE, "wildfire_exact_h1_rrils.py")).read(); ns = {"np": np, "wf": W}
    exec(src[src.index("def advance_no_suppression"):src.index("def fire_cell_cost")], ns)
    sc = X.build_scenario_ext(W, 30, "Extreme", r, W.MAX_STEPS[30]); active, locs = ns["advance_no_suppression"](sc, 2)
    cap = W.CANDIDATE_CAPS[30]; S = X.OrigSurrogate(W, sc, active, locs, cap)
    charge = int(sum(len(f) for f in S.feas))
    row = dict(types=P_, m=m, run=r, K=S.K, mg_charge=charge, J_mg=S.J(X.mg_greedy(S)))
    fun = W.make_fun(sc, active, locs, 1, cap)
    for B in [5000, 5000 * m // 6]:
        t0 = time.perf_counter()
        x = X.rr_ils_ext(W, fun, sc, active, locs, cap, W.search_seed(30, "Extreme", r, 2, "RR-ILS"), B, S=S)
        a = S.to_idx(W.decode_first(sc, x, 1, active, locs, cap))
        row[f"J_rr_{'fixed' if B == 5000 else 'scaled'}"] = S.J(a); row[f"t_rr_{'fixed' if B == 5000 else 'scaled'}"] = time.perf_counter() - t0
    row["B_scaled"] = 5000 * m // 6
    return row


phases = sys.argv[1].split(",") if len(sys.argv) > 1 else ["B", "D2"]
if "B" in phases:
    path = os.path.join(OUT, "v11budget.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    for P_ in [3, 5, 7]:
        for m in [24, 48, 96]:
            for r in range(3):
                if len(done) and ((done.types == P_) & (done.m == m) & (done.run == r)).any():
                    continue
                done = pd.concat([done, pd.DataFrame([budget_state(P_, m, r)])]); done.to_csv(path, index=False)
            log(f"B types={P_} m={m}")
if "D2" in phases:
    X.module(12)
    for p in ["Moderate", "Severe", "Extreme"]:
        path = os.path.join(OUT, f"v10delta12_30_{p}_b.csv")
        if os.path.exists(path):
            continue
        sp = [dict(grid=30, profile=p, run=r, alg=a, m=12, P=dict(delta=1e-3), cert=False, tag=a)
              for a in ["Exact-delta-risk", "Exact-delta-random"] for r in range(50, 100)]
        with get_context("fork").Pool(2) as pool:
            rows = pool.map(V.episode_v10, sp, chunksize=1)
        df = pd.DataFrame(rows); df.to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)
        log(f"D2 {p} done")
log("ALL DONE")
