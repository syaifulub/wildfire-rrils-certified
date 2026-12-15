"""v10 experiments: P preventive-deployment variant (A6), A SAA look-ahead (A5), S scaling map of the type-count
structure (A2), D delta-optimal selection test (A3). Resumable; one CSV per chunk."""
import json, os, sys, time
from multiprocessing import get_context
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import orig_ext as X, v10_ext as V
OUT = os.path.join(os.environ.get("ORIG_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results")), "raw")
GR = [10, 15, 20, 30]; PR = ["Moderate", "Severe", "Extreme"]; T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def run(fn, specs, name, procs=2, extra=None):
    path = os.path.join(OUT, name + ".csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    with get_context("fork").Pool(procs) as pool:
        rows = pool.map(fn, specs, chunksize=1)
    if extra:
        E = [d for r in rows for d in r.pop(extra, [])]
        pd.DataFrame(E).to_csv(os.path.join(OUT, name + f"_{extra}.csv"), index=False)
    df = pd.DataFrame(rows); df.to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)
    return df


def scaling_state(args):
    P_, m, r = args
    pw, en, sp = V.fleet(P_, m); W = V.module_custom(pw, en, sp)
    src = open(os.path.join(HERE, "wildfire_exact_h1_rrils.py")).read(); ns = {"np": np, "wf": W}
    exec(src[src.index("def advance_no_suppression"):src.index("def fire_cell_cost")], ns)
    sc = X.build_scenario_ext(W, 30, "Extreme", r, W.MAX_STEPS[30]); active, locs = ns["advance_no_suppression"](sc, 2)
    cap = W.CANDIDATE_CAPS[30]; S = X.OrigSurrogate(W, sc, active, locs, cap); C, T = V.n_combos(S)
    row = dict(types=T, m=m, run=r, K=S.K, combos=C, y_vars=S.K * C)
    t0 = time.perf_counter(); a_ls, _ = X.local_search(S, X.mg_greedy(S)); row["mgls_s"] = time.perf_counter() - t0; row["J_mgls"] = S.J(a_ls)
    fun = W.make_fun(sc, active, locs, 1, cap)
    t0 = time.perf_counter(); x = X.rr_ils_ext(W, fun, sc, active, locs, cap, W.search_seed(30, "Extreme", r, 2, "RR-ILS"), 5000, S=S)
    a_rr = S.to_idx(W.decode_first(sc, x, 1, active, locs, cap)); row["rrils_s"] = time.perf_counter() - t0; row["J_rrils"] = S.J(a_rr)
    if C <= 60000:
        t0 = time.perf_counter(); lb = X.lagrangian_bound(S, min(row["J_rrils"], row["J_mgls"])); row["bound_s"] = time.perf_counter() - t0; row["LB"] = lb
        t0 = time.perf_counter(); a_cg, st = X.cg_rrils(W, sc, active, locs, cap, W.search_seed(30, "Extreme", r, 2, "RR-ILS"), 5000, S); row["cg_s"] = time.perf_counter() - t0
        row["J_cg"] = S.J(a_cg); row["cg_stage"] = st
    if S.K * C <= 600_000:
        J, stt, sec = X.exact_typecount(S, 120.0); row.update(J_opt=J, mip_status=int(stt), mip_s=sec)
    return row


phases = sys.argv[1].split(",") if len(sys.argv) > 1 else ["P", "D", "A", "S"]
if "P" in phases:
    for g in [20, 30]:
        for p in ["Severe", "Extreme"]:
            sp = [dict(grid=g, profile=p, run=r, alg=a, P=(dict(H=3, M=16, diag_Mref=32) if a == "P-rollout" else {}), tag=a)
                  for a in ["P-active", "P-onestep", "P-rollout"] for r in range(20)]
            run(V.episode_prev, sp, f"v10prev_{g}_{p}", extra="diag")
        log(f"P {g}x{g} done")
if "D" in phases:
    X.module(12)
    for p in PR:
        sp = [dict(grid=30, profile=p, run=r, alg=a, m=12, P=dict(delta=1e-3), cert=False, tag=a) for a in ["Exact-delta-risk", "Exact-delta-random"] for r in range(50)]
        run(V.episode_v10, sp, f"v10delta12_30_{p}")
        log(f"D {p} done")
if "A" in phases:
    for g in GR:
        for p in PR:
            run(V.episode_v10, [dict(grid=g, profile=p, run=r, alg="SAA", P=dict(L=4, N=6), cert=True, tag="SAA") for r in range(10)], f"v10saa_{g}_{p}")
        log(f"A {g}x{g} done")
if "S" in phases:
    path = os.path.join(OUT, "v10scaling.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    for P_ in [3, 5, 7]:
        for m in [24, 48, 96]:
            for r in range(3):
                if len(done) and ((done.types == P_) & (done.m == m) & (done.run == r)).any():
                    continue
                row = scaling_state((P_, m, r)); row["types"] = P_
                done = pd.concat([done, pd.DataFrame([row])]); done.to_csv(path, index=False)
            log(f"S types={P_} m={m} done")
    log("S done")
log("ALL DONE")
