"""All v7 experiments on the authors' original simulator. Resumable: each chunk is written to its own CSV."""
import json, os, sys, time
from multiprocessing import get_context
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import orig_ext as X

OUT = os.path.join(os.environ.get("ORIG_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results")), "raw"); os.makedirs(OUT, exist_ok=True)
GR = [10, 15, 20, 30]; PR = ["Moderate", "Severe", "Extreme"]
ORIG7 = ["Greedy", "ILS-adapted", "FPSO-inspired", "PSO", "GWO", "DE", "RH-PSO"]
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def run(specs, name, procs=2):
    path = os.path.join(OUT, name + ".csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    with get_context("fork").Pool(procs) as pool:
        rows = pool.map(X.episode, specs, chunksize=1)
    df = pd.DataFrame(rows); df.to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)
    return df


def by_condition(make, prefix):
    for g in GR:
        for p in PR:
            run(make(g, p), f"{prefix}_{g}_{p}")
        log(f"{prefix} {g}x{g} done")


phases = sys.argv[1].split(",") if len(sys.argv) > 1 else ["A", "B", "C", "D", "E", "F", "G", "I"]
PARAMS = os.path.join(OUT, "chosen_params_orig.json")

# ---------------- A: calibration of the look-ahead parameters on development scenarios (run ids 1000-1004)
if "A" in phases:
    test_seeds = {X.module(6).scenario_seed(g, p, r) for g in GR for p in PR for r in range(100)}
    dev = [(g, p, r) for g in [15, 20] for p in ["Severe", "Extreme"] for r in range(1000, 1005)]
    assert not ({X.module(6).scenario_seed(*d) for d in dev} & test_seeds)
    ROLL = [dict(L=6, M=10, H=2), dict(L=6, M=10, H=3), dict(L=4, M=16, H=3), dict(L=8, M=8, H=4)]
    UCB = [dict(L=8, N=64, H=4, c=0.3), dict(L=16, N=64, H=4, c=0.3), dict(L=8, N=64, H=4, c=1.0), dict(L=16, N=64, H=4, c=1.0)]
    specs = [dict(grid=g, profile=p, run=r, alg="RR-ILS-Rollout", P=c, tag=f"R#{k}") for k, c in enumerate(ROLL) for (g, p, r) in dev]
    specs += [dict(grid=g, profile=p, run=r, alg="Flat-UCB", P=c, tag=f"U#{k}") for k, c in enumerate(UCB) for (g, p, r) in dev]
    cal = run(specs, "calibration_dev")
    m = cal.groupby("tag").weighted_loss.mean()
    kr = int(m[[t for t in m.index if t.startswith("R#")]].idxmin().split("#")[1])
    ku = int(m[[t for t in m.index if t.startswith("U#")]].idxmin().split("#")[1])
    json.dump(dict(rollout=ROLL[kr], ucb=UCB[ku], dev_means=m.round(4).to_dict()), open(PARAMS, "w"), indent=1)
    log(f"A calibration: {m.round(3).to_dict()} -> rollout {ROLL[kr]}, ucb {UCB[ku]}")

CH = json.load(open(PARAMS)); PRO = CH["rollout"]; PUCB = CH["ucb"]

# ---------------- B: main benchmark, 100 scenarios per condition
if "B" in phases:
    by_condition(lambda g, p: [dict(grid=g, profile=p, run=r, alg=a, P=(PRO if a == "RR-ILS-Rollout" else None), cert=True)
                               for a in ["RR-ILS", "Exact-1S", "RR-ILS-Rollout"] for r in range(100)], "mainnew")
    by_condition(lambda g, p: [dict(grid=g, profile=p, run=r, alg=a) for a in ORIG7 for r in range(30, 100)], "main7")

# ---------------- C: leave-one-out variants (360 scenarios)
if "C" in phases:
    by_condition(lambda g, p: [dict(grid=g, profile=p, run=r, alg=a, cert=True) for a in X.LOO for r in range(30)], "loo")

# ---------------- D: misspecified decision model
if "D" in phases:
    for lev in [1, 2, 3]:
        by_condition(lambda g, p: [dict(grid=g, profile=p, run=r, alg=a, P=(PRO if a == "RR-ILS-Rollout" else None), misspec=lev, tag=f"{a}|{lev}")
                                   for a in ["RR-ILS", "RR-ILS-Rollout"] for r in range(30)], f"misspec{lev}")

# ---------------- E: rollout sensitivity, base policies, flat UCB
if "E" in phases:
    # one parameter at a time around the calibrated setting (L=4, M=16, H=3 on the original simulator)
    conf = {"H1": dict(H=1), "H2": dict(H=2), "H6": dict(H=6), "L2": dict(L=2), "L8": dict(L=8), "L16": dict(L=16),
            "M4": dict(M=4), "M8": dict(M=8), "M32": dict(M=32), "base_op": dict(base="op"), "base_rrils": dict(base="rrils", B_in=500)}
    def mk(g, p):
        sp = [dict(grid=g, profile=p, run=r, alg="RR-ILS-Rollout", P={**PRO, **c}, tag=k) for k, c in conf.items() for r in range(30)]
        return sp + [dict(grid=g, profile=p, run=r, alg="Flat-UCB", P=PUCB, tag="Flat-UCB") for r in range(30)]
    by_condition(mk, "lookahead")

# ---------------- F: fleet size (Extreme, 20x20 and 30x30)
if "F" in phases:
    for m in [12, 18, 24]:
        X.module(m)
    for m in [6, 12, 18, 24]:
        algs = ["ILS-adapted", "PSO", "DE"] if m == 6 else ["Greedy", "ILS-adapted", "PSO", "DE", "RR-ILS", "RR-ILS-Rollout"]
        for g in [20, 30]:
            run([dict(grid=g, profile="Extreme", run=r, alg=a, m=m, P=(PRO if a == "RR-ILS-Rollout" else None), cert=(a != "Greedy"))
                 for a in algs for r in range(30)], f"fleet{m}_{g}")
        log(f"F fleet {m} done")

# ---------------- G: exact scaling on 30x30 Extreme states
if "G" in phases and not os.path.exists(os.path.join(OUT, "mip_scaling.csv")):
    src = open(os.path.join(HERE, "wildfire_exact_h1_rrils.py")).read()
    rows = []
    for m in [6, 8, 10, 12]:
        W = X.module(m); ns = {"np": np, "wf": W}
        exec(src[src.index("def advance_no_suppression"):src.index("def fire_cell_cost")], ns)
        for r in range(10 if m < 12 else 5):
            sc = X.build_scenario_ext(W, 30, "Extreme", r, W.MAX_STEPS[30])
            active, locs = ns["advance_no_suppression"](sc, 2); cap = W.CANDIDATE_CAPS[30]
            S = X.OrigSurrogate(W, sc, active, locs, cap)
            t0 = time.perf_counter(); a, res, nv = X.exact_onestep(S, time_limit=120); t_mip = time.perf_counter() - t0
            Jex = S.J(a) if a is not None else np.nan
            fun = W.make_fun(sc, active, locs, 1, cap)
            t0 = time.perf_counter(); x = X.rr_ils_ext(W, fun, sc, active, locs, cap, W.search_seed(30, "Extreme", r, 2, "RR-ILS"), 5000, S=S); t_rr = time.perf_counter() - t0
            Jrr = S.J(S.to_idx(W.decode_first(sc, x, 1, active, locs, cap)))
            t0 = time.perf_counter(); lb = X.lagrangian_bound(S, Jrr); t_lb = time.perf_counter() - t0
            rows.append(dict(m=m, run=r, K=S.K, columns=nv, mip_status=res.status, mip_time=t_mip, J_exact=Jex, J_rrils=Jrr, rrils_time=t_rr,
                             bound=lb, bound_time=t_lb, rrils_gap_pct=100 * (Jrr - Jex) / Jex, bound_gap_pct=100 * (Jex - lb) / Jex))
            log(f"G m={m} run={r} K={S.K} mip {t_mip:.2f}s")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "mip_scaling.csv"), index=False)
# ---------------- I: nested-ablation variants of the original study, re-run with per-epoch certificates
if "I" in phases:
    by_condition(lambda g, p: [dict(grid=g, profile=p, run=r, alg=a, cert=True) for a in ["ILS-base", "ILS-R", "ILS-RR"] for r in range(30)], "nested")
log("ALL DONE")
