"""v8 experiments on the authors' original simulator (resumable; one CSV per chunk).
Phases: K calibration of the two-step surrogate (development runs 1000-1009), N new methods on the 1200 test scenarios,
Q look-ahead diagnostics on the 360 secondary scenarios, F fleet extension (12 and 18 resources, 100 scenarios, 3 profiles).
Fixed a priori (not tuned): CG-RR-ILS eps in {1e-4, 1e-3}; selective-rollout threshold z = 1.645; Mref = 256."""
import json, os, sys, time
from multiprocessing import get_context
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import orig_ext as X

OUT = os.path.join(os.environ.get("ORIG_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results")), "raw"); os.makedirs(OUT, exist_ok=True)
GR = [10, 15, 20, 30]; PR = ["Moderate", "Severe", "Extreme"]
T0 = time.time()
PRO = json.load(open(os.path.join(OUT, "chosen_params_orig.json")))["rollout"]
Z_SEL, MREF, GAMMAS = 1.645, 256, [0.25, 0.5, 1.0]
PARAMS8 = os.path.join(OUT, "chosen_params_v8.json")


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def run(specs, name, procs=2, diag=False):
    path = os.path.join(OUT, name + ".csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    with get_context("fork").Pool(procs) as pool:
        rows = pool.map(X.episode, specs, chunksize=1)
    if diag:
        D = [d for r in rows for d in r.pop("diag", [])]
        pd.DataFrame(D).to_csv(os.path.join(OUT, name + "_diag.csv"), index=False)
    df = pd.DataFrame(rows); df.to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)
    return df


phases = sys.argv[1].split(",") if len(sys.argv) > 1 else ["K", "N", "Q", "F"]

# ---------------- K: two-step surrogate, gamma chosen on development scenarios only
if "K" in phases and not os.path.exists(PARAMS8):
    test_seeds = {X.module(6).scenario_seed(g, p, r) for g in GR for p in PR for r in range(100)}
    dev = [(g, p, r) for g in GR for p in PR for r in range(1000, 1010)]
    assert not ({X.module(6).scenario_seed(*d) for d in dev} & test_seeds)
    specs = [dict(grid=g, profile=p, run=r, alg="RR-ILS", tag="RR-ILS") for (g, p, r) in dev]
    specs += [dict(grid=g, profile=p, run=r, alg="RR-ILS-2S", two_step=gm, tag=f"2S#{gm}") for gm in GAMMAS for (g, p, r) in dev]
    cal = run(specs, "calibration_dev_2s")
    m = cal.groupby("tag").weighted_loss.mean()
    gbest = min(GAMMAS, key=lambda gm: m[f"2S#{gm}"])
    json.dump(dict(gamma=gbest, eps=[1e-4, 1e-3], select_z=Z_SEL, Mref=MREF, dev_means=m.round(4).to_dict()), open(PARAMS8, "w"), indent=1)
    log(f"K calibration: {m.round(3).to_dict()} -> gamma {gbest}")
CH8 = json.load(open(PARAMS8)) if os.path.exists(PARAMS8) else None


def new_specs(g, p, runs, m=6, with_2s=True, with_sel=True):
    sp = [dict(grid=g, profile=p, run=r, alg=a, m=m, cert=True, tag=a) for a in ["MG-Greedy", "MG-LS"] for r in runs]
    sp += [dict(grid=g, profile=p, run=r, alg="CG-RR-ILS", m=m, P=dict(eps=e), cert=True, tag=f"CG-RR-ILS({100 * e:g}%)")
           for e in CH8["eps"] for r in runs]
    if with_2s:
        sp += [dict(grid=g, profile=p, run=r, alg="RR-ILS-2S", two_step=CH8["gamma"], cert=True, tag="RR-ILS-2S") for r in runs]
    if with_sel:
        sp += [dict(grid=g, profile=p, run=r, alg="RR-ILS-Rollout-S", P={**PRO, "select_z": CH8["select_z"]}, cert=True, tag="RR-ILS-Rollout-S")
               for r in runs]
    return sp


# ---------------- N: new methods on the 1200 test scenarios of the main benchmark
if "N" in phases:
    for g in GR:
        for p in PR:
            run(new_specs(g, p, range(100)), f"v8main_{g}_{p}")
        log(f"N {g}x{g} done")

# ---------------- Q: look-ahead diagnostics (rollout trajectory, every candidate re-evaluated with Mref paths)
if "Q" in phases:
    for g in GR:
        for p in PR:
            run([dict(grid=g, profile=p, run=r, alg="Rollout-diag", P={**PRO, "diag_Mref": CH8["Mref"]}, tag="Rollout-diag") for r in range(30)],
                f"v8diag_{g}_{p}", diag=True)
        log(f"Q {g}x{g} done")

# ---------------- F: fleet extension: 12 and 18 resources, 100 scenarios, all profiles, 20x20 and 30x30
if "F" in phases:
    for m in [12, 18]:
        X.module(m)
    for m in [12, 18]:
        for g in [20, 30]:
            for p in PR:
                sp = [dict(grid=g, profile=p, run=r, alg=a, m=m, P=(PRO if a == "RR-ILS-Rollout" else None), cert=True, tag=a)
                      for a in ["Greedy", "ILS-adapted", "PSO", "DE", "RR-ILS", "RR-ILS-Rollout"] for r in range(100)]
                sp += new_specs(g, p, range(100), m=m, with_2s=False, with_sel=False)
                run(sp, f"v8fleet{m}_{g}_{p}")
            log(f"F fleet {m} {g}x{g} done")
# ---------------- K2/N2: two-step surrogate after the fix of two_step_model (the objective rh_obj now evaluates the
# two-step surrogate exactly; the earlier RR-ILS-2S runs optimized the one-step objective with two-step candidates and are discarded)
P2S = os.path.join(OUT, "chosen_params_v8_2s.json")
if "K2" in phases and not os.path.exists(P2S):
    test_seeds = {X.module(6).scenario_seed(g, p, r) for g in GR for p in PR for r in range(100)}
    dev = [(g, p, r) for g in GR for p in PR for r in range(1000, 1010)]
    assert not ({X.module(6).scenario_seed(*d) for d in dev} & test_seeds)
    cal0 = pd.read_csv(os.path.join(OUT, "calibration_dev_2s.csv")); cal0 = cal0[cal0.tag == "RR-ILS"]
    cal = run([dict(grid=g, profile=p, run=r, alg="RR-ILS-2S", two_step=gm, tag=f"2S#{gm}") for gm in GAMMAS for (g, p, r) in dev], "calibration_dev_2s_v2")
    m = pd.concat([cal0, cal]).groupby("tag").weighted_loss.mean()
    gbest = min(GAMMAS, key=lambda gm: m[f"2S#{gm}"])
    json.dump(dict(gamma=gbest, dev_means=m.round(4).to_dict()), open(P2S, "w"), indent=1)
    log(f"K2 calibration: {m.round(3).to_dict()} -> gamma {gbest}")
if "N2" in phases:
    G2 = json.load(open(P2S))["gamma"]
    for g in GR:
        for p in PR:
            run([dict(grid=g, profile=p, run=r, alg="RR-ILS-2S", two_step=G2, cert=True, tag="RR-ILS-2S") for r in range(100)], f"v8main2s_{g}_{p}")
        log(f"N2 {g}x{g} done")
log("ALL DONE")
