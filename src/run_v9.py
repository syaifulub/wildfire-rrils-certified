"""v9 experiments: z sensitivity of the selective rules on development scenarios, split-sample selective rollout on the
1200 test scenarios, exact checks of RR-ILS states with 12-24 resources (compact type-count MIP), and the exact one-step
policy with 12 resources on the 30x30 landscape."""
import json, os, sys, time
from multiprocessing import get_context
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import orig_ext as X
OUT = os.path.join(os.environ.get("ORIG_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results")), "raw")
GR = [10, 15, 20, 30]; PR = ["Moderate", "Severe", "Extreme"]; T0 = time.time()
PRO = json.load(open(os.path.join(OUT, "chosen_params_orig.json")))["rollout"]
ZS = [0.0, 0.84, 1.28, 1.645, 2.33]; P9 = os.path.join(OUT, "chosen_params_v9.json")


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def run(specs, name, procs=2, extra=None):
    path = os.path.join(OUT, name + ".csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    with get_context("fork").Pool(procs) as pool:
        rows = pool.map(X.episode, specs, chunksize=1)
    if extra:
        E = [d for r in rows for d in r.pop(extra, [])]
        pd.DataFrame(E).to_csv(os.path.join(OUT, name + f"_{extra}.csv"), index=False)
    df = pd.DataFrame(rows); df.to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)
    return df


phases = sys.argv[1].split(",") if len(sys.argv) > 1 else ["Z", "Y", "E", "P"]
if "Z" in phases and not os.path.exists(P9):
    test_seeds = {X.module(6).scenario_seed(g, p, r) for g in GR for p in PR for r in range(100)}
    dev = [(g, p, r) for g in GR for p in PR for r in range(1000, 1010)]
    assert not ({X.module(6).scenario_seed(*d) for d in dev} & test_seeds)
    sp = [dict(grid=g, profile=p, run=r, alg="RR-ILS-Rollout", P=PRO, tag="Rollout") for (g, p, r) in dev]
    sp += [dict(grid=g, profile=p, run=r, alg="RR-ILS-Rollout-S", P={**PRO, "split_z": z}, tag=f"SS#{z}") for z in ZS for (g, p, r) in dev]
    sp += [dict(grid=g, profile=p, run=r, alg="RR-ILS-Rollout-S", P={**PRO, "select_z": z}, tag=f"S#{z}") for z in ZS[1:] for (g, p, r) in dev]
    cal = run(sp, "calibration_dev_selective")
    base = pd.read_csv(os.path.join(OUT, "calibration_dev_2s.csv")); base = base[base.tag == "RR-ILS"]
    m = pd.concat([base, cal]).groupby("tag").weighted_loss.mean()
    zbest = min(ZS, key=lambda z: m[f"SS#{z}"])
    json.dump(dict(split_z=zbest, dev_means=m.round(4).to_dict()), open(P9, "w"), indent=1)
    log(f"Z dev: {m.round(3).to_dict()} -> split z {zbest}")
if "Y" in phases:
    zb = json.load(open(P9))["split_z"]
    for g in GR:
        for p in PR:
            run([dict(grid=g, profile=p, run=r, alg="RR-ILS-Rollout-S", P={**PRO, "split_z": zb}, cert=True, tag="RR-ILS-Rollout-SS") for r in range(100)], f"v9ss_{g}_{p}")
        log(f"Y {g}x{g} done")
if "E" in phases:
    for m in [12, 18, 24]:
        X.module(m)
    sp = [dict(grid=g, profile=p, run=r, alg="RR-ILS", m=m, cert=True, exact_check=True, tag="RR-ILS") for m in [12, 18] for g in [20, 30] for p in PR for r in range(5)]
    sp += [dict(grid=30, profile="Extreme", run=r, alg="RR-ILS", m=24, cert=True, exact_check=True, tag="RR-ILS") for r in range(5)]
    run(sp, "v9exactcheck", extra="exact"); log("E done")
if "P" in phases:
    X.module(12)
    for p in PR:
        run([dict(grid=30, profile=p, run=r, alg="Exact-1S-TC", m=12, cert=True, tag="Exact-1S") for r in range(100)], f"v9exact12_30_{p}")
        log(f"P {p} done")
log("ALL DONE")
