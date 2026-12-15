"""v15: (Q) look-ahead diagnostics on synthetic, correlated and real landscapes (original simulator, 6 resources,
Rollout-diag with M_ref = 256 independent paths, 20x20 and 30x30, Severe and Extreme, runs 0-49);
(F) fuel-mapping sensitivity on the real landscapes ('uniform' and 'twoclass'), same design as run_v13."""
import json, os, sys, time
from multiprocessing import get_context
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import v13_ext as V
from run_v13 import METHODS, OUT, PRO
T0 = time.time()


def run(specs, path, diag=False):
    if os.path.exists(path):
        return
    with get_context("fork").Pool(2) as pool:
        rows = pool.map(V.episode_struct, specs, chunksize=1)
    if diag:
        D = [dict(d, land=r["land"]) for r in rows for d in r.pop("diag", [])]
        pd.DataFrame(D).to_csv(path.replace(".csv", "_diag.csv"), index=False)
    for r in rows:
        r.pop("diag", None)
    df = pd.DataFrame(rows); df.to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)
    print(f"[{time.time() - T0:7.0f}s] {os.path.basename(path)}", flush=True)


if __name__ == "__main__":
    phases = sys.argv[1].split(",") if len(sys.argv) > 1 else ["Q", "F"]
    if "Q" in phases:
        for land in ["iid", "corr", "real"]:
            run([dict(grid=g, profile=p, run=r, alg="Rollout-diag", m=6, P={**PRO, "diag_Mref": 256}, tag="Rollout-diag", struct="base", land=land)
                 for g in [20, 30] for p in ["Severe", "Extreme"] for r in range(50)], os.path.join(OUT, f"v15diag_{land}.csv"), diag=True)
    if "F" in phases:
        for fm in ["uniform", "twoclass"]:
            run([dict(grid=g, profile=p, run=r, alg=a, m=m, P=P, tag=tag, struct="base", land="real", fuelmap=fm)
                 for g in [20, 30] for p in ["Severe", "Extreme"] for r in range(50) for (a, m, P, tag) in METHODS], os.path.join(OUT, f"v15fuel_{fm}.csv"))
    print("ALL DONE", flush=True)
