"""v13: structural robustness experiment. 9 worlds (5 simulators x 2 landscapes, without the original base/iid world,
whose episodes exist) x 200 scenarios (20x20 and 30x30, Severe and Extreme, runs 0-49) x 6 method settings:
12 resources: RR-ILS, MG-Greedy, DE (one-step quality); 6 resources: RR-ILS, RR-ILS-Rollout, RR-ILS-Rollout-SS (look-ahead)."""
import json, os, sys, time
from multiprocessing import get_context
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import orig_ext as X, v13_ext as V
OUTD = os.environ.get("ORIG_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results")); OUT = os.path.join(OUTD, "raw"); T0 = time.time()
PRO = json.load(open(os.path.join(OUT, "chosen_params_orig.json")))["rollout"]
Z = json.load(open(os.path.join(OUT, "chosen_params_v9.json")))["split_z"]
METHODS = [("RR-ILS", 12, None, "RR-ILS@12"), ("MG-Greedy", 12, None, "MG-Greedy@12"), ("DE", 12, None, "DE@12"),
           ("RR-ILS", 6, None, "RR-ILS@6"), ("RR-ILS-Rollout", 6, PRO, "Rollout@6"), ("RR-ILS-Rollout-S", 6, {**PRO, "split_z": Z}, "Rollout-SS@6")]
WORLDS = [(s, l) for l in ["iid", "corr"] for s in V.STRUCTS if not (s == "base" and l == "iid")]
if __name__ == "__main__":
    for st, land in WORLDS:
        path = os.path.join(OUT, f"v13_{st}_{land}.csv")
        if os.path.exists(path):
            continue
        specs = [dict(grid=g, profile=p, run=r, alg=a, m=m, P=P, tag=tag, struct=st, land=land)
                 for g in [20, 30] for p in ["Severe", "Extreme"] for r in range(50) for (a, m, P, tag) in METHODS]
        with get_context("fork").Pool(2) as pool:
            rows = pool.map(V.episode_struct, specs, chunksize=2)
        df = pd.DataFrame(rows); df.to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)
        print(f"[{time.time() - T0:7.0f}s] {st}/{land} done", flush=True)
    print("ALL DONE", flush=True)
