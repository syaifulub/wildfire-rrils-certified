"""v14: real-landscape worlds (Cell2Fire instances) with the original simulator ('base') and with the replayed hourly
weather of the 2001 Dogrib fire ('rweather'); same scenarios and method settings as run_v13."""
import os, sys, time
from multiprocessing import get_context
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import v13_ext as V
from run_v13 import METHODS, OUT
T0 = time.time()
if __name__ == "__main__":
    for st in ["base", "rweather"]:
        path = os.path.join(OUT, f"v13_{st}_real.csv")
        if os.path.exists(path):
            continue
        specs = [dict(grid=g, profile=p, run=r, alg=a, m=m, P=P, tag=tag, struct=st, land="real")
                 for g in [20, 30] for p in ["Severe", "Extreme"] for r in range(50) for (a, m, P, tag) in METHODS]
        with get_context("fork").Pool(2) as pool:
            rows = pool.map(V.episode_struct, specs, chunksize=2)
        df = pd.DataFrame(rows); df.to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)
        print(f"[{time.time() - T0:7.0f}s] {st}/real done", flush=True)
    print("ALL DONE", flush=True)
