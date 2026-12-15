"""v17: more scenarios on the real landscapes for the look-ahead contrasts (runs 50-149 added to runs 0-49,
giving 600 scenarios per world); 6-resource settings only. The primary contrasts (rollout and split-sample rollout
against RR-ILS on the two real-landscape worlds, Holm over the four) were fixed before the runs."""
import os, sys, time
from multiprocessing import get_context
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import v13_ext as V
from run_v13 import METHODS, OUT
from run_v15 import run
M6 = [m for m in METHODS if m[1] == 6]
if __name__ == "__main__":
    for st in ["base", "rweather"]:
        run([dict(grid=g, profile=p, run=r, alg=a, m=m, P=P, tag=tag, struct=st, land="real")
             for g in [20, 30] for p in ["Severe", "Extreme"] for r in range(50, 150) for (a, m, P, tag) in M6],
            os.path.join(OUT, f"v17real_{st}.csv"))
    print("ALL DONE", flush=True)
