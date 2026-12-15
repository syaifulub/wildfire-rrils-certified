"""v16: look-ahead diagnostics with longer horizons (H = 6 and 10) on synthetic, correlated and real landscapes
(original simulator, 6 resources, Rollout-diag with M_ref = 256; 20x20 and 30x30, Severe and Extreme, runs 0-24)."""
import os, sys, time
from multiprocessing import get_context
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import v13_ext as V
from run_v13 import OUT, PRO
from run_v15 import run
if __name__ == "__main__":
    for H in [6, 10]:
        for land in ["iid", "corr", "real"]:
            run([dict(grid=g, profile=p, run=r, alg="Rollout-diag", m=6, P={**PRO, "H": H, "diag_Mref": 256}, tag=f"Rollout-diag-H{H}", struct="base", land=land)
                 for g in [20, 30] for p in ["Severe", "Extreme"] for r in range(25)], os.path.join(OUT, f"v16diag_H{H}_{land}.csv"), diag=True)
    print("ALL DONE", flush=True)
