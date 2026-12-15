import os, sys, time
from multiprocessing import get_context
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import v19_general as G
OUT = os.path.join(os.environ.get("ORIG_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results")), "raw")
def ex(a): return G.exact_check(*a)
def ins(a): return G.instance(*a)
if __name__ == "__main__":
    T0 = time.time()
    with get_context("fork").Pool(2) as pool:
        E = pool.map(ex, [(f, 500 + s) for f in G.FAM for s in range(10)], chunksize=1)
    pd.DataFrame(E).to_csv(os.path.join(OUT, "v19_exactcheck.csv"), index=False); print(f"[{time.time()-T0:.0f}s] exact check done", flush=True)
    specs = [(f, 60, m, 1000 * m + s) for f in G.FAM for m in [12, 24, 36] for s in range(10)] + [("exp", 120, m, 7000 + 100 * m + s) for m in [12, 24, 36] for s in range(5)]
    with get_context("fork").Pool(2) as pool:
        R = pool.map(ins, specs, chunksize=1)
    pd.DataFrame(R).to_csv(os.path.join(OUT, "v19_general.csv"), index=False); print(f"[{time.time()-T0:.0f}s] instances done", flush=True)
