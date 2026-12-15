"""v12: RR-ILS with sampled (head 12 + 4) vs full relocation neighbourhood on the 48- and 96-resource scaling states,
with the scaled budget B=5000 m/6 and a fourfold budget. Resumable."""
import os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import orig_ext as X, v10_ext as V
OUT = os.path.join(os.environ.get("ORIG_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results")), "raw")
path = os.path.join(OUT, "v12neigh.csv")
done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
for P_ in [3, 5, 7]:
    for m in [48, 96]:
        pw, en, sp = V.fleet(P_, m); W = V.module_custom(pw, en, sp)
        src = open(os.path.join(HERE, "wildfire_exact_h1_rrils.py")).read(); ns = {"np": np, "wf": W}
        exec(src[src.index("def advance_no_suppression"):src.index("def fire_cell_cost")], ns)
        for r in range(3):
            if len(done) and ((done.types == P_) & (done.m == m) & (done.run == r)).any():
                continue
            sc = X.build_scenario_ext(W, 30, "Extreme", r, W.MAX_STEPS[30]); active, locs = ns["advance_no_suppression"](sc, 2)
            cap = W.CANDIDATE_CAPS[30]; S = X.OrigSurrogate(W, sc, active, locs, cap); fun = W.make_fun(sc, active, locs, 1, cap)
            a_ls, _ = X.local_search(S, X.mg_greedy(S))
            row = dict(types=P_, m=m, run=r, J_mgls=S.J(a_ls))
            for mult in [1, 4]:
                B = 5000 * m // 6 * mult
                for name, hd, tl in [("sampled", 12, 4), ("full", None, 0)]:
                    t0 = time.perf_counter()
                    x = X.rr_ils_ext(W, fun, sc, active, locs, cap, W.search_seed(30, "Extreme", r, 2, "RR-ILS"), B, S=S, head=hd, tail=tl)
                    a = S.to_idx(W.decode_first(sc, x, 1, active, locs, cap))
                    row[f"J_{name}_x{mult}"] = S.J(a); row[f"t_{name}_x{mult}"] = time.perf_counter() - t0
            done = pd.concat([done, pd.DataFrame([row])]); done.to_csv(path, index=False)
            print(P_, m, r, {k: round(v, 3) for k, v in row.items() if k.startswith("J_")}, flush=True)
print("ALL DONE")
