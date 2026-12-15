import os
import sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orig_ext as X
W = X.module(6); rng = np.random.default_rng(0); worst = 0.0
for g, p, r in [(15, "Severe", 1000), (20, "Extreme", 1001), (30, "Moderate", 1002)]:
    sc = X.build_scenario_ext(W, g, p, r, W.MAX_STEPS[g]); cap = W.CANDIDATE_CAPS[g]
    for gam in [0.0, 0.5, 1.0]:
        md = X.two_step_model(W, sc, gam); S = X.OrigSurrogate(W, md, sc['active'], sc['locs'], cap)
        fun = W.make_fun(md, sc['active'], sc['locs'], 1, cap)
        for _ in range(50):
            x = rng.random(W.R); a = S.to_idx(W.decode_first(md, x, 1, sc['active'], sc['locs'], cap))
            worst = max(worst, abs(fun(x) - S.J(a)) / abs(fun(x)))
        # gamma = 0 must reproduce the original model exactly
        if gam == 0.0:
            assert np.allclose(md['sp'], sc['sp']) and np.allclose(md['risk'], sc['risk'])
print("max relative |rh_obj - J_2S| =", worst)
