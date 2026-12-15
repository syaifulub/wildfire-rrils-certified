"""v13: structural robustness. The decision layer (candidates, surrogate, rollout simulations) always uses the
original model class; the realized transitions follow one of five simulators, on one of two landscape types.

Simulators ('struct'):
  base     the authors' transition;
  spot     plus ember spotting: an uncontained burning cell launches an ember downwind (2-4 cells) with probability
           min(0.3, 0.06 sev ws fuel_i) times the suppression damping, igniting the target with probability fuel_j;
  weather  wind direction (random walk, sd 20 deg per epoch), wind speed and severity (AR(1) multiplicative noise, sd 15%
           and 8%) change during the episode; the decision model keeps the initial values as its forecast;
  ellip    elliptical, multiplicative wind and exponential slope effect, p_ij proportional to
           (.02+.12f_i+.09f_j) sev (1-e)/(1-e cos d) exp(1.5 (h_j-h_i)), e = min(0.8, 0.45 ws), rescaled to the mean of
           the original spread probabilities of the scenario;
  dur      longer burning (burnout probability min(.09+.04(age-3), .25)) and travel delay: a resource that moves a
           distance d with speed s acts with power q min(1, s/d) in that epoch.
Landscapes ('land'):
  iid      the authors' landscapes (fuel, terrain, background exposure independent per cell);
  corr     the same marginal distributions and exposure hotspots, but fuel and the background exposure are Gaussian
           random fields (correlation length grid/8) and terrain is a three-octave elevation field (rank-mapped to the
           original uniform marginals). Ignitions and all random numbers of the scenario are unchanged.
Extra random numbers come from a dedicated stream per scenario and simulator, common to all methods."""
import math, os, sys, time
import numpy as np
from scipy.ndimage import gaussian_filter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import orig_ext as X

STRUCTS = ["base", "spot", "weather", "ellip", "dur"]


def _rank_uniform(z, lo, hi):
    r = np.argsort(np.argsort(z.ravel())).reshape(z.shape)
    return lo + (hi - lo) * (r + 0.5) / z.size


def corr_landscape(W, sc):
    g = sc['grid'] if 'grid' in sc else sc['active'].shape[0]
    seed = W.scenario_seed(g, sc['profile'], sc['run_id'])
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1313]))
    L = max(1.0, g / 8.0)
    fuel = _rank_uniform(gaussian_filter(rng.standard_normal((g, g)), L, mode='reflect'), .25, 1.0)
    elev = np.zeros((g, g))
    for w, d in [(1.0, 4.0), (0.5, 8.0), (0.25, 16.0)]:
        n = gaussian_filter(rng.standard_normal((g, g)), max(1.0, g / d), mode='reflect')
        elev += w * n / max(1e-12, n.std())
    slope = _rank_uniform(elev, 0.0, 1.0)
    bg = _rank_uniform(gaussian_filter(rng.standard_normal((g, g)), L, mode='reflect'), 0.0, 1.0)
    yy, xx = np.mgrid[0:g, 0:g]; scale = (g - 1) / 14.0; shift = (sc['run_id'] % 3) - 1
    hot = np.zeros((g, g)); sigma = max(0.75, 2.2 * scale)
    for cy, cx, amp in [(4.0 * scale, (11.0 + shift) * scale, 1.55), ((11.0 - shift) * scale, 4.0 * scale, 1.40), (7.0 * scale, 7.0 * scale, 1.05)]:
        hot += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2))
    value = .65 + .55 * bg + hot
    sp, risk = X.spread_risk(W, fuel, slope, value, sc['sev'], sc['ws'], sc['wa'])
    out = dict(sc); out.update(fuel=fuel, slope=slope, value=value, sp=sp, risk=risk)
    return out


def ellip_sp(W, sc):
    g = sc['active'].shape[0]; f = sc['fuel']; h = sc['slope']; e = min(0.8, 0.45 * sc['ws'])
    sp = np.zeros((g, g, 8)); mask = np.zeros((g, g, 8), bool)
    for y in range(g):
        for x in range(g):
            for k, (dy, dx) in enumerate(W.DIRS):
                ny, nx = y + int(dy), x + int(dx)
                if 0 <= ny < g and 0 <= nx < g:
                    d = math.atan2(int(dy), int(dx)) - sc['wa']
                    sp[y, x, k] = (.02 + .12 * f[y, x] + .09 * f[ny, nx]) * sc['sev'] * (1 - e) / (1 - e * math.cos(d)) * math.exp(1.5 * (h[ny, nx] - h[y, x]))
                    mask[y, x, k] = True
    sp *= sc['sp'][mask].mean() / sp[mask].mean()
    return np.where(mask, np.clip(sp, .01, .74), 0.0)


def weather_sp(W, sc, T, rng):
    out = []; wa = sc['wa']; a_w = 0.0; a_s = 0.0
    for t in range(T):
        if t > 0:
            wa += np.deg2rad(20.0) * rng.standard_normal()
            a_w = 0.6 * a_w + 0.15 * math.sqrt(1 - 0.36) * rng.standard_normal()
            a_s = 0.6 * a_s + 0.08 * math.sqrt(1 - 0.36) * rng.standard_normal()
        sp, _ = X.spread_risk(W, sc['fuel'], sc['slope'], sc['value'], sc['sev'] * (1 + a_s), sc['ws'] * math.exp(a_w), wa)
        out.append(sp)
    return out


def episode_struct(spec):
    grid, profile, run_id, alg = spec["grid"], spec["profile"], spec["run"], spec["alg"]
    m = spec.get("m", 6); nfe = spec.get("nfe", 5000); P = spec.get("P") or {}; struct = spec["struct"]; land = spec["land"]
    W = X.module(m)
    T = W.MAX_STEPS[grid]; cap = W.CANDIDATE_CAPS[grid]
    sc = X.build_scenario_ext(W, grid, profile, run_id, T)
    sc.setdefault('grid', grid); sc.setdefault('profile', profile); sc.setdefault('run_id', run_id)
    if land == "corr":
        sc = corr_landscape(W, sc)
    elif land == "real":
        import v14_real
        sc = v14_real.real_landscape(W, sc, spec.get("fuelmap", "ordinal"))
    model = sc                                    # decision model: original model class on the (true) landscape
    seed = W.scenario_seed(grid, profile, run_id)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2024, (STRUCTS + ["rweather"]).index(struct)]))
    if struct == "weather":
        sp_t = weather_sp(W, sc, T, rng)
    elif struct == "rweather":
        import v14_real
        sp_t = v14_real.real_weather_sp(W, sc, T)
    elif struct == "ellip":
        sp_e = ellip_sp(W, sc); sp_t = [sp_e] * T
    else:
        sp_t = [sc['sp']] * T
    if struct == "spot":
        u_sp = rng.random((T, grid, grid)); u_d = rng.random((T, grid, grid)); z_a = rng.standard_normal((T, grid, grid)); u_ig = rng.random((T, grid, grid))
    active = sc['active'].copy(); burned = sc['burned'].copy(); age = np.zeros((grid, grid), np.int64); locs = sc['locs'].copy()
    travel = 0.; containment = T + 1; opt_time = 0.0; ndec = 0; nspot = 0
    X.DIAG.clear()
    for t in range(T):
        if active.sum() == 0:
            containment = t; break
        t0 = time.perf_counter()
        ass, S = X.choose_ext(W, model, (active, burned, age, locs), alg, grid, profile, run_id, t, T, cap, nfe, P)
        opt_time += time.perf_counter() - t0; ndec += 1
        supp = np.zeros((grid, grid))
        for r, (yy, xx) in enumerate(ass):
            d = math.hypot(int(locs[r, 0]) - yy, int(locs[r, 1]) - xx); travel += d
            eff = min(1.0, W.SPEED[r] / d) if (struct == "dur" and d > 1e-12) else 1.0
            locs[r] = [yy, xx]; supp[yy, xx] += W.POWER[r] * eff
        sp = sp_t[t]
        contained = set()
        for y, x in zip(*np.where(active == 1)):
            y = int(y); x = int(x); s = supp[y, x]; cp = max(0, min(.96, .025 + .72 * s - .06 * (sc['sev'] - 1)))
            if sc['contain_u'][t, y, x] < cp:
                contained.add((y, x))
        newfires = []
        for y, x in zip(*np.where(active == 1)):
            y = int(y); x = int(x)
            if (y, x) in contained:
                continue
            damp = math.exp(-2.8 * supp[y, x])
            for k, (dy, dx) in enumerate(W.DIRS):
                ny, nx = y + int(dy), x + int(dx)
                if not (0 <= ny < grid and 0 <= nx < grid) or burned[ny, nx] == 1:
                    continue
                if sc['spread_u'][t, y, x, k] < sp[y, x, k] * damp:
                    newfires.append((ny, nx))
            if struct == "spot" and u_sp[t, y, x] < min(0.3, 0.06 * sc['sev'] * sc['ws'] * sc['fuel'][y, x]) * damp:
                dist = 2 + int(3 * u_d[t, y, x]); ang = sc['wa'] + np.deg2rad(30.0) * z_a[t, y, x]
                ty, tx = y + int(round(dist * math.sin(ang))), x + int(round(dist * math.cos(ang)))
                if 0 <= ty < grid and 0 <= tx < grid and burned[ty, tx] == 0 and u_ig[t, y, x] < sc['fuel'][ty, tx]:
                    newfires.append((ty, tx)); nspot += 1
        nxt = active.copy()
        for c in contained:
            nxt[c] = 0
        for y, x in zip(*np.where(active == 1)):
            y = int(y); x = int(x)
            if (y, x) in contained:
                continue
            age[y, x] += 1
            if age[y, x] >= 3:
                pb = min(.09 + .04 * (age[y, x] - 3), .25) if struct == "dur" else min(.18 + .08 * (age[y, x] - 3), .5)
                if sc['burnout_u'][t, y, x] < pb:
                    nxt[y, x] = 0
        for c in newfires:
            burned[c] = 1; nxt[c] = 1; age[c] = 0
        active = nxt
    if active.sum() == 0 and containment == T + 1:
        containment = T
    return dict(grid=grid, profile=profile, run=run_id, algorithm=alg, tag=spec.get("tag", alg), fleet=m, struct=struct, land=land,
                burned_cells=int(burned.sum()), weighted_loss=float(sc['value'][burned.astype(bool)].sum()),
                containment_rate=float(containment <= T), containment_time=int(containment), travel_effort=float(travel),
                opt_time_s=opt_time, epochs=ndec, spot_ignitions=nspot, window=sc.get("real_window", ""), fuelmap=spec.get("fuelmap", ""),
                **({"diag": list(X.DIAG)} if X.DIAG else {}))
