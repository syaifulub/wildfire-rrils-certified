"""Extensions of the authors' original simulator (wildfire_multiscale_rrils_final.py, used unchanged):
one-step surrogate adapter with O(1) move deltas, type-count Lagrangian bound (Proposition 4), exact one-step
policy (Exact-1S), RR-ILS with the marginal-gain greedy start, leave-one-out variants, RR-ILS-Rollout,
flat UCB (depth-1 MCTS), misspecified decision model, per-epoch certificates, and fleet-size variants.
"""
import importlib.util, itertools, math, os, sys, time
import numpy as np
from numba import njit
from scipy import sparse
from scipy.optimize import milp, LinearConstraint, Bounds

HERE = os.path.dirname(os.path.abspath(__file__))
WD, WS, WM, BETA, PMAX, LAM, P0S, DELTA = 0.55, 0.35, 0.012, 0.72, 0.95, 2.8, 0.03, 0.06
_MODS = {}


def module(m=6):
    """The authors' module (m=6) or a copy with a fleet of m resources cycling the base composition."""
    if m in _MODS:
        return _MODS[m]
    base = os.path.join(HERE, "wildfire_multiscale_rrils_final.py")
    if m == 6:
        path, name = base, "wildfire_multiscale_rrils_final"
    else:
        src = open(base).read()
        idx = [k % 6 for k in range(m)]
        eng = [0, 0, 0, 1, 1, 0]; pw = [.20, .20, .20, .30, .30, .46]; sp = [1.0, 1.0, 1.0, 1.8, 1.8, 4.5]
        reps = {"R = 6": f"R = {m}",
                "ENGINE = np.array([0,0,0,1,1,0], dtype=np.int64)": "ENGINE = np.array(%s, dtype=np.int64)" % [eng[k] for k in idx],
                "POWER = np.array([.20,.20,.20,.30,.30,.46], dtype=np.float64)": "POWER = np.array(%s, dtype=np.float64)" % [pw[k] for k in idx],
                "SPEED = np.array([1.0,1.0,1.0,1.8,1.8,4.5], dtype=np.float64)": "SPEED = np.array(%s, dtype=np.float64)" % [sp[k] for k in idx]}
        for a, b in reps.items():
            assert src.count(a) == 1, a
            src = src.replace(a, b)
        src = src.replace("@njit(cache=True)", "@njit(cache=False)")
        path = os.path.join(HERE, f"_fleet_m{m}.py"); name = f"_fleet_m{m}"
        open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location(name, path)
    W = importlib.util.module_from_spec(spec); sys.modules[name] = W; spec.loader.exec_module(W)
    for k, off in [("Exact-1S", 223), ("RR-ILS-Rollout", 227), ("Flat-UCB", 229), ("Rollout-ref", 233)]:
        W.ALG_OFFSET.setdefault(k, off)
    _MODS[m] = W
    return W


# ------------------------------------------------------------------ scenario with the hidden draws exposed
def build_scenario_ext(W, grid, profile, run_id, max_steps):
    """W.build_scenario plus fuel, wind speed and wind angle (same random stream, asserted identical)."""
    sc = W.build_scenario(grid, profile, run_id, max_steps)
    rng = np.random.default_rng(W.scenario_seed(grid, profile, run_id))
    fuel = rng.uniform(.25, 1, (grid, grid)); rng.uniform(0, 1, (grid, grid)); rng.random((grid, grid))
    cfg = W.PROFILES[profile]
    sev = cfg['severity'] * float(rng.uniform(.96, 1.04)); ws = cfg['wind'] * float(rng.uniform(.92, 1.08)); wa = float(rng.uniform(0, 2 * np.pi))
    assert abs(sev - sc['sev']) < 1e-15
    sc.update(fuel=fuel, ws=ws, wa=wa)
    return sc


def spread_risk(W, fuel, slope, value, sev, ws, wa):
    g = fuel.shape[0]
    sp = np.zeros((g, g, 8))
    for y in range(g):
        for x in range(g):
            for k, (dy, dx) in enumerate(W.DIRS):
                ny, nx = y + int(dy), x + int(dx)
                if 0 <= ny < g and 0 <= nx < g:
                    align = max(0.0, math.cos(math.atan2(int(dy), int(dx)) - wa))
                    p = .02 + .12 * fuel[y, x] + .09 * fuel[ny, nx] + .10 * ws * align
                    p += .04 * max(0.0, slope[ny, nx] - slope[y, x])
                    sp[y, x, k] = min(.74, max(.01, p * sev))
    risk = value.copy()
    for y in range(g):
        for x in range(g):
            for k, (dy, dx) in enumerate(W.DIRS):
                ny, nx = y + int(dy), x + int(dx)
                if 0 <= ny < g and 0 <= nx < g:
                    risk[y, x] += sp[y, x, k] * value[ny, nx]
    return sp, risk


MISSPEC = {1: (0.10, 0.10, 15.0), 2: (0.20, 0.20, 30.0), 3: (0.30, 0.30, 60.0)}


def model_copy(W, sc, level):
    """Decision model with perturbed severity, wind speed and wind direction (same u for every level)."""
    if not level:
        return sc
    e_s, e_w, e_d = MISSPEC[level]
    u = np.random.default_rng(np.random.SeedSequence([W.scenario_seed(sc['grid'], sc['profile'], sc['run_id']), 4242])).uniform(-1, 1, 3)
    sev = sc['sev'] * (1 + e_s * u[0]); ws = sc['ws'] * (1 + e_w * u[1]); wa = sc['wa'] + np.deg2rad(e_d) * u[2]
    sp, risk = spread_risk(W, sc['fuel'], sc['slope'], sc['value'], sev, ws, wa)
    md = dict(sc); md.update(sp=sp, risk=risk, sev=sev, ws=ws, wa=wa)
    return md


# ------------------------------------------------------------------ one-step surrogate adapter
class OrigSurrogate:
    """H=1 surrogate of rh_obj written as J(X) = const + sum_i h_i(u_i) + wM sum_r tau_{r,i(r)}."""

    def __init__(self, W, sc, active, locs, cap):
        cy, cx = W.top_candidates(active, sc['risk'], cap)
        self.cy, self.cx = cy.astype(int), cx.astype(int)
        self.K = len(cy); self.m = W.R; self.W = W
        self.q = W.POWER.astype(float); self.spd = W.SPEED.astype(float); self.engine = W.ENGINE.astype(bool)
        self.v = sc['value'][cy, cx].astype(float)
        self.s = (sc['risk'][cy, cx] - sc['value'][cy, cx]).astype(float)
        self.rho = sc['risk'][cy, cx].astype(float)
        self.c0 = P0S - DELTA * (sc['sev'] - 1.0)
        d = np.hypot(locs[:, 0][None, :] - cy[:, None], locs[:, 1][None, :] - cx[:, None])
        self.tau = d / self.spd[None, :]
        acc = ~(self.engine[None, :] & (sc['slope'][cy, cx] > .80)[:, None])
        for r in range(self.m):
            if not acc[:, r].any():
                acc[:, r] = True
        self.access = acc
        self.feas = [np.flatnonzero(acc[:, r]) for r in range(self.m)]
        ay, ax = np.nonzero(active)
        incand = np.zeros(active.shape, bool); incand[cy, cx] = True
        o = ~incand[ay, ax]
        vo = sc['value'][ay[o], ax[o]]; so = sc['risk'][ay[o], ax[o]] - vo
        self.const = float((WD * vo * (1 - min(PMAX, max(0.0, self.c0))) + WS * so).sum())
        self.wM = WM
        self._vl, self._sl, self._taul = self.v.tolist(), self.s.tolist(), self.tau.tolist()
        self.nevals = 0
        self.index = {(int(y), int(x)): q for q, (y, x) in enumerate(zip(self.cy, self.cx))}

    def h(self, i, u):
        ph = self.c0 + BETA * u
        ph = 0.0 if ph < 0.0 else (PMAX if ph > PMAX else ph)
        return WD * self._vl[i] * (1.0 - ph) + WS * self._sl[i] * math.exp(-LAM * u)

    def hvec(self, U):
        ph = np.clip(self.c0 + BETA * U, 0.0, PMAX)
        return WD * self.v * (1 - ph) + WS * self.s * np.exp(-LAM * U)

    def loads(self, a):
        return np.bincount(a, weights=self.q, minlength=self.K)

    def J(self, a):
        return float(self.hvec(self.loads(a)).sum() + self.wM * self.tau[a, np.arange(self.m)].sum() + self.const)

    def d_rel(self, a, u, r, j):
        i = a[r]
        if i == j:
            return 0.0
        qr = self.q[r]
        return (self.h(i, u[i] - qr) - self.h(i, u[i]) + self.h(j, u[j] + qr) - self.h(j, u[j])
                + self.wM * (self._taul[j][r] - self._taul[i][r]))

    def to_idx(self, coords):
        return np.array([self.index[(int(y), int(x))] for (y, x) in coords], dtype=np.int64)

    def to_coords(self, a):
        return [(int(self.cy[i]), int(self.cx[i])) for i in a]


def mg_greedy(S):
    order = np.argsort(-(S.q * S.spd), kind="stable")
    a = np.empty(S.m, dtype=np.int64); u = [0.0] * S.K
    for r in order:
        best, bi = -1e300, -1
        for i in S.feas[r]:
            g = S.h(i, u[i]) - S.h(i, u[i] + S.q[r]) - S.wM * S._taul[i][r]
            if g > best:
                best, bi = g, i
        a[r] = bi; u[bi] += S.q[r]
    return a


def lagrangian_bound(S, J_ub, iters=300, theta0=1.0, stop_gap=None):
    m, K = S.m, S.K
    keys = [(float(S.q[r]), bool(S.engine[r])) for r in range(m)]
    tkeys = sorted(set(keys)); T = len(tkeys)
    tmem = [np.array([r for r in range(m) if keys[r] == tk]) for tk in tkeys]
    qT = np.array([tk[0] for tk in tkeys]); nT = np.array([len(x) for x in tmem])
    combos = np.array(list(itertools.product(*[range(n + 1) for n in nT])))
    loads = combos @ qT
    ph = np.clip(S.c0 + BETA * loads[None, :], 0.0, PMAX)
    Hmat = WD * S.v[:, None] * (1 - ph) + WS * S.s[:, None] * np.exp(-LAM * loads[None, :])
    lam = np.zeros(m); best = -np.inf; theta = theta0; stall = 0
    wtau = S.wM * S.tau
    for it in range(iters):
        c = wtau - lam[None, :]
        total = np.zeros((K, len(combos))); pick = []
        for t_ in range(T):
            mem = tmem[t_]
            cm = np.where(S.access[:, mem], c[:, mem], np.inf)
            order = np.argsort(cm, axis=1, kind="stable")
            cs = np.take_along_axis(cm, order, 1)
            pref = np.concatenate([np.zeros((K, 1)), np.cumsum(cs, 1)], 1)
            total += pref[:, combos[:, t_]]
            pick.append((mem, order))
        val = Hmat + total
        kb = np.argmin(val, 1)
        Lval = float(val[np.arange(K), kb].sum() + lam.sum() + S.const)
        if Lval > best + 1e-12:
            best = Lval; stall = 0
            if stop_gap is not None and J_ub - best <= stop_gap * J_ub:
                break
        else:
            stall += 1
            if stall >= 15:
                theta *= 0.5; stall = 0
        use = np.zeros(m)
        for i in range(K):
            cnt = combos[kb[i]]
            for t_, (mem, order) in enumerate(pick):
                if cnt[t_] > 0:
                    use[mem[order[i, :cnt[t_]]]] += 1
        g = 1.0 - use; nrm = float(g @ g)
        if nrm < 1e-12 or theta < 1e-6:
            break
        lam = lam + theta * max(J_ub - Lval, 1e-9) / nrm * g
    return best


def exact_onestep(S, time_limit=None):
    m, K = S.m, S.K
    cols, costs = [], []
    for i in range(K):
        h0 = S.h(i, 0.0)
        acc = [r for r in range(m) if S.access[i, r]]
        for k in range(1, len(acc) + 1):
            for sub in itertools.combinations(acc, k):
                qs = float(sum(S.q[r] for r in sub))
                costs.append(S.h(i, qs) - h0 + S.wM * sum(S._taul[i][r] for r in sub))
                cols.append((i, sub))
    nv = len(cols); rows, cidx = [], []
    for c, (i, sub) in enumerate(cols):
        for r in sub:
            rows.append(r); cidx.append(c)
        rows.append(m + i); cidx.append(c)
    A = sparse.csr_matrix((np.ones(len(rows)), (rows, cidx)), shape=(m + K, nv))
    opts = dict(disp=False)
    if time_limit:
        opts["time_limit"] = time_limit
    res = milp(np.array(costs), constraints=LinearConstraint(A, np.r_[np.ones(m), np.zeros(K)], np.r_[np.ones(m), np.ones(K)]),
               integrality=np.ones(nv), bounds=Bounds(0, 1), options=opts)
    if res.x is None:
        return None, res, nv
    a = np.empty(m, dtype=np.int64)
    for c in np.flatnonzero(res.x > 0.5):
        i, sub = cols[c]
        for r in sub:
            a[r] = i
    return a, res, nv


# ------------------------------------------------------------------ RR-ILS family (authors' rr_ils + options)
def rr_ils_ext(W, fun, sc, active, locs, cap, seed, nfe=5000, S=None, mg=True, swap=True, front=True, psi=True, head=12, tail=4):
    """The authors' rr_ils, line by line, with four switches. mg=False, swap=True, front=True, psi=True
    reproduces W.rr_ils exactly. mg adds the marginal-gain greedy allocation to the starts (its marginal-gain
    computations are charged to the budget); psi=False ranks candidates by risk only; front=False perturbs to
    uniformly random feasible candidates; swap=False skips the pair-swap stage."""
    R = W.R
    rng = np.random.default_rng(seed); coords, scores = W.candidate_data(sc, active, locs, cap); n = len(coords)
    if n == 0:
        return np.zeros(R)
    if not psi:
        rk = np.array([sc['risk'][y, x] for (y, x) in coords])
        scores = np.where(scores > -1e17, rk[None, :], scores)
    evals = 0

    def evaluate(x):
        nonlocal evals
        if evals >= nfe:
            return np.inf
        v = float(fun(x)); evals += 1; return v

    def cdata(*a, **k):
        return coords, scores
    starts = [W.vector_from_assignment(sc, active, W.greedy_assignment(sc, active, locs, cap), cap)]
    if mg:
        if S is None:
            S = OrigSurrogate(W, sc, active, locs, cap)
        a = mg_greedy(S); evals += int(sum(len(f) for f in S.feas))
        starts.append(W.indices_to_vector(a, n))
    # deterministic and diversified risk-resource starts (authors' risk_resource_initial with these scores)
    orig_cd = W.candidate_data
    W.candidate_data = cdata
    try:
        starts.append(W.risk_resource_initial(sc, active, locs, cap, rng, diversify=0.0))
        for _ in range(12):
            starts.append(W.risk_resource_initial(sc, active, locs, cap, rng, diversify=.65))
    finally:
        W.candidate_data = orig_cd
    best = None; bestf = np.inf
    for x in starts:
        if evals >= nfe:
            break
        f = evaluate(x)
        if f < bestf:
            best, bestf = x.copy(), f
    if best is None:
        best = starts[0].copy(); bestf = float(fun(best))
    current, currentf = best.copy(), bestf
    ranked = []
    for r in range(R):
        rr = W.feasible_best(scores, r, topk=n)
        if not rr:
            rr = [0]
        ranked.append(rr)
    stagnation = 0; perturb_strength = 2
    while evals < nfe:
        improved = False; cand_best, cand_f = current.copy(), currentf; cidx = W.vector_to_indices(current, n)
        for r in rng.permutation(R):
            if evals >= nfe:
                break
            hk = len(ranked[r]) if head is None else head
            rr = ranked[r]; hd = rr[:min(hk, len(rr))]; tl = rr[min(hk, len(rr)):]; qs = list(hd)
            if tl and tail > 0:
                take = min(tail, len(tl)); qs += [int(q) for q in rng.choice(tl, size=take, replace=False)]
            if int(cidx[r]) not in qs:
                qs.append(int(cidx[r]))
            for q in qs:
                if evals >= nfe:
                    break
                if q == cidx[r]:
                    continue
                yidx = cidx.copy(); yidx[r] = int(q); y = W.indices_to_vector(yidx, n); fy = evaluate(y)
                if fy < cand_f - 1e-12:
                    cand_best, cand_f = y.copy(), fy; improved = True
        if improved:
            current, currentf = cand_best, cand_f
            if currentf < bestf:
                best, bestf = current.copy(), currentf
            stagnation = 0; perturb_strength = 2; continue
        if swap:
            cidx = W.vector_to_indices(current, n); swap_best, swap_f = current.copy(), currentf
            pairs = [(a_, b_) for a_ in range(R) for b_ in range(a_ + 1, R)]
            pairs.sort(key=lambda ab: abs(W.POWER[ab[0]] - W.POWER[ab[1]]) + .1 * abs(W.SPEED[ab[0]] - W.SPEED[ab[1]]), reverse=True)
            for r1, r2 in pairs:
                if evals >= nfe:
                    break
                q1, q2 = int(cidx[r1]), int(cidx[r2])
                if q1 == q2:
                    continue
                if scores[r1, q2] <= -1e17 or scores[r2, q1] <= -1e17:
                    continue
                yidx = cidx.copy(); yidx[r1], yidx[r2] = q2, q1; y = W.indices_to_vector(yidx, n); fy = evaluate(y)
                if fy < swap_f - 1e-12:
                    swap_best, swap_f = y.copy(), fy
            if swap_f < currentf - 1e-12:
                current, currentf = swap_best, swap_f
                if currentf < bestf:
                    best, bestf = current.copy(), currentf
                stagnation = 0; perturb_strength = 2; continue
        stagnation += 1
        if evals >= nfe:
            break
        bidx = W.vector_to_indices(best, n); pert = bidx.copy(); perturb_strength = min(R, 2 + stagnation // 3)
        highrisk = list(range(min(n, max(3, perturb_strength + 1)))) if front else list(range(n))
        selected = rng.choice(R, size=min(perturb_strength, R), replace=False)
        for r in selected:
            feasible = [q for q in highrisk if scores[int(r), q] > -1e17]
            if feasible:
                pert[int(r)] = int(rng.choice(feasible))
        px = W.indices_to_vector(pert, n); pf = evaluate(px); current, currentf = px, pf
        if pf < bestf - 1e-12:
            best, bestf = px.copy(), pf; perturb_strength = 2
    return best


# ------------------------------------------------------------------ numba kernels for look-ahead simulation
@njit(cache=True)
def _hval(v, s, c0, u):
    ph = c0 + BETA * u
    if ph < 0.0:
        ph = 0.0
    if ph > PMAX:
        ph = PMAX
    return WD * v * (1.0 - ph) + WS * s * math.exp(-LAM * u)


@njit(cache=True)
def _top(active, risk, cap):
    G = active.shape[0]
    n = 0
    for y in range(G):
        for x in range(G):
            if active[y, x] == 1:
                n += 1
    ys = np.empty(n, np.int64); xs = np.empty(n, np.int64); vals = np.empty(n)
    k = 0
    for y in range(G):
        for x in range(G):
            if active[y, x] == 1:
                ys[k] = y; xs[k] = x; vals[k] = risk[y, x]; k += 1
    idx = np.argsort(vals)[::-1]
    m = min(cap, n)
    return ys[idx[:m]].copy(), xs[idx[:m]].copy()


@njit(cache=True)
def _base_assign(active, locs, value, risk, slope, sev, cap, power, speed, engine, order, kind):
    """kind 0: marginal-gain greedy on the H=1 surrogate; kind 1: the authors' operational greedy rule."""
    R = power.shape[0]
    cy, cx = _top(active, risk, cap)
    n = cy.shape[0]
    out = np.empty((R, 2), np.int64)
    if n == 0:
        return out, 0
    c0 = P0S - DELTA * (sev - 1.0)
    u = np.zeros(n)
    used = np.zeros(n, np.bool_)
    rr = order if kind == 0 else np.arange(R)
    for t in range(R):
        r = rr[t]
        best = -1e300; bi = -1
        anyfeas = False
        for q in range(n):
            if engine[r] == 1 and slope[cy[q], cx[q]] > .80:
                continue
            anyfeas = True
        for q in range(n):
            if anyfeas and engine[r] == 1 and slope[cy[q], cx[q]] > .80:
                continue
            d = math.hypot(locs[r, 0] - cy[q], locs[r, 1] - cx[q])
            if kind == 0:
                v = value[cy[q], cx[q]]; s = risk[cy[q], cx[q]] - v
                g = _hval(v, s, c0, u[q]) - _hval(v, s, c0, u[q] + power[r]) - WM * d / speed[r]
            else:
                g = risk[cy[q], cx[q]] - .08 * d / speed[r] - (.18 if used[q] else 0.0)
            if g > best:
                best = g; bi = q
        if bi < 0:
            bi = 0
        out[r, 0] = cy[bi]; out[r, 1] = cx[bi]; u[bi] += power[r]; used[bi] = True
    return out, n


@njit(cache=True)
def _step(active, burned, age, assign, value, sp, sev, power, uc, us, ub):
    """One transition of the authors' simulate_from_scenario with given uniforms; returns value newly burned."""
    G = active.shape[0]; R = power.shape[0]
    supp = np.zeros((G, G))
    for r in range(R):
        supp[assign[r, 0], assign[r, 1]] += power[r]
    cont = np.zeros((G, G), np.bool_)
    for y in range(G):
        for x in range(G):
            if active[y, x] == 1:
                cp = .025 + .72 * supp[y, x] - .06 * (sev - 1.0)
                if cp < 0.0:
                    cp = 0.0
                if cp > .96:
                    cp = .96
                if uc[y, x] < cp:
                    cont[y, x] = True
    newf = np.zeros((G, G), np.bool_)
    for y in range(G):
        for x in range(G):
            if active[y, x] == 1 and not cont[y, x]:
                damp = math.exp(-2.8 * supp[y, x])
                for k in range(8):
                    dy = (-1, -1, -1, 0, 0, 1, 1, 1)[k]; dx = (-1, 0, 1, -1, 1, -1, 0, 1)[k]
                    ny = y + dy; nx = x + dx
                    if ny < 0 or ny >= G or nx < 0 or nx >= G or burned[ny, nx] == 1:
                        continue
                    if us[y, x, k] < sp[y, x, k] * damp:
                        newf[ny, nx] = True
    nxt = active.copy()
    for y in range(G):
        for x in range(G):
            if active[y, x] == 1:
                if cont[y, x]:
                    nxt[y, x] = 0
                else:
                    age[y, x] += 1
                    if age[y, x] >= 3:
                        pb = .18 + .08 * (age[y, x] - 3)
                        if pb > .5:
                            pb = .5
                        if ub[y, x] < pb:
                            nxt[y, x] = 0
    loss = 0.0
    for y in range(G):
        for x in range(G):
            if newf[y, x]:
                if burned[y, x] == 0:
                    loss += value[y, x]
                burned[y, x] = 1; nxt[y, x] = 1; age[y, x] = 0
    return nxt, loss


@njit(cache=True)
def simulate_kernel(active, burned, age, locs, first, H, terminal, value, risk, sp, slope, sev, cap,
                    power, speed, engine, order, kind, UC, US, UB):
    active = active.copy(); burned = burned.copy(); age = age.copy(); locs = locs.copy()
    total = 0.0
    for k in range(H):
        if active.sum() == 0:
            return total
        if k == 0:
            assign = first
        else:
            assign, n = _base_assign(active, locs, value, risk, slope, sev, cap, power, speed, engine, order, kind)
        active, loss = _step(active, burned, age, assign, value, sp, sev, power, UC[k], US[k], UB[k])
        locs = assign.copy()
        total += loss
    if terminal:
        G = active.shape[0]
        for y in range(G):
            for x in range(G):
                if active[y, x] == 1:
                    total += risk[y, x] - value[y, x]
    return total


# ------------------------------------------------------------------ look-ahead methods
def _candidates(W, S, model, active, locs, cap, a_rr, L):
    cands = [tuple(a_rr), tuple(mg_greedy(S))]
    og = W.greedy_assignment(model, active, locs, cap)
    try:
        cands.append(tuple(S.to_idx(og)))
    except KeyError:
        pass
    u = S.loads(np.array(a_rr)).tolist(); moves = []
    for r in range(S.m):
        for j in S.feas[r]:
            if j != a_rr[r]:
                moves.append((S.d_rel(np.array(a_rr), u, r, j), r, j))
    moves.sort()
    for d, r, j in moves:
        if len(set(cands)) >= L:
            break
        c = list(a_rr); c[r] = j; cands.append(tuple(c))
    out = []
    for c in cands:
        if c not in out:
            out.append(c)
    return [np.array(c, dtype=np.int64) for c in out[:L]]


def _rr_candidate(W, model, active, locs, cap, grid, profile, run_id, t, nfe, S, rrP=None):
    fun = W.make_fun(model, active, locs, 1, cap)
    seed = W.search_seed(grid, profile, run_id, t, 'RR-ILS')
    x = rr_ils_ext(W, fun, model, active, locs, cap, seed, nfe, S=S, **(rrP or {}))
    return S.to_idx(W.decode_first(model, x, 1, active, locs, cap))


def _sim_args(W, model, cap, base):
    order = np.argsort(-(W.POWER * W.SPEED), kind="stable").astype(np.int64)
    return (model['value'], model['risk'], model['sp'], model['slope'], float(model['sev']), int(cap),
            W.POWER.astype(float), W.SPEED.astype(float), W.ENGINE.astype(np.int64), order, 0 if base == "mg" else 1)


def _simulate(W, model, state, a_first, S, H, terminal, cap, base, draws, inner=None):
    active, burned, age, locs = state
    first = np.array(S.to_coords(a_first), dtype=np.int64)
    if base in ("mg", "op"):
        return simulate_kernel(active, burned, age, locs, first, H, terminal, *_sim_args(W, model, cap, base), *draws)
    # base == "rrils": RR-ILS with a reduced budget at every simulated epoch (python loop over epochs)
    UC, US, UB = draws
    args = _sim_args(W, model, cap, "mg")
    act, bur, ag, lc = active.copy(), burned.copy(), age.copy(), locs.copy(); total = 0.0
    seed0, B_in = inner
    for k in range(H):
        if act.sum() == 0:
            return total
        if k == 0:
            assign = first
        else:
            fun = W.make_fun(model, act, lc, 1, cap)
            x = rr_ils_ext(W, fun, model, act, lc, cap, int((seed0 + 7919 * k) % (2**32 - 1)), B_in, mg=True)
            assign = np.array(W.decode_first(model, x, 1, act, lc, cap), dtype=np.int64)
        act, loss = _step(act, bur, ag, assign, model['value'], model['sp'], float(model['sev']), W.POWER.astype(float), UC[k], US[k], UB[k])
        lc = assign.copy(); total += loss
    if terminal:
        total += float((model['risk'] - model['value'])[act == 1].sum())
    return total


def rollout_choose(W, model, state, cap, grid, profile, run_id, t, T, nfe, P):
    active, burned, age, locs = state
    S = OrigSurrogate(W, model, active, locs, cap)
    a_rr = _rr_candidate(W, model, active, locs, cap, grid, profile, run_id, t, nfe, S, P.get("rrP"))
    cands = _candidates(W, S, model, active, locs, cap, a_rr, P["L"])
    if len(cands) == 1:
        return S.to_coords(a_rr), S
    H = min(P["H"], T - t); terminal = t + H < T; g = active.shape[0]
    rng = np.random.default_rng(W.search_seed(grid, profile, run_id, t, 'RR-ILS-Rollout'))
    vals = np.zeros(len(cands)); base = P.get("base", "mg"); Vk = np.zeros((P["M"], len(cands)))
    for k_ in range(P["M"]):
        draws = (rng.random((H, g, g)), rng.random((H, g, g, 8)), rng.random((H, g, g)))
        inner = (int(rng.integers(2**31)), P.get("B_in", 500)) if base == "rrils" else None
        for c, a in enumerate(cands):
            v_ = _simulate(W, model, state, a, S, H, terminal, cap, base, draws, inner)
            vals[c] += v_; Vk[k_, c] = v_
    ch = int(np.argmin(vals))
    tstat = _paired_t(Vk[:, 0] - Vk[:, ch]) if ch != 0 else 0.0
    if "diag_Mref" in P:
        _rollout_diag(W, model, state, cands, S, H, terminal, cap, base, grid, profile, run_id, t, P["diag_Mref"], Vk, ch, tstat)
    if "select_z" in P and ch != 0 and not (tstat >= P["select_z"]):
        ch = 0                                   # selective rollout: keep the RR-ILS allocation unless the gain is significant
    if "split_z" in P:                           # split-sample rule: first half of the paths selects, second half tests
        h_ = P["M"] // 2
        cs_ = int(np.argmin(Vk[:h_].mean(0)))
        ch = cs_ if (cs_ != 0 and _paired_t(Vk[h_:, 0] - Vk[h_:, cs_]) >= P["split_z"]) else 0
    return S.to_coords(cands[ch]), S


def _paired_t(d):
    """t statistic of the mean of paired differences (common random numbers); 0 if all differences are equal."""
    d = np.asarray(d, float); n = len(d); sd = d.std(ddof=1) if n > 1 else 0.0
    if sd <= 1e-12:
        return np.inf if d.mean() > 1e-12 else (0.0 if abs(d.mean()) <= 1e-12 else -np.inf)
    return float(d.mean() / (sd / math.sqrt(n)))


DIAG = []
EXACT = []


def _rollout_diag(W, model, state, cands, S, H, terminal, cap, base, grid, profile, run_id, t, Mref, Vk, ch, tstat):
    """Re-evaluates every rollout candidate with Mref independent sample paths (separate stream) to measure how far apart
    the candidates really are, how noisy the M-sample ranking is, and what perfect H-epoch look-ahead could gain."""
    g = state[0].shape[0]
    rng = np.random.default_rng(W.search_seed(grid, profile, run_id, t, 'Rollout-ref'))
    R = np.zeros((Mref, len(cands)))
    for k_ in range(Mref):
        draws = (rng.random((H, g, g)), rng.random((H, g, g, 8)), rng.random((H, g, g)))
        for c, a in enumerate(cands):
            R[k_, c] = _simulate(W, model, state, a, S, H, terminal, cap, base, draws, None)
    q = R.mean(0); b = int(np.argmin(q)); dch = R[:, 0] - R[:, ch]; dbest = R[:, 0] - R[:, b]
    J = [S.J(a) for a in cands]
    DIAG.append(dict(grid=grid, profile=profile, run=run_id, t=t, n_active=int(state[0].sum()), L=len(cands), H=H,
                     q16_rr=float(Vk[:, 0].mean()), q16_ch=float(Vk[:, ch].mean()), t16=float(tstat), chosen=ch, best_ref=b,
                     qref_rr=float(q[0]), qref_ch=float(q[ch]), qref_min=float(q.min()), qref_max=float(q.max()),
                     se_ref_ch=float(dch.std(ddof=1) / math.sqrt(Mref)), se_ref_best=float(dbest.std(ddof=1) / math.sqrt(Mref)),
                     sd_path_rr=float(R[:, 0].std(ddof=1)), J_rr=float(J[0]), J_ch=float(J[ch]), J_min=float(min(J))))


def local_search(S, a):
    """Best-improvement descent over all feasible relocations and pair swaps with exact O(1) surrogate deltas."""
    a = np.array(a, dtype=np.int64).copy(); m = S.m; evals = 0
    while True:
        u = S.loads(a).tolist(); best_d, mv = -1e-12, None
        for r in range(m):
            for j in S.feas[r]:
                if j == a[r]:
                    continue
                d = S.d_rel(a, u, r, j); evals += 1
                if d < best_d:
                    best_d, mv = d, ("R", r, int(j))
        for r1 in range(m):
            for r2 in range(r1 + 1, m):
                i, j = int(a[r1]), int(a[r2])
                if i == j or not (S.access[j, r1] and S.access[i, r2]):
                    continue
                q1, q2 = S.q[r1], S.q[r2]
                if q1 == q2 and S.spd[r1] == S.spd[r2]:
                    continue
                d = (S.h(i, u[i] - q1 + q2) - S.h(i, u[i]) + S.h(j, u[j] - q2 + q1) - S.h(j, u[j])
                     + S.wM * (S._taul[i][r2] + S._taul[j][r1] - S._taul[i][r1] - S._taul[j][r2])); evals += 1
                if d < best_d:
                    best_d, mv = d, ("S", r1, r2)
        if mv is None:
            return a, evals
        if mv[0] == "R":
            a[mv[1]] = mv[2]
        else:
            a[mv[1]], a[mv[2]] = a[mv[2]], a[mv[1]]


def cg_rrils(W, model, active, locs, cap, seed, nfe, S, eps=1e-4):
    """Certificate-guided RR-ILS: marginal-gain greedy and exact local search; stop if the Lagrangian bound certifies a gap
    of at most eps, otherwise run the full RR-ILS and keep the better allocation. Returns (index allocation, stage)."""
    a1, _ = local_search(S, mg_greedy(S)); J1 = S.J(a1)
    lb = lagrangian_bound(S, J1, stop_gap=eps)
    if J1 - lb <= eps * J1:
        return a1, 1
    fun = W.make_fun(model, active, locs, 1, cap)
    x = rr_ils_ext(W, fun, model, active, locs, cap, seed, nfe, S=S)
    a2 = S.to_idx(W.decode_first(model, x, 1, active, locs, cap))
    return (a2, 2) if S.J(a2) < J1 else (a1, 2)


def two_step_model(W, md, gamma):
    """Decision model whose spread term looks two transitions ahead: s2_i = s_i + gamma * sum_k p_ik s_k, with
    s_i = sum_k p_ik v_k = risk_i - value_i. The authors' objective rh_obj computes the spread term from sp and the
    neighbour values, so the spread probabilities are rescaled per direction, p2_ik = p_ik (v_k + gamma s_k) / v_k, which
    gives sum_k p2_ik v_k = s2_i; the risk field is set to v + s2 so that candidates, scores and the surrogate adapter agree.
    p2 is used only inside the one-step objective (H = 1); realized transitions always use the true scenario."""
    sp = md['sp']; v = md['value']; s1 = md['risk'] - v; g = v.shape[0]
    sp2 = sp.copy(); s2 = s1.copy()
    for y in range(g):
        for x in range(g):
            acc = 0.0
            for k, (dy, dx) in enumerate(W.DIRS):
                ny, nx = y + int(dy), x + int(dx)
                if 0 <= ny < g and 0 <= nx < g:
                    acc += sp[y, x, k] * s1[ny, nx]
                    sp2[y, x, k] = sp[y, x, k] * (v[ny, nx] + gamma * s1[ny, nx]) / v[ny, nx]
            s2[y, x] += gamma * acc
    out = dict(md); out['risk'] = v + s2; out['sp'] = sp2
    return out


def exact_typecount(S, time_limit=600.0, return_alloc=False):
    """Exact one-step optimum with the compact type-count formulation: y_{j,c} picks one type-count vector c per candidate,
    x_{r,j} assigns resources, and sum_{r in type t} x_{r,j} = sum_c c_t y_{j,c} links them. Returns (J*, status, seconds)."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import coo_matrix
    m, K = S.m, S.K
    keys = [(float(S.q[r]), bool(S.engine[r])) for r in range(m)]
    tkeys = sorted(set(keys)); T = len(tkeys); tid = np.array([tkeys.index(k) for k in keys])
    nT = np.array([int((tid == t_).sum()) for t_ in range(T)])
    combos = np.array(list(itertools.product(*[range(n + 1) for n in nT]))); C = len(combos)
    loads = combos @ np.array([tk[0] for tk in tkeys])
    ph = np.clip(S.c0 + BETA * loads[None, :], 0.0, PMAX)
    H = WD * S.v[:, None] * (1 - ph) + WS * S.s[:, None] * np.exp(-LAM * loads[None, :])
    pairs = [(r, int(j)) for r in range(m) for j in S.feas[r]]; nx = len(pairs); ny = K * C
    cost = np.concatenate([[S.wM * S.tau[j, r] for r, j in pairs], H.ravel()])
    rows, cols, vals, lo, hi = [], [], [], [], []
    rr = 0
    for r in range(m):                                   # each resource exactly once
        for k, (r2, j) in enumerate(pairs):
            if r2 == r:
                rows.append(rr); cols.append(k); vals.append(1.0)
        lo.append(1); hi.append(1); rr += 1
    for j in range(K):                                   # one type-count vector per candidate
        for c in range(C):
            rows.append(rr); cols.append(nx + j * C + c); vals.append(1.0)
        lo.append(1); hi.append(1); rr += 1
    for j in range(K):                                   # linking
        for t_ in range(T):
            for k, (r, j2) in enumerate(pairs):
                if j2 == j and tid[r] == t_:
                    rows.append(rr); cols.append(k); vals.append(1.0)
            for c in range(C):
                if combos[c, t_]:
                    rows.append(rr); cols.append(nx + j * C + c); vals.append(-float(combos[c, t_]))
            lo.append(0); hi.append(0); rr += 1
    A = coo_matrix((vals, (rows, cols)), shape=(rr, nx + ny)).tocsr()
    t0 = time.perf_counter()
    res = milp(cost, constraints=LinearConstraint(A, lo, hi), integrality=np.ones(nx + ny), bounds=Bounds(0, 1),
               options=dict(time_limit=time_limit, disp=False))
    sec = time.perf_counter() - t0
    if res.x is None:
        return (np.nan, res.status, sec, None) if return_alloc else (np.nan, res.status, sec)
    if return_alloc:
        a = np.zeros(m, dtype=np.int64)
        for k, (r, j) in enumerate(pairs):
            if res.x[k] > 0.5:
                a[r] = j
        return float(res.fun + S.const), res.status, sec, a
    return float(res.fun + S.const), res.status, sec


def flat_ucb_choose(W, model, state, cap, grid, profile, run_id, t, T, nfe, P):
    active, burned, age, locs = state
    S = OrigSurrogate(W, model, active, locs, cap)
    a_rr = _rr_candidate(W, model, active, locs, cap, grid, profile, run_id, t, nfe, S)
    cands = _candidates(W, S, model, active, locs, cap, a_rr, P["L"]); nc = len(cands)
    if nc == 1:
        return S.to_coords(a_rr), S
    H = min(P["H"], T - t); terminal = t + H < T; g = active.shape[0]
    rng = np.random.default_rng(W.search_seed(grid, profile, run_id, t, 'Flat-UCB'))
    paths = []
    tot = np.zeros(nc); cnt = np.zeros(nc, dtype=int); seen = []

    def visit(c):
        while len(paths) <= cnt[c]:
            paths.append((rng.random((H, g, g)), rng.random((H, g, g, 8)), rng.random((H, g, g))))
        v = _simulate(W, model, state, cands[c], S, H, terminal, cap, "mg", paths[cnt[c]])
        tot[c] += v; cnt[c] += 1; seen.append(v)
    for c in range(nc):
        visit(c)
    for n in range(nc, max(P["N"], nc)):
        rg = max(max(seen) - min(seen), 1e-9)
        visit(int(np.argmin(tot / cnt - P["c"] * rg * np.sqrt(np.log(n) / cnt))))
    order = np.lexsort((tot / cnt, -cnt))
    return S.to_coords(cands[int(order[0])]), S


# ------------------------------------------------------------------ episode runner
LOO = {"RR-ILS w/o MG start": dict(mg=False), "RR-ILS w/o swap": dict(swap=False),
       "RR-ILS w/o front": dict(front=False), "RR-ILS w/o Psi": dict(psi=False)}


def choose_ext(W, model, state, alg, grid, profile, run_id, t, T, cap, nfe, P):
    """Returns (coords, surrogate or None). Original methods go through the authors' choose()."""
    active, burned, age, locs = state
    if alg in ("Greedy", "ILS-adapted", "FPSO-inspired", "PSO", "GWO", "DE", "RH-PSO", "RR-ILS-orig"):
        a = "RR-ILS" if alg == "RR-ILS-orig" else alg
        return W.choose(model, active, locs, a, grid, profile, run_id, t, cap, 30, nfe, 3), None
    if alg in ("ILS-base", "ILS-R", "ILS-RR"):
        import wildfire_rrils_clean_ablation as A
        return A.choose_variant(model, active, locs, alg, grid, profile, run_id, t, cap, nfe), None
    if alg == "Exact-1S-TC":
        S = OrigSurrogate(W, model, active, locs, cap)
        J_, st_, sec_, a = exact_typecount(S, P.get("time_limit", 600.0) if P else 600.0, return_alloc=True)
        if a is None:
            a, _ = local_search(S, mg_greedy(S))
        return S.to_coords(a), S
    if alg in ("MG-Greedy", "MG-LS"):
        S = OrigSurrogate(W, model, active, locs, cap); a = mg_greedy(S)
        if alg == "MG-LS":
            a, _ = local_search(S, a)
        return S.to_coords(a), S
    if alg == "CG-RR-ILS":
        S = OrigSurrogate(W, model, active, locs, cap)
        a, stage = cg_rrils(W, model, active, locs, cap, W.search_seed(grid, profile, run_id, t, 'RR-ILS'), nfe, S, P.get("eps", 1e-4))
        S.cg_stage = stage
        return S.to_coords(a), S
    if alg == "RR-ILS" or alg == "RR-ILS-2S" or alg in LOO:
        S = OrigSurrogate(W, model, active, locs, cap)
        fun = W.make_fun(model, active, locs, 1, cap)
        x = rr_ils_ext(W, fun, model, active, locs, cap, W.search_seed(grid, profile, run_id, t, 'RR-ILS'), nfe, S=S, **LOO.get(alg, {}))
        return W.decode_first(model, x, 1, active, locs, cap), S
    if alg == "Exact-1S":
        S = OrigSurrogate(W, model, active, locs, cap)
        a, res, nv = exact_onestep(S)
        assert res.status == 0
        return S.to_coords(a), S
    if alg in ("RR-ILS-Rollout", "RR-ILS-Rollout-S", "Rollout-diag"):
        return rollout_choose(W, model, state, cap, grid, profile, run_id, t, T, nfe, P)
    if alg == "Flat-UCB":
        return flat_ucb_choose(W, model, state, cap, grid, profile, run_id, t, T, nfe, P)
    raise ValueError(alg)


def episode(spec):
    """spec = dict(grid, profile, run, alg, P=None, m=6, misspec=0, nfe=5000, cert=False, tag=alg)."""
    grid, profile, run_id, alg = spec["grid"], spec["profile"], spec["run"], spec["alg"]
    m = spec.get("m", 6); mis = spec.get("misspec", 0); nfe = spec.get("nfe", 5000); P = spec.get("P") or {}
    W = module(m)
    T = W.MAX_STEPS[grid]; cap = W.CANDIDATE_CAPS[grid]
    sc = build_scenario_ext(W, grid, profile, run_id, T)
    model = model_copy(W, sc, mis)
    if spec.get("two_step") is not None:
        model = two_step_model(W, model, float(spec["two_step"]))
    stages = []; DIAG.clear(); EXACT.clear()
    active = sc['active'].copy(); burned = sc['burned'].copy(); age = np.zeros((grid, grid), np.int64); locs = sc['locs'].copy()
    travel = 0.; containment = T + 1; tic = time.perf_counter(); gaps = []; opt_time = 0.0; ndec = 0
    for t in range(T):
        if active.sum() == 0:
            containment = t; break
        t0 = time.perf_counter()
        ass, S = choose_ext(W, model, (active, burned, age, locs), alg, grid, profile, run_id, t, T, cap, nfe, P)
        opt_time += time.perf_counter() - t0; ndec += 1
        if S is not None and getattr(S, "cg_stage", None) is not None:
            stages.append(S.cg_stage)
        if spec.get("cert", False):
            if S is None:
                S = OrigSurrogate(W, model, active, locs, cap)
            Jx = S.J(S.to_idx(ass)); lb = lagrangian_bound(S, Jx)
            gaps.append(max(0.0, (Jx - lb) / Jx) if Jx > 0 else 0.0)
            if spec.get("exact_check"):
                Jst, stt, sec = exact_typecount(S, spec.get("exact_time", 600.0))
                EXACT.append(dict(grid=grid, profile=profile, run=run_id, t=t, m=S.m, K=S.K, J_impl=Jx, LB=lb, J_opt=Jst, status=int(stt), mip_s=sec))
        supp = np.zeros((grid, grid))
        for r, (yy, xx) in enumerate(ass):
            travel += math.hypot(int(locs[r, 0]) - yy, int(locs[r, 1]) - xx)
            locs[r] = [yy, xx]; supp[yy, xx] += W.POWER[r]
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
                if sc['spread_u'][t, y, x, k] < sc['sp'][y, x, k] * damp:
                    newfires.append((ny, nx))
        nxt = active.copy()
        for c in contained:
            nxt[c] = 0
        for y, x in zip(*np.where(active == 1)):
            y = int(y); x = int(x)
            if (y, x) in contained:
                continue
            age[y, x] += 1
            if age[y, x] >= 3:
                pb = min(.18 + .08 * (age[y, x] - 3), .5)
                if sc['burnout_u'][t, y, x] < pb:
                    nxt[y, x] = 0
        for c in newfires:
            burned[c] = 1; nxt[c] = 1; age[c] = 0
        active = nxt
    if active.sum() == 0 and containment == T + 1:
        containment = T
    return dict(grid=grid, profile=profile, run=run_id, algorithm=alg, tag=spec.get("tag", alg), fleet=m, misspec=mis,
                burned_cells=int(burned.sum()), burned_fraction=float(burned.sum() / (grid * grid)),
                weighted_loss=float(sc['value'][burned.astype(bool)].sum()),
                loss_per_node=float(sc['value'][burned.astype(bool)].sum() / (grid * grid)),
                containment_time=int(containment), containment_rate=float(containment <= T),
                travel_effort=float(travel), runtime_s=float(time.perf_counter() - tic), opt_time_s=opt_time,
                epochs=ndec,
                cert_gap_mean=float(np.mean(gaps)) if gaps else np.nan, cert_gap_max=float(np.max(gaps)) if gaps else np.nan,
                cg_stage1_frac=float(np.mean(np.array(stages) == 1)) if stages else np.nan,
                **({"diag": list(DIAG)} if DIAG else {}), **({"exact": list(EXACT)} if EXACT else {}))
