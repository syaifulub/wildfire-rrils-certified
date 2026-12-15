"""v10 extensions on top of orig_ext:
A2  custom fleets with more resource types (scaling of the type-count MIP and bound),
A3  delta-optimal allocations with a secondary objective (risk coverage or random weights),
A5  two-stage SAA look-ahead: L best one-step allocations (type-count MIP with no-good cuts), evaluated on common
    sampled transitions with exact one-step recourse at the next epoch,
A6  a preventive-deployment variant: resources may protect unburned frontier cells; protection lowers their ignition
    probability and decays geometrically, so that its value is realized over several epochs."""
import itertools, math, os, sys, time, importlib.util
import numpy as np
from numba import njit
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix, vstack, csr_matrix
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import orig_ext as X
from orig_ext import WD, WS, WM, BETA, PMAX, LAM, P0S, DELTA, OrigSurrogate, mg_greedy, local_search

_CUSTOM = {}


# ------------------------------------------------------------------ A2: custom fleets
def module_custom(power, engine, speed):
    """Copy of the authors' module with an arbitrary fleet (power, engine flag, speed per resource)."""
    key = (tuple(power), tuple(engine), tuple(speed))
    if key in _CUSTOM:
        return _CUSTOM[key]
    src = open(os.path.join(HERE, "wildfire_multiscale_rrils_final.py")).read()
    m = len(power)
    reps = {"R = 6": f"R = {m}",
            "ENGINE = np.array([0,0,0,1,1,0], dtype=np.int64)": "ENGINE = np.array(%s, dtype=np.int64)" % list(map(int, engine)),
            "POWER = np.array([.20,.20,.20,.30,.30,.46], dtype=np.float64)": "POWER = np.array(%s, dtype=np.float64)" % list(map(float, power)),
            "SPEED = np.array([1.0,1.0,1.0,1.8,1.8,4.5], dtype=np.float64)": "SPEED = np.array(%s, dtype=np.float64)" % list(map(float, speed))}
    for a, b in reps.items():
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    src = src.replace("@njit(cache=True)", "@njit(cache=False)")
    name = f"_fleet_custom_{abs(hash(key)) % 10**10}"
    path = os.path.join(HERE, name + ".py"); open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location(name, path)
    W = importlib.util.module_from_spec(spec); sys.modules[name] = W; spec.loader.exec_module(W)
    for k, off in [("Exact-1S", 223), ("RR-ILS-Rollout", 227), ("Flat-UCB", 229), ("Rollout-ref", 233), ("SAA", 239), ("P-rollout", 241), ("P-ref", 243)]:
        W.ALG_OFFSET.setdefault(k, off)
    _CUSTOM[key] = W
    return W


TYPE_LIB = [(.20, 0, 1.0), (.30, 1, 1.8), (.46, 0, 4.5), (.25, 0, 1.4), (.38, 1, 1.2), (.15, 0, 2.2), (.55, 0, 3.0)]


def fleet(P, m):
    """m resources cycling over the first P types of TYPE_LIB."""
    t = [TYPE_LIB[k % P] for k in range(m)]
    return [x[0] for x in t], [x[1] for x in t], [x[2] for x in t]


def n_combos(S):
    keys = [(float(S.q[r]), bool(S.engine[r])) for r in range(S.m)]
    cnt = {}
    for k in keys:
        cnt[k] = cnt.get(k, 0) + 1
    return int(np.prod([c + 1 for c in cnt.values()])), len(cnt)


# ------------------------------------------------------------------ generic type-count model (any surrogate with hmat)
def _hmat(S, loads):
    if hasattr(S, "hmat"):
        return S.hmat(loads)
    ph = np.clip(S.c0 + BETA * loads[None, :], 0.0, PMAX)
    return WD * S.v[:, None] * (1 - ph) + WS * S.s[:, None] * np.exp(-LAM * loads[None, :])


def tc_model(S):
    m, K = S.m, S.K
    keys = [(float(S.q[r]), bool(S.engine[r])) for r in range(m)]
    tkeys = sorted(set(keys)); T = len(tkeys); tid = np.array([tkeys.index(k) for k in keys])
    nT = np.array([int((tid == t_).sum()) for t_ in range(T)])
    combos = np.array(list(itertools.product(*[range(n + 1) for n in nT]))); C = len(combos)
    loads = combos @ np.array([tk[0] for tk in tkeys])
    H = _hmat(S, loads)
    pairs = [(r, int(j)) for r in range(m) for j in S.feas[r]]; nx = len(pairs); ny = K * C
    cost = np.concatenate([[S.wM * S.tau[j, r] for r, j in pairs], H.ravel()])
    rows, cols, vals, lo, hi = [], [], [], [], []
    pr = np.array([p[0] for p in pairs]); pj = np.array([p[1] for p in pairs])
    rr = 0
    for r in range(m):
        ks = np.flatnonzero(pr == r); rows += [rr] * len(ks); cols += ks.tolist(); vals += [1.0] * len(ks); lo.append(1); hi.append(1); rr += 1
    for j in range(K):
        rows += [rr] * C; cols += list(range(nx + j * C, nx + (j + 1) * C)); vals += [1.0] * C; lo.append(1); hi.append(1); rr += 1
    for j in range(K):
        for t_ in range(T):
            ks = np.flatnonzero((pj == j) & (tid[pr] == t_))
            rows += [rr] * len(ks); cols += ks.tolist(); vals += [1.0] * len(ks)
            cc = np.flatnonzero(combos[:, t_])
            rows += [rr] * len(cc); cols += (nx + j * C + cc).tolist(); vals += (-combos[cc, t_].astype(float)).tolist()
            lo.append(0); hi.append(0); rr += 1
    A = coo_matrix((vals, (rows, cols)), shape=(rr, nx + ny)).tocsr()
    return dict(cost=cost, A=A, lo=np.array(lo, float), hi=np.array(hi, float), pairs=pairs, nx=nx, ny=ny, C=C, K=K, m=m)


def _solve(M, extra=None, cost=None, time_limit=600.0):
    A, lo, hi = M["A"], M["lo"], M["hi"]
    if extra:
        for (row, l, h) in extra:
            A = vstack([A, csr_matrix(row)]).tocsr(); lo = np.append(lo, l); hi = np.append(hi, h)
    res = milp(M["cost"] if cost is None else cost, constraints=LinearConstraint(A, lo, hi), integrality=np.ones(M["nx"] + M["ny"]),
               bounds=Bounds(0, 1), options=dict(time_limit=time_limit, disp=False))
    return res


def _alloc(M, x):
    a = np.zeros(M["m"], dtype=np.int64)
    for k, (r, j) in enumerate(M["pairs"]):
        if x[k] > 0.5:
            a[r] = j
    return a


def exact_alloc(S, time_limit=600.0, M=None):
    M = M or tc_model(S)
    res = _solve(M, time_limit=time_limit)
    if res.x is None:
        return None, np.nan, M, res
    return _alloc(M, res.x), float(res.fun + S.const), M, res


# ------------------------------------------------------------------ A3: delta-optimal allocations with a secondary objective
def delta_alloc(S, delta, secondary, seed=0, time_limit=600.0):
    """Among allocations whose surrogate value is within delta (relative) of the optimum, maximize risk coverage
    sum_r rho_{i(r)} ('risk') or random pair weights ('random')."""
    a0, J0, M, res = exact_alloc(S, time_limit)
    if a0 is None:
        return None, np.nan, np.nan
    budget = (J0 - S.const) + delta * J0
    row = np.zeros(M["nx"] + M["ny"]); row[:] = M["cost"]
    if secondary == "risk":
        w = np.array([S.rho[j] for r, j in M["pairs"]])
    else:
        w = np.random.default_rng(seed).random(M["nx"])
    c2 = np.concatenate([-w, np.zeros(M["ny"])])
    res2 = _solve(M, extra=[(row, -np.inf, budget)], cost=c2, time_limit=time_limit)
    if res2.x is None:
        return a0, J0, J0
    a = _alloc(M, res2.x)
    return a, J0, S.J(a)


# ------------------------------------------------------------------ A5: SAA look-ahead with exact recourse
def kbest(S, L, time_limit=600.0):
    M = tc_model(S); sols = []; extra = []
    for _ in range(L):
        res = _solve(M, extra=extra, time_limit=time_limit)
        if res.x is None:
            break
        a = _alloc(M, res.x); sols.append(a)
        y = res.x[M["nx"]:] > 0.5
        row = np.zeros(M["nx"] + M["ny"]); row[M["nx"]:][y] = 1.0
        extra.append((row, -np.inf, M["K"] - 1))
    return sols


def saa_choose(W, model, state, cap, grid, profile, run_id, t, P):
    active, burned, age, locs = state
    S = OrigSurrogate(W, model, active, locs, cap)
    cands = kbest(S, P.get("L", 4))
    if len(cands) <= 1:
        return S.to_coords(cands[0]), S
    g = active.shape[0]; N = P.get("N", 8)
    rng = np.random.default_rng(W.search_seed(grid, profile, run_id, t, 'SAA'))
    vals = np.zeros((N, len(cands)))
    power = W.POWER.astype(float)
    for n in range(N):
        U = [(rng.random((g, g)), rng.random((g, g, 8)), rng.random((g, g))) for _ in range(2)]
        for c, a in enumerate(cands):
            act, bur, ag = active.copy(), burned.copy(), age.copy()
            first = np.array(S.to_coords(a), dtype=np.int64)
            act, loss = X._step(act, bur, ag, first, model['value'], model['sp'], float(model['sev']), power, *U[0])
            if act.sum() > 0:
                S2 = OrigSurrogate(W, model, act, first, cap)
                a2, J2, _, _ = exact_alloc(S2)
                if a2 is None:
                    a2 = mg_greedy(S2)
                second = np.array(S2.to_coords(a2), dtype=np.int64)
                act, l2 = X._step(act, bur, ag, second, model['value'], model['sp'], float(model['sev']), power, *U[1])
                loss += l2
                loss += float((model['risk'] - model['value'])[act == 1].sum())
            vals[n, c] = loss
    return S.to_coords(cands[int(np.argmin(vals.mean(0)))]), S


# ------------------------------------------------------------------ A6: preventive deployment
KAPPA, U0, PHI = 0.8, 0.4, 0.8


@njit(cache=True)
def _step_p(active, burned, age, supp, prot, value, sp, sev, uc, us, ub):
    """The authors' transition with given suppression loads on active cells and protection of unburned cells, which
    multiplies the spread probability into a cell by (1 - prot)."""
    G = active.shape[0]
    cont = np.zeros((G, G), np.bool_)
    for y in range(G):
        for x in range(G):
            if active[y, x] == 1:
                cp = .025 + .72 * supp[y, x] - .06 * (sev - 1.0)
                cp = 0.0 if cp < 0.0 else (.96 if cp > .96 else cp)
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
                    if us[y, x, k] < sp[y, x, k] * damp * (1.0 - prot[ny, nx]):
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


DIRS = np.array([[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]])


def frontier(model, active, burned, prot, capf):
    """Unburned, non-active cells adjacent to the fire, ranked by threatened exposure pi_j (1 - prot_j)(v_j + s_j)."""
    g = active.shape[0]; sp = model['sp']; c0 = max(0.0, P0S - DELTA * (model['sev'] - 1.0))
    v = model['value']; s = model['risk'] - v; out = []
    ay, ax = np.nonzero(active)
    cand = {}
    for y, x in zip(ay, ax):
        for k, (dy, dx) in enumerate(DIRS):
            ny, nx = y + dy, x + dx
            if 0 <= ny < g and 0 <= nx < g and not active[ny, nx] and not burned[ny, nx]:
                cand.setdefault((int(ny), int(nx)), []).append(sp[y, x, k] * (1 - c0))
    for (y, x), ps in cand.items():
        pi = 1.0 - float(np.prod([1 - p for p in ps]))
        out.append((pi * (1 - prot[y, x]) * (v[y, x] + s[y, x]), y, x, pi * (1 - prot[y, x])))
    out.sort(reverse=True)
    return out[:capf]


class PrevSurrogate(OrigSurrogate):
    """One-step surrogate over active candidates (as before) and frontier candidates j with
    h_j(w) = WS * pi_j (v_j + s_j) (1 - KAPPA min(1, w / U0)), which is nonincreasing and convex in w."""

    def __init__(self, W, model, active, burned, locs, cap, prot, capf):
        super().__init__(W, model, active, locs, cap)
        fr = frontier(model, active, burned, prot, capf)
        self.Ka = self.K
        if fr:
            fy = np.array([f[1] for f in fr]); fx = np.array([f[2] for f in fr]); pe = np.array([f[3] for f in fr])
            self.cy = np.concatenate([self.cy, fy]); self.cx = np.concatenate([self.cx, fx])
            vf = model['value'][fy, fx]; sf = (model['risk'] - model['value'])[fy, fx]
            self.v = np.concatenate([self.v, vf]); self.s = np.concatenate([self.s, sf]); self.rho = np.concatenate([self.rho, vf + sf])
            self.thr = np.concatenate([np.zeros(self.Ka), WS * pe * (vf + sf)])
            d = np.hypot(locs[:, 0][None, :] - fy[:, None], locs[:, 1][None, :] - fx[:, None])
            self.tau = np.vstack([self.tau, d / self.spd[None, :]])
            accf = ~(self.engine[None, :] & (model['slope'][fy, fx] > .80)[:, None])
            self.access = np.vstack([self.access, accf])
            self.K = len(self.cy)
            self.feas = [np.flatnonzero(self.access[:, r]) for r in range(self.m)]
            self.index = {(int(y), int(x)): q for q, (y, x) in enumerate(zip(self.cy, self.cx))}
            self._vl, self._sl, self._taul = self.v.tolist(), self.s.tolist(), self.tau.tolist()
        else:
            self.thr = np.zeros(self.K)
        self._thr = self.thr.tolist()

    def h(self, i, u):
        if i < self.Ka:
            return OrigSurrogate.h(self, i, u)
        return self._thr[i] * (1.0 - KAPPA * min(1.0, u / U0))

    def hvec(self, U):
        out = OrigSurrogate.hvec(self, U)
        if self.K > self.Ka:
            out = out.copy(); out[self.Ka:] = self.thr[self.Ka:] * (1.0 - KAPPA * np.minimum(1.0, U[self.Ka:] / U0))
        return out

    def hmat(self, loads):
        ph = np.clip(self.c0 + BETA * loads[None, :], 0.0, PMAX)
        Hm = WD * self.v[:, None] * (1 - ph) + WS * self.s[:, None] * np.exp(-LAM * loads[None, :])
        if self.K > self.Ka:
            Hm[self.Ka:] = self.thr[self.Ka:, None] * (1.0 - KAPPA * np.minimum(1.0, loads[None, :] / U0))
        return Hm


def _apply(W, S, a, active, prot):
    """Suppression loads on active cells and updated protection grid for allocation a."""
    g = active.shape[0]; supp = np.zeros((g, g)); w = np.zeros((g, g))
    for r, i in enumerate(a):
        y, x = int(S.cy[i]), int(S.cx[i])
        if i < S.Ka:
            supp[y, x] += W.POWER[r]
        else:
            w[y, x] += W.POWER[r]
    newp = prot * PHI
    newp = np.maximum(newp, KAPPA * np.minimum(1.0, w / U0))
    return supp, newp


def _sim_prev(W, model, state, a_first, S, H, cap, capf, U):
    active, burned, age, locs, prot = state
    act, bur, ag, pr = active.copy(), burned.copy(), age.copy(), prot.copy(); total = 0.0; Sk = S; a = a_first
    for k in range(H):
        if act.sum() == 0:
            return total
        if k > 0:
            lc = np.array(Sk.to_coords(a), dtype=np.int64)
            Sk = PrevSurrogate(W, model, act, bur, lc, cap, pr, capf); a = mg_greedy(Sk)
        supp, pr = _apply(W, Sk, a, act, pr)
        act, loss = _step_p(act, bur, ag, supp, pr, model['value'], model['sp'], float(model['sev']), *U[k])
        total += loss
    return total + float((model['risk'] - model['value'])[act == 1].sum())


def forced_frontier(S, ks, time_limit=600.0):
    """Exact one-step allocations with at least k resources on frontier cells, for each k in ks (k = 0: unconstrained)."""
    M = tc_model(S); out = []
    fr = np.array([1.0 if j >= S.Ka else 0.0 for r, j in M["pairs"]] + [0.0] * M["ny"])
    for k in ks:
        if k > 0 and (S.K == S.Ka):
            break
        res = _solve(M, extra=([(fr, k, np.inf)] if k > 0 else None), time_limit=time_limit)
        if res.x is None:
            continue
        a = _alloc(M, res.x)
        if not any(np.array_equal(a, b) for b in out):
            out.append(a)
    return out


def prev_rollout(W, model, state, cap, capf, grid, profile, run_id, t, P, diag):
    active, burned, age, locs, prot = state
    S = PrevSurrogate(W, model, active, burned, locs, cap, prot, capf)
    cands = forced_frontier(S, P.get("ks", [0, 1, 2, 3]))
    if len(cands) <= 1:
        return cands[0], S
    g = active.shape[0]; H = P.get("H", 3); M = P.get("M", 16)
    def evaluate(seedkey, MM):
        rng = np.random.default_rng(W.search_seed(grid, profile, run_id, t, seedkey)); V = np.zeros((MM, len(cands)))
        for k_ in range(MM):
            U = [(rng.random((g, g)), rng.random((g, g, 8)), rng.random((g, g))) for _ in range(H)]
            for c, a in enumerate(cands):
                V[k_, c] = _sim_prev(W, model, state, a, S, H, cap, capf, U)
        return V
    V = evaluate('P-rollout', M); ch = int(np.argmin(V.mean(0)))
    if P.get("diag_Mref"):
        R = evaluate('P-ref', P["diag_Mref"]); q = R.mean(0); b = int(np.argmin(q))
        nfr = lambda a: int(sum(1 for i in a if i >= S.Ka))
        diag.append(dict(grid=grid, profile=profile, run=run_id, t=t, L=len(cands), chosen=ch, best_ref=b, qref_0=float(q[0]), qref_ch=float(q[ch]),
                         qref_min=float(q.min()), q16_0=float(V[:, 0].mean()), q16_ch=float(V[:, ch].mean()),
                         se_best=float((R[:, 0] - R[:, b]).std(ddof=1) / math.sqrt(len(R))), frontier_in_opt=nfr(cands[0]), frontier_in_ch=nfr(cands[ch])))
    return cands[ch], S


def episode_prev(spec):
    """Episode of the preventive-deployment variant. Policies: P-active (exact one-step, active cells only),
    P-onestep (exact one-step with frontier candidates), P-rollout (k-best exact candidates + simulated look-ahead)."""
    grid, profile, run_id, alg = spec["grid"], spec["profile"], spec["run"], spec["alg"]
    P = spec.get("P") or {}; W = X.module(spec.get("m", 6))
    for k, off in [("SAA", 239), ("P-rollout", 241), ("P-ref", 243)]:
        W.ALG_OFFSET.setdefault(k, off)
    T = W.MAX_STEPS[grid]; cap = W.CANDIDATE_CAPS[grid]; capf = P.get("capf", cap // 2)
    sc = X.build_scenario_ext(W, grid, profile, run_id, T); model = sc
    active = sc['active'].copy(); burned = sc['burned'].copy(); age = np.zeros((grid, grid), np.int64); locs = sc['locs'].copy()
    prot = np.zeros((grid, grid)); diag = []; opt = 0.0; ndec = 0; nfront = 0; containment = T + 1
    for t in range(T):
        if active.sum() == 0:
            containment = t; break
        t0 = time.perf_counter()
        if alg == "P-active":
            S = PrevSurrogate(W, model, active, burned, locs, cap, prot, 0)
            a, _, _, _ = exact_alloc(S)
        elif alg == "P-onestep":
            S = PrevSurrogate(W, model, active, burned, locs, cap, prot, capf)
            a, _, _, _ = exact_alloc(S)
        elif alg == "P-rollout":
            a, S = prev_rollout(W, model, (active, burned, age, locs, prot), cap, capf, grid, profile, run_id, t, P, diag)
        else:
            raise ValueError(alg)
        opt += time.perf_counter() - t0; ndec += 1
        nfront += int(sum(1 for i in a if i >= S.Ka))
        supp, prot = _apply(W, S, a, active, prot)
        locs = np.array(S.to_coords(a), dtype=np.int64)
        active, _ = _step_p(active, burned, age, supp, prot, sc['value'], sc['sp'], float(sc['sev']),
                            sc['contain_u'][t], sc['spread_u'][t], sc['burnout_u'][t])
    if active.sum() == 0 and containment == T + 1:
        containment = T
    out = dict(grid=grid, profile=profile, run=run_id, algorithm=alg, tag=spec.get("tag", alg), weighted_loss=float(sc['value'][burned.astype(bool)].sum()),
               burned_cells=int(burned.sum()), containment_rate=float(containment <= T), epochs=ndec, opt_time_s=opt,
               frontier_share=nfront / max(1, ndec * W.R))
    if diag:
        out["diag"] = diag
    return out


def _choose_v10(W, model, state, alg, grid, profile, run_id, t, T, cap, nfe, P):
    active, burned, age, locs = state
    if alg in ("Exact-delta-risk", "Exact-delta-random"):
        S = OrigSurrogate(W, model, active, locs, cap)
        a, J0, Ja = delta_alloc(S, P.get("delta", 1e-3), "risk" if alg.endswith("risk") else "random",
                                seed=int(W.search_seed(grid, profile, run_id, t, 'RR-ILS')) % (2**31))
        if a is None:
            a, _ = local_search(S, mg_greedy(S))
        return S.to_coords(a), S
    if alg == "SAA":
        return saa_choose(W, model, state, cap, grid, profile, run_id, t, P)
    return _ORIG_CHOOSE(W, model, state, alg, grid, profile, run_id, t, T, cap, nfe, P)


_ORIG_CHOOSE = X.choose_ext


def episode_v10(spec):
    X.choose_ext = _choose_v10
    W = X.module(spec.get("m", 6))
    for k, off in [("SAA", 239), ("P-rollout", 241), ("P-ref", 243)]:
        W.ALG_OFFSET.setdefault(k, off)
    try:
        return X.episode(spec)
    finally:
        X.choose_ext = _ORIG_CHOOSE
