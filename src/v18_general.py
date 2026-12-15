"""v18: the type-count structure outside wildfire suppression (Proposition 'General form').

Application: allocation of an emergency-medical fleet to demand zones with saturating coverage. Zone i has demand
d_i and uncovered expected demand g_i(u) = d_i exp(-alpha u) when capability u is stationed there (convex,
nonincreasing); a vehicle r of type p from base b_r costs w * dist(b_r, i) / speed_p; helicopters may only serve zones
with a landing site. Objective: sum_i g_i(u_i) + sum_r c_{i(r) r}."""
import itertools, math, time
import numpy as np
import orig_ext as X, v10_ext as V

TYPES = [(1.0, 1.0, False), (1.6, 0.8, False), (2.5, 3.0, True)]      # capability, speed, needs landing site
ALPHA, WCOST = 0.9, 0.08


class GenericSurrogate:
    def __init__(self, K, m, ntypes, seed):
        rng = np.random.default_rng(seed)
        self.K, self.m = K, m
        xy = rng.random((K, 2)); self.d = rng.gamma(2.0, 1.0, K) * (1 + 2 * np.exp(-((xy - 0.5) ** 2).sum(1) / 0.05))
        bases = rng.random((6, 2)); typ = np.array([k % ntypes for k in range(m)])
        self.q = np.array([TYPES[t][0] for t in typ]); self.spd = np.array([TYPES[t][1] for t in typ])
        self.engine = np.array([TYPES[t][2] for t in typ])
        pad = rng.random(K) < 0.5
        b = bases[rng.integers(0, 6, m)]
        dist = np.hypot(xy[:, 0][:, None] - b[:, 0][None, :], xy[:, 1][:, None] - b[:, 1][None, :])
        self.tau = dist / self.spd[None, :]; self.wM = WCOST
        self.access = np.ones((K, m), bool); self.access[:, self.engine] = pad[:, None]
        self.feas = [np.flatnonzero(self.access[:, r]) for r in range(m)]
        self.const = 0.0; self._taul = self.tau.tolist(); self._dl = self.d.tolist(); self.nevals = 0
        self.v = self.d; self.s = np.zeros(K); self.rho = self.d; self.c0 = 0.0

    def h(self, i, u):
        return self._dl[i] * math.exp(-ALPHA * u)

    def hvec(self, U):
        return self.d * np.exp(-ALPHA * U)

    def hmat(self, loads):
        return self.d[:, None] * np.exp(-ALPHA * loads[None, :])

    def loads(self, a):
        return np.bincount(a, weights=self.q, minlength=self.K)

    def J(self, a):
        return float(self.hvec(self.loads(a)).sum() + self.wM * self.tau[a, np.arange(self.m)].sum())

    def d_rel(self, a, u, r, j):
        i = a[r]
        if i == j:
            return 0.0
        qr = self.q[r]
        return self.h(i, u[i] - qr) - self.h(i, u[i]) + self.h(j, u[j] + qr) - self.h(j, u[j]) + self.wM * (self._taul[j][r] - self._taul[i][r])


def gen_bound(S, J_ub, iters=300, theta0=1.0):
    """Type-count Lagrangian bound (Proposition 4) for a surrogate with hmat()."""
    m, K = S.m, S.K
    keys = [(float(S.q[r]), bool(S.engine[r])) for r in range(m)]
    tkeys = sorted(set(keys)); T = len(tkeys)
    tmem = [np.array([r for r in range(m) if keys[r] == tk]) for tk in tkeys]
    nT = np.array([len(x) for x in tmem]); qT = np.array([tk[0] for tk in tkeys])
    combos = np.array(list(itertools.product(*[range(n + 1) for n in nT]))); Hmat = S.hmat(combos @ qT)
    lam = np.zeros(m); best = -np.inf; theta = theta0; stall = 0; wtau = S.wM * S.tau
    for it in range(iters):
        c = wtau - lam[None, :]; total = np.zeros((K, len(combos))); pick = []
        for t_ in range(T):
            mem = tmem[t_]; cm = np.where(S.access[:, mem], c[:, mem], np.inf)
            order = np.argsort(cm, axis=1, kind="stable"); cs = np.take_along_axis(cm, order, 1)
            pref = np.concatenate([np.zeros((K, 1)), np.cumsum(cs, 1)], 1); total += pref[:, combos[:, t_]]; pick.append((mem, order))
        val = Hmat + total; kb = np.argmin(val, 1); Lval = float(val[np.arange(K), kb].sum() + lam.sum() + S.const)
        if Lval > best + 1e-12:
            best = Lval; stall = 0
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


def solve_instance(K, m, ntypes, seed, mip_limit=60.0):
    S = GenericSurrogate(K, m, ntypes, seed); row = dict(K=K, m=m, types=ntypes, seed=seed)
    t0 = time.perf_counter(); a_g = X.mg_greedy(S); row["t_greedy"] = time.perf_counter() - t0; row["J_greedy"] = S.J(a_g)
    t0 = time.perf_counter(); a_ls, _ = X.local_search(S, a_g); row["t_ls"] = time.perf_counter() - t0; row["J_ls"] = S.J(a_ls)
    t0 = time.perf_counter(); row["LB"] = gen_bound(S, row["J_ls"]); row["t_bound"] = time.perf_counter() - t0
    M = V.tc_model(S); row["C"] = M["C"]; row["nvar"] = M["nx"] + M["ny"]
    t0 = time.perf_counter(); res = V._solve(M, time_limit=mip_limit); row["t_mip"] = time.perf_counter() - t0
    row["mip_status"] = int(res.status); row["J_opt"] = float(res.fun) if res.x is not None and res.status == 0 else np.nan
    return row
