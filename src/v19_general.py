"""v19: broader and verified test of the type-count tools on emergency-medical fleet allocation.
Three convex, nonincreasing coverage families (Proposition 'General form'):
  exp     g(u) = d exp(-0.9 u)            (independent-coverage form)
  linsat  g(u) = d max(0, 1 - u/3)        (linear coverage saturating at capability 3)
  power   g(u) = d / (1 + u)^2            (diminishing coverage with a heavy tail)
Exactness of the type-count MIP is checked against complete enumeration on small instances."""
import itertools, math, time
import numpy as np
import orig_ext as X, v10_ext as V
from v18_general import GenericSurrogate, gen_bound

FAM = {"exp": (lambda d, u: d * np.exp(-0.9 * u)), "linsat": (lambda d, u: d * np.maximum(0.0, 1.0 - u / 3.0)),
       "power": (lambda d, u: d / (1.0 + u) ** 2)}


class FamSurrogate(GenericSurrogate):
    def __init__(self, K, m, ntypes, seed, fam):
        super().__init__(K, m, ntypes, seed); self.fam = fam; self._f = FAM[fam]

    def h(self, i, u):
        return float(self._f(self._dl[i], u))

    def hvec(self, U):
        return self._f(self.d, U)

    def hmat(self, loads):
        return self._f(self.d[:, None], loads[None, :])


def brute_force(S):
    best = math.inf
    for a in itertools.product(*[list(S.feas[r]) for r in range(S.m)]):
        J = S.J(np.array(a))
        if J < best:
            best = J
    return best


def exact_check(fam, seed, K=12, m=5):
    S = FamSurrogate(K, m, 3, seed, fam); M = V.tc_model(S); res = V._solve(M, time_limit=60.0)
    return dict(fam=fam, seed=seed, K=K, m=m, J_mip=float(res.fun), J_brute=brute_force(S))


def instance(fam, K, m, seed, mip_limit=60.0):
    S = FamSurrogate(K, m, 3, seed, fam); row = dict(fam=fam, K=K, m=m, seed=seed)
    a_g = X.mg_greedy(S); row["J_greedy"] = S.J(a_g)
    t0 = time.perf_counter(); a_ls, _ = X.local_search(S, a_g); row["t_ls"] = time.perf_counter() - t0; row["J_ls"] = S.J(a_ls)
    t0 = time.perf_counter(); row["LB"] = gen_bound(S, row["J_ls"]); row["t_bound"] = time.perf_counter() - t0
    M = V.tc_model(S); row["C"] = M["C"]; row["nvar"] = M["nx"] + M["ny"]
    t0 = time.perf_counter(); res = V._solve(M, time_limit=mip_limit); row["t_mip"] = time.perf_counter() - t0
    row["mip_status"] = int(res.status); row["J_opt"] = float(res.fun) if (res.x is not None and res.status == 0) else np.nan
    row["J_inc"] = float(res.fun) if res.x is not None else np.nan
    return row
