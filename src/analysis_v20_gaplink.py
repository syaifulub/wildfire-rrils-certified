"""Link between per-epoch certified gaps and closed-loop losses (v19 manuscript, Supplementary Table gap_link).

Pairs each one-step heuristic with RR-ILS in the same scenario of the fleet experiments
(12 and 18 resources, 20x20 and 30x30, 300 scenarios each) and groups the pairs by the
difference in their mean certified gaps. Writes tables/v20_gap_loss_link.csv and
tables/v20_gap_loss_slopes.csv (rank correlation and OLS slope with a scenario-cluster bootstrap)."""
import glob, os
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import binomtest
R = os.environ.get("ORIG_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results"))
E = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/raw/v8fleet*_*.csv"))], ignore_index=True)
key = ['grid', 'fleet', 'profile', 'run']
ref = E[E.tag == 'RR-ILS'][key + ['weighted_loss', 'cert_gap_mean']].rename(columns={'weighted_loss': 'L0', 'cert_gap_mean': 'g0'})
D = E[~E.tag.isin(['RR-ILS', 'Greedy', 'RR-ILS-Rollout'])].merge(ref, on=key)
D = D.merge(ref.groupby(['grid', 'fleet']).L0.mean().rename('Lbar').reset_index(), on=['grid', 'fleet'])
D['dg'] = 100 * (D.cert_gap_mean - D.g0)            # percentage points
D['dl'] = 100 * (D.weighted_loss - D.L0) / D.Lbar   # % of the RR-ILS mean
rng = np.random.default_rng(20261130); rows = []
for (g, m), d in D.groupby(['grid', 'fleet']):
    rho, p = stats.spearmanr(d.dg, d.dl); b = np.polyfit(d.dg, d.dl, 1)[0]
    sid = d.groupby(key).ngroup(); groups = [x for _, x in d.groupby(sid)]
    bs = [np.polyfit(s.dg, s.dl, 1)[0] for s in (pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(2000))]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    rows.append(dict(grid=g, m=m, n=len(d), spearman=rho, p=p, slope=b, lo=lo, hi=hi))
pd.DataFrame(rows).to_csv(f"{R}/tables/v20_gap_loss_slopes.csv", index=False)
D['bin'] = pd.cut(D.dg, [-np.inf, 0.1, 0.3, 1, np.inf], labels=['<0.1', '0.1-0.3', '0.3-1', '>1'])
out = []
for scope, dd in [('20x20', D[D.grid == 20]), ('30x30', D[D.grid == 30]), ('both', D)]:
    for b, d in dd.groupby('bin', observed=True):
        w = int((d.dl > 0).sum()); l = int((d.dl < 0).sum()); n = len(d)
        out.append(dict(landscape=scope, gap_diff_pp=str(b), pairs=n, share_worse=w / n, share_better=l / n,
                        share_tied=1 - (w + l) / n, mean_excess_pct=d.dl.mean(), sign_test_p=binomtest(w, w + l, 0.5).pvalue))
pd.DataFrame(out).to_csv(f"{R}/tables/v20_gap_loss_link.csv", index=False)
print(pd.DataFrame(out).round(3).to_string())
