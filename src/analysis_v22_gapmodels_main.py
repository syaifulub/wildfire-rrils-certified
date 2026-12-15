"""Replication of the multilevel gap-loss models (v21) on the six-resource main benchmark (v21 manuscript).

Data: 1200 test scenarios (4 landscapes x 3 profiles x 100 runs, six resources). Each one-step method with
per-epoch certificates (Exact-1S, MG-Greedy, its local-search variant MG-LS, CG-RR-ILS with 0.01% and 0.1%)
is paired with RR-ILS in the same scenario (6000 pairs). The seven literature comparators have no certificates
and the rollouts are not one-step searches, so they are excluded, as in the fleet analysis.
Same models as v21 (scenario clusters; fixed effects for the twelve landscape-profile conditions).
Writes tables/v22_gap_models_main6.csv and tables/v22_gap_link_main6.csv."""
import glob, os
import numpy as np, pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
from scipy.stats import binomtest
R = os.environ.get("ORIG_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results"))
E = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/raw/mainnew_*.csv")) + sorted(glob.glob(f"{R}/raw/v8main_*.csv"))], ignore_index=True)
E = E[E.tag.isin(['RR-ILS', 'Exact-1S', 'MG-Greedy', 'MG-LS', 'CG-RR-ILS(0.01%)', 'CG-RR-ILS(0.1%)'])]
key = ['grid', 'profile', 'run']
ref = E[E.tag == 'RR-ILS'][key + ['weighted_loss', 'cert_gap_mean']].rename(columns={'weighted_loss': 'L0', 'cert_gap_mean': 'g0'})
D = E[E.tag != 'RR-ILS'].merge(ref, on=key)
assert len(D) == 6000 and D.cert_gap_mean.notna().all()
D['dg'] = 100 * (D.cert_gap_mean - D.g0)
D['dl'] = D.weighted_loss - D.L0
D = D.merge(ref.groupby(['grid', 'profile']).L0.mean().rename('Lbar').reset_index(), on=['grid', 'profile'])
D['dlp'] = 100 * D.dl / D.Lbar
D['scen'] = D.groupby(key).ngroup(); D['exp'] = D.grid.astype(str) + D.profile
D['bin'] = pd.cut(D.dg, [-np.inf, 0.1, 0.3, 1, np.inf], labels=['lt01', 'b01_03', 'b03_1', 'gt1']).astype(str)
D['untied'] = (D.dl != 0).astype(int)
D = D.sort_values('scen')
U = D[D.untied == 1].copy(); U['worse'] = (U.dl > 0).astype(int)
print("pairs per bin:", D.bin.value_counts().to_dict(), "untied:", len(U))
# descriptive table
out = []
for b, d in D.groupby('bin'):
    w = int((d.dl > 0).sum()); l = int((d.dl < 0).sum()); n = len(d)
    out.append(dict(gap_diff_pp=b, pairs=n, share_worse=w / n, share_better=l / n, share_tied=1 - (w + l) / n,
                    mean_excess_pct=d.dlp.mean(), sign_test_p=binomtest(w, w + l, 0.5).pvalue if w + l else np.nan))
pd.DataFrame(out).to_csv(f"{R}/tables/v22_gap_link_main6.csv", index=False)
print(pd.DataFrame(out).round(4).to_string())
rows = []
fb = "C(bin, Treatment('lt01')) + C(exp)"
def gee(formula, data, model, family):
    m = smf.gee(formula, groups='scen', data=data, family=family, cov_struct=sm.cov_struct.Exchangeable()).fit()
    ci = m.conf_int(); tr = np.exp if isinstance(family, sm.families.Binomial) else (lambda x: x)
    for t in m.params.index:
        if t.startswith('C(bin'):
            rows.append(dict(model=model, term=t, est=tr(m.params[t]), lo=tr(ci.loc[t, 0]), hi=tr(ci.loc[t, 1]), p=m.pvalues[t], n=len(data), clusters=data.scen.nunique()))
gee("untied ~ " + fb, D, 'D: outcome differs (GEE)', sm.families.Binomial())
gee("worse ~ " + fb, U, 'A: worse vs better (GEE)', sm.families.Binomial())
lo_, hi_ = D.dlp.quantile([0.01, 0.99]); D['dlw'] = D.dlp.clip(lo_, hi_)
gee("dlp ~ " + fb, D, 'E: loss excess, % (GEE Gaussian)', sm.families.Gaussian())
gee("dlw ~ " + fb, D, 'E2: loss excess winsorized 1/99%, % (GEE Gaussian)', sm.families.Gaussian())
for b, d in U.groupby('bin'):
    m = smf.gee("worse ~ 1", groups='scen', data=d.sort_values('scen'), family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    ci = m.conf_int(); f = lambda x: 1 / (1 + np.exp(-x))
    rows.append(dict(model='F: P(worse | outcome differs) (GEE)', term=b, est=f(m.params.iloc[0]), lo=f(ci.iloc[0, 0]), hi=f(ci.iloc[0, 1]), p=m.pvalues.iloc[0], n=len(d), clusters=d.scen.nunique()))
X = pd.get_dummies(U[['bin', 'exp']], drop_first=False).astype(float)
X = X.drop(columns=['bin_lt01', X.filter(like='exp_').columns[0]]); X.insert(0, 'Intercept', 1.0)
Z = pd.get_dummies(U.scen.astype(str)).astype(float)
fit = BinomialBayesMixedGLM(U.worse.values, X.values, Z.values, np.zeros(Z.shape[1], dtype=int), vcp_p=1.0, fe_p=2.0).fit_vb()
for j, name in enumerate(X.columns):
    if name.startswith('bin_'):
        mu, sd = fit.fe_mean[j], fit.fe_sd[j]
        rows.append(dict(model='C: worse vs better (mixed logistic, VB)', term=name, est=np.exp(mu), lo=np.exp(mu - 1.96 * sd), hi=np.exp(mu + 1.96 * sd), p=np.nan, n=len(U), clusters=U.scen.nunique()))
T = pd.DataFrame(rows); T.to_csv(f"{R}/tables/v22_gap_models_main6.csv", index=False)
print(T.round(4).to_string())
print("mean gap by method (%):", (100 * E.groupby('tag').cert_gap_mean.mean()).round(4).to_dict())
