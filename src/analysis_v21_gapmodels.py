"""Multilevel models for the link between certified gaps and closed-loop losses (v20 manuscript).

Data: fleet experiments (12 and 18 resources, 20x20 and 30x30, 300 scenarios each); each of seven
one-step heuristics is paired with RR-ILS in the same scenario (8400 pairs, 1200 scenarios).
Models (scenario = cluster / random effect; experiment fixed effects):
  A  GEE logistic (exchangeable), untied pairs: heuristic worse (1) vs better (0) ~ gap-difference bin.
  B  as A, with a threshold indicator (gap diff > 0.1 pp) and a continuous log10 term above the threshold.
  C  Bayesian mixed logistic (random scenario intercept, variational Bayes): sensitivity check of A.
  D  GEE logistic, all pairs: outcome differs from RR-ILS (1) vs tied (0) ~ gap-difference bin.
  E  GEE Gaussian (robust errors), all pairs: loss difference in % of the RR-ILS mean ~ bin (also winsorized).
  F  GEE intercept-only per bin: probability that the heuristic is worse, given that the outcomes differ.
Column OR holds odds ratios (A-D), mean differences in % (E) or probabilities (F).
Writes tables/v21_gap_models.csv."""
import glob, os
import numpy as np, pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
R = os.environ.get("ORIG_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results"))
E = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/raw/v8fleet*_*.csv"))], ignore_index=True)
key = ['grid', 'fleet', 'profile', 'run']
ref = E[E.tag == 'RR-ILS'][key + ['weighted_loss', 'cert_gap_mean']].rename(columns={'weighted_loss': 'L0', 'cert_gap_mean': 'g0'})
D = E[~E.tag.isin(['RR-ILS', 'Greedy', 'RR-ILS-Rollout'])].merge(ref, on=key)
D['dg'] = 100 * (D.cert_gap_mean - D.g0)
D['dl'] = D.weighted_loss - D.L0
D['scen'] = D.groupby(key).ngroup()
D['exp'] = D.grid.astype(str) + 'x' + D.fleet.astype(str)
D['bin'] = pd.cut(D.dg, [-np.inf, 0.1, 0.3, 1, np.inf], labels=['lt01', 'b01_03', 'b03_1', 'gt1']).astype(str)
D['thr'] = (D.dg > 0.1).astype(int)
D['lg'] = np.log10(np.maximum(D.dg, 0.1) / 0.1)        # 0 at and below the threshold
D['untied'] = (D.dl != 0).astype(int)
U = D[D.untied == 1].copy(); U['worse'] = (U.dl > 0).astype(int)
U = U.sort_values('scen'); Dall = D.sort_values('scen')
rows = []
def gee(formula, data, model):
    m = smf.gee(formula, groups='scen', data=data, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    ci = m.conf_int()
    for t in m.params.index:
        if t.startswith('C(bin') or t in ('thr', 'lg'):
            rows.append(dict(model=model, term=t, OR=np.exp(m.params[t]), lo=np.exp(ci.loc[t, 0]), hi=np.exp(ci.loc[t, 1]), p=m.pvalues[t], n=len(data), clusters=data.scen.nunique(),
                             icc=float(m.cov_struct.dep_params)))
    return m
fb = "C(bin, Treatment('lt01')) + C(exp)"
gee("worse ~ " + fb, U, 'A: worse vs better (GEE)')
gee("worse ~ thr + lg + C(exp)", U, 'B: threshold + log gap (GEE)')
gee("untied ~ " + fb, Dall, 'D: outcome differs (GEE)')
# C: Bayesian mixed logistic with random scenario intercept
X = pd.get_dummies(U[['bin', 'exp']], drop_first=False).astype(float)
X = X.drop(columns=['bin_lt01', 'exp_20x12']); X.insert(0, 'Intercept', 1.0)
Z = pd.get_dummies(U.scen.astype(str)).astype(float)
bm = BinomialBayesMixedGLM(U.worse.values, X.values, Z.values, np.zeros(Z.shape[1], dtype=int), vcp_p=1.0, fe_p=2.0)
fit = bm.fit_vb()
for j, name in enumerate(X.columns):
    if name.startswith('bin_'):
        mu, sd = fit.fe_mean[j], fit.fe_sd[j]
        rows.append(dict(model='C: worse vs better (mixed logistic, VB)', term=name, OR=np.exp(mu), lo=np.exp(mu - 1.96 * sd), hi=np.exp(mu + 1.96 * sd), p=np.nan, n=len(U), clusters=U.scen.nunique(), icc=np.nan))
print('random-intercept SD (scenario):', float(np.exp(fit.vcp_mean[0])))

# E: magnitude, GEE Gaussian with robust (sandwich) errors on the loss difference in % of the RR-ILS mean
Lbar = ref.groupby(['grid', 'fleet']).L0.mean().rename('Lbar').reset_index()
Dall = Dall.merge(Lbar, on=['grid', 'fleet']).sort_values('scen')
Dall['dlp'] = 100 * Dall.dl / Dall.Lbar
lo_, hi_ = Dall.dlp.quantile([0.01, 0.99]); Dall['dlw'] = Dall.dlp.clip(lo_, hi_)
for y, lab in [('dlp', 'E: loss excess, % (GEE Gaussian)'), ('dlw', 'E2: loss excess winsorized 1/99%, % (GEE Gaussian)')]:
    m = smf.gee(y + " ~ " + fb, groups='scen', data=Dall, family=sm.families.Gaussian(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    ci = m.conf_int()
    for t in m.params.index:
        if t.startswith('C(bin'):
            rows.append(dict(model=lab, term=t, OR=m.params[t], lo=ci.loc[t, 0], hi=ci.loc[t, 1], p=m.pvalues[t], n=len(Dall), clusters=Dall.scen.nunique(), icc=float(m.cov_struct.dep_params)))
# F: share of untied pairs in which the heuristic is worse, per bin (GEE intercept-only, scenario clusters)
for b, d in U.groupby('bin'):
    m = smf.gee("worse ~ 1", groups='scen', data=d.sort_values('scen'), family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    ci = m.conf_int(); f = lambda x: 1 / (1 + np.exp(-x))
    rows.append(dict(model='F: P(worse | outcome differs) (GEE)', term=b, OR=f(m.params.iloc[0]), lo=f(ci.iloc[0, 0]), hi=f(ci.iloc[0, 1]), p=m.pvalues.iloc[0], n=len(d), clusters=d.scen.nunique(), icc=np.nan))
T = pd.DataFrame(rows); T.to_csv(f"{R}/tables/v21_gap_models.csv", index=False)
print(T.round(4).to_string())
