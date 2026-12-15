from __future__ import annotations

import os
os.environ.setdefault('NUMBA_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')

import sys
import time
import json
import math
from pathlib import Path
from itertools import combinations
import multiprocessing as mp

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, rankdata

BASE = Path(os.environ.get('WILDFIRE_MASTER_ROOT', str(Path.cwd()/'wildfire_master_outputs')))
sys.path.insert(0, str(BASE))
import wildfire_multiscale_rrils_final as wf

OUT = BASE / 'nfe_sensitivity'
OUT.mkdir(parents=True, exist_ok=True)

# Final sensitivity design agreed for the manuscript.
CONDITIONS = [(15, 'Severe'), (30, 'Extreme')]
BUDGETS = [int(x) for x in os.environ.get('WILDFIRE_NFE_BUDGETS','500,1000,2500,5000').split(',') if x.strip()]
METHODS = ['ILS-adapted', 'RR-ILS', 'FPSO-inspired', 'PSO', 'GWO', 'DE', 'RH-PSO']
RUNS = int(os.environ.get('WILDFIRE_SENS_RUNS','30'))
POP = int(os.environ.get('WILDFIRE_POP','30'))
BOOT_REPS = int(os.environ.get('WILDFIRE_BOOT_REPS','10000'))


def run_task(args):
    grid, profile, run_id, nfe = args
    max_steps = wf.MAX_STEPS[grid]
    cap = wf.CANDIDATE_CAPS[grid]
    sc = wf.build_scenario(grid, profile, run_id, max_steps)
    rows = []
    for alg in METHODS:
        res = wf.simulate_from_scenario(sc, alg, nfe=nfe, pop=POP, h_rh=3,
                                        max_steps=max_steps, cap=cap)
        rows.append(dict(
            grid=grid, nodes=grid*grid, profile=profile, run=run_id,
            algorithm=alg, NFE=nfe, POP=POP, R=wf.R,
            candidate_cap=cap, max_steps=max_steps,
            n_ignitions=sc['n_ignitions'],
            block=f'{grid}_{profile}_{run_id}',
            scenario_seed=wf.scenario_seed(grid, profile, run_id),
            **res
        ))
    return rows


def q90(x): return float(np.quantile(x, .90))
def q95(x): return float(np.quantile(x, .95))


def bootstrap_mean_ci(values, seed, reps=BOOT_REPS):
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(reps, len(v)))
    means = v[idx].mean(axis=1)
    return np.quantile(means, [.025, .975])


def bootstrap_diff_ci(a, b, seed, reps=BOOT_REPS):
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(reps, len(d)))
    means = d[idx].mean(axis=1)
    return np.quantile(means, [.025, .975])


def rank_biserial_a_better(a, b):
    # positive means a tends to have lower loss than b
    d = np.asarray(b, float) - np.asarray(a, float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    rr = rankdata(np.abs(d), method='average')
    wp = float(rr[d > 0].sum()); wn = float(rr[d < 0].sum())
    return (wp - wn) / (wp + wn) if wp + wn > 0 else 0.0


def holm_adjust(pvals):
    p = np.asarray(pvals, float); m = len(p)
    order = np.argsort(p); out = np.empty(m); running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m-rank)*p[idx])
        out[idx] = min(1.0, running)
    return out


def analyze(df):
    # Main condition x budget x method summary.
    summary = (df.groupby(['grid','profile','NFE','algorithm'], sort=False)
        .agg(n=('weighted_loss','size'),
             loss_mean=('weighted_loss','mean'),
             loss_sd=('weighted_loss','std'),
             loss_median=('weighted_loss','median'),
             p90=('weighted_loss', q90),
             p95=('weighted_loss', q95),
             containment_rate=('containment_rate','mean'),
             loss_per_node_mean=('loss_per_node','mean'),
             burned_fraction_mean=('burned_fraction','mean'),
             travel_mean=('travel_effort','mean'),
             runtime_mean=('runtime_s','mean'))
        .reset_index())

    cirows=[]
    for i,row in summary.iterrows():
        x = df[(df.grid==row.grid)&(df.profile==row.profile)&(df.NFE==row.NFE)&(df.algorithm==row.algorithm)].sort_values('run')
        lo,hi = bootstrap_mean_ci(x.weighted_loss.values,
                                  seed=20260918 + int(row.grid)*100000 + int(row.NFE) + METHODS.index(row.algorithm)*1009)
        cirows.append((int(row.grid),row.profile,int(row.NFE),row.algorithm,float(lo),float(hi)))
    cidf=pd.DataFrame(cirows, columns=['grid','profile','NFE','algorithm','ci95_low','ci95_high'])
    summary=summary.merge(cidf,on=['grid','profile','NFE','algorithm'],how='left')
    summary.to_csv(OUT/'nfe_sensitivity_summary.csv',index=False)

    # Ranking / Friedman at every condition and budget.
    rankrows=[]; friedrows=[]
    for (g,p,b),x in df.groupby(['grid','profile','NFE']):
        wide=x.pivot(index='run',columns='algorithm',values='weighted_loss').loc[:,METHODS]
        rmat=np.vstack([rankdata(row,method='average') for row in wide.to_numpy()])
        avgr=rmat.mean(axis=0)
        for alg,r in zip(METHODS,avgr): rankrows.append(dict(grid=g,profile=p,NFE=b,algorithm=alg,average_rank=float(r)))
        st,pv=friedmanchisquare(*[wide[a].values for a in METHODS])
        friedrows.append(dict(grid=g,profile=p,NFE=b,n_blocks=len(wide),friedman_chi2=float(st),p_value=float(pv)))
    pd.DataFrame(rankrows).to_csv(OUT/'nfe_sensitivity_average_ranks.csv',index=False)
    pd.DataFrame(friedrows).to_csv(OUT/'nfe_sensitivity_friedman.csv',index=False)

    # RR-ILS pairwise against each comparator by condition and budget.
    pairrows=[]
    for (g,p,b),x in df.groupby(['grid','profile','NFE']):
        wide=x.pivot(index='run',columns='algorithm',values='weighted_loss')
        raw=[]; temp=[]
        for other in [m for m in METHODS if m!='RR-ILS']:
            a=wide['RR-ILS'].values; c=wide[other].values; d=a-c
            try: ws,pv=wilcoxon(d,zero_method='wilcox',alternative='two-sided',method=os.environ.get('WILDFIRE_WILCOXON_METHOD','auto'))
            except ValueError: ws,pv=0.0,1.0
            lo,hi=bootstrap_diff_ci(a,c,seed=20260918+g*100000+b+METHODS.index(other)*7919)
            temp.append(dict(grid=g,profile=p,NFE=b,method_a='RR-ILS',method_b=other,
                             rr_mean=float(a.mean()),other_mean=float(c.mean()),
                             mean_diff_rr_minus_other=float(d.mean()),ci95_low=float(lo),ci95_high=float(hi),
                             wilcoxon_stat=float(ws),p_raw=float(pv),
                             rank_biserial_rr_better=float(rank_biserial_a_better(a,c)),
                             rr_wins=int(np.sum(d<0)),ties=int(np.sum(d==0)),rr_losses=int(np.sum(d>0))))
            raw.append(pv)
        adj=holm_adjust(raw)
        for r,pa in zip(temp,adj): r['p_holm']=float(pa); pairrows.append(r)
    pd.DataFrame(pairrows).to_csv(OUT/'nfe_sensitivity_rrils_pairwise.csv',index=False)

    # Budget gains within each method, comparing successive budgets and 500 vs 5000.
    budgetrows=[]
    contrasts=[(500,1000),(1000,2500),(2500,5000),(500,5000)]
    for (g,p,alg),x in df.groupby(['grid','profile','algorithm']):
        wide=x.pivot(index='run',columns='NFE',values='weighted_loss')
        raw=[]; temp=[]
        for b0,b1 in contrasts:
            a=wide[b0].values; c=wide[b1].values
            # d = higher budget - lower budget; negative = higher budget improves loss
            d=c-a
            try: ws,pv=wilcoxon(d,zero_method='wilcox',alternative='two-sided',method=os.environ.get('WILDFIRE_WILCOXON_METHOD','auto'))
            except ValueError: ws,pv=0.0,1.0
            lo,hi=bootstrap_diff_ci(c,a,seed=20260918+g*100000+b0*3+b1+METHODS.index(alg)*1543)
            temp.append(dict(grid=g,profile=p,algorithm=alg,NFE_low=b0,NFE_high=b1,
                             mean_low=float(a.mean()),mean_high=float(c.mean()),
                             mean_change_high_minus_low=float(d.mean()),
                             relative_improvement_pct=float(100*(a.mean()-c.mean())/a.mean()) if a.mean()!=0 else 0.0,
                             ci95_low=float(lo),ci95_high=float(hi),wilcoxon_stat=float(ws),p_raw=float(pv),
                             high_budget_better_effect=float(rank_biserial_a_better(c,a)),
                             high_budget_wins=int(np.sum(d<0)),ties=int(np.sum(d==0)),high_budget_losses=int(np.sum(d>0))))
            raw.append(pv)
        adj=holm_adjust(raw)
        for r,pa in zip(temp,adj):r['p_holm_within_method']=float(pa);budgetrows.append(r)
    budgetdf=pd.DataFrame(budgetrows)
    budgetdf.to_csv(OUT/'nfe_sensitivity_budget_contrasts.csv',index=False)

    # Relative to B=5000 and smallest budget within 1% / 2% of final mean.
    satrows=[]
    for (g,p,alg),x in summary.groupby(['grid','profile','algorithm']):
        x=x.sort_values('NFE'); final=float(x[x.NFE==5000].loss_mean.iloc[0])
        vals=[]
        for _,r in x.iterrows():
            rel=100*(float(r.loss_mean)-final)/final if final!=0 else 0.0
            vals.append((int(r.NFE),float(r.loss_mean),rel,float(r.runtime_mean)))
        b1=next((b for b,m,rel,rt in vals if rel<=1.0),None)
        b2=next((b for b,m,rel,rt in vals if rel<=2.0),None)
        satrows.append(dict(grid=g,profile=p,algorithm=alg,mean_at_5000=final,
                            smallest_NFE_within_1pct_of_5000=b1,
                            smallest_NFE_within_2pct_of_5000=b2))
    sat=pd.DataFrame(satrows)
    sat.to_csv(OUT/'nfe_sensitivity_budget_saturation.csv',index=False)

    # Manuscript-focused RR-ILS table.
    rr=summary[summary.algorithm=='RR-ILS'].sort_values(['grid','profile','NFE']).copy()
    rr.to_csv(OUT/'nfe_sensitivity_rrils_summary.csv',index=False)

    # Greedy reference only once per condition, generated separately in main.
    return summary, budgetdf, sat


def make_figures(summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # One figure per condition, all iterative methods.
    for g,p in CONDITIONS:
        x=summary[(summary.grid==g)&(summary.profile==p)]
        fig,ax=plt.subplots(figsize=(8.2,5.2))
        for alg in METHODS:
            z=x[x.algorithm==alg].sort_values('NFE')
            ax.plot(z.NFE,z.loss_mean,marker='o',label=alg)
        ax.set_xscale('log')
        ax.set_xlabel('Objective-function evaluations per decision epoch (NFE)')
        ax.set_ylabel('Mean weighted wildfire loss')
        ax.set_title(f'NFE sensitivity: {g}x{g} {p}')
        ax.grid(True,alpha=.25)
        ax.legend(fontsize=8,ncol=2)
        fig.tight_layout()
        fig.savefig(OUT/f'nfe_sensitivity_mean_loss_{g}x{g}_{p.lower()}.png',dpi=220)
        plt.close(fig)

        fig,ax=plt.subplots(figsize=(8.2,5.2))
        for alg in METHODS:
            z=x[x.algorithm==alg].sort_values('NFE')
            ax.plot(z.NFE,z.runtime_mean,marker='o',label=alg)
        ax.set_xscale('log')
        ax.set_xlabel('Objective-function evaluations per decision epoch (NFE)')
        ax.set_ylabel('Mean wall-clock runtime (s)')
        ax.set_title(f'Runtime sensitivity: {g}x{g} {p}')
        ax.grid(True,alpha=.25)
        ax.legend(fontsize=8,ncol=2)
        fig.tight_layout()
        fig.savefig(OUT/f'nfe_sensitivity_runtime_{g}x{g}_{p.lower()}.png',dpi=220)
        plt.close(fig)

    # RR-ILS loss relative to its 5000-NFE endpoint.
    fig,ax=plt.subplots(figsize=(7.6,5.0))
    for g,p in CONDITIONS:
        z=summary[(summary.grid==g)&(summary.profile==p)&(summary.algorithm=='RR-ILS')].sort_values('NFE').copy()
        final=float(z[z.NFE==5000].loss_mean.iloc[0])
        z['excess_pct']=100*(z.loss_mean-final)/final
        ax.plot(z.NFE,z.excess_pct,marker='o',label=f'{g}x{g} {p}')
    ax.axhline(0,linewidth=1)
    ax.axhline(1,linewidth=1,linestyle='--')
    ax.set_xscale('log')
    ax.set_xlabel('Objective-function evaluations per decision epoch (NFE)')
    ax.set_ylabel('RR-ILS mean-loss excess relative to NFE=5000 (%)')
    ax.set_title('RR-ILS budget saturation')
    ax.grid(True,alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT/'nfe_sensitivity_rrils_saturation.png',dpi=220)
    plt.close(fig)


def main():
    t0=time.perf_counter()
    # Warm numba before forking.
    dummy=wf.build_scenario(15,'Severe',999,2)
    _=wf.rh_obj(np.full(wf.R,.5),1,wf.CANDIDATE_CAPS[15],dummy['active'],dummy['locs'],
                dummy['value'],dummy['slope'],dummy['sp'],dummy['risk'],dummy['sev'])

    tasks=[(g,p,r,b) for g,p in CONDITIONS for b in BUDGETS for r in range(RUNS)]
    rows=[]; total=len(tasks)
    ctx=mp.get_context('fork')
    workers=int(os.environ.get('WILDFIRE_WORKERS', str(min(6, os.cpu_count() or 1))))
    checkpoint=OUT/'nfe_sensitivity_checkpoint.csv'
    with ctx.Pool(processes=workers) as pool:
        for k,outrows in enumerate(pool.imap_unordered(run_task,tasks,chunksize=1),1):
            rows.extend(outrows)
            if k%10==0 or k==total:
                pd.DataFrame(rows).to_csv(checkpoint,index=False)
                print(f'blocks {k}/{total}; episodes {len(rows)}; elapsed {time.perf_counter()-t0:.1f}s',flush=True)

    df=pd.DataFrame(rows).sort_values(['grid','profile','NFE','run','algorithm']).reset_index(drop=True)
    df.to_csv(OUT/'nfe_sensitivity_1680episodes.csv',index=False)

    # Greedy reference, one evaluation per condition/run (NFE-independent).
    grows=[]
    for g,p in CONDITIONS:
        for r in range(RUNS):
            sc=wf.build_scenario(g,p,r,wf.MAX_STEPS[g])
            res=wf.simulate_from_scenario(sc,'Greedy',nfe=5000,pop=POP,h_rh=3,max_steps=wf.MAX_STEPS[g],cap=wf.CANDIDATE_CAPS[g])
            grows.append(dict(grid=g,nodes=g*g,profile=p,run=r,algorithm='Greedy',block=f'{g}_{p}_{r}',**res))
    pd.DataFrame(grows).to_csv(OUT/'nfe_sensitivity_greedy_reference_60episodes.csv',index=False)

    summary,budgetdf,sat=analyze(df)
    make_figures(summary)

    meta={
        'experiment':'NFE/budget sensitivity for final wildfire optimization framework',
        'date':'2026-09-18',
        'conditions':[{'grid':g,'profile':p} for g,p in CONDITIONS],
        'budgets':BUDGETS,
        'methods':METHODS,
        'runs_per_condition_budget':RUNS,
        'population_size':POP,
        'candidate_caps':{str(g):wf.CANDIDATE_CAPS[g] for g,p in CONDITIONS},
        'max_steps':{str(g):wf.MAX_STEPS[g] for g,p in CONDITIONS},
        'common_random_numbers':True,
        'same_search_seed_across_budgets':True,
        'nested_budget_interpretation':'For a fixed scenario and algorithm, search_seed is independent of NFE, so lower-budget searches use the same initialization/random stream as the corresponding higher-budget search up to divergence caused by stopping.',
        'total_iterative_algorithm_episodes':int(len(df)),
        'greedy_reference_episodes':int(len(grows)),
        'bootstrap_reps':BOOT_REPS,
        'purpose':'Assess solution-quality saturation and runtime trade-offs as objective-evaluation budget increases; not a parameter-tuning exercise.',
        'elapsed_wall_s':time.perf_counter()-t0,
    }
    with open(OUT/'nfe_sensitivity_metadata.json','w') as f: json.dump(meta,f,indent=2)

    readme=f'''NFE / BUDGET SENSITIVITY\n========================\n\nDesign\n------\nConditions: 15x15 Severe and 30x30 Extreme\nBudgets: {BUDGETS}\nMethods: {METHODS}\nRuns: {RUNS} paired stochastic scenarios per condition and budget\nTotal iterative-method episodes: {len(df)}\nGreedy reference episodes: {len(grows)}\n\nAll budgets use identical stochastic scenarios. Search seeds are also identical across budgets for a fixed scenario and algorithm because the final search_seed function does not depend on NFE. This creates a nested-budget sensitivity design.\n\nOutputs\n-------\n- nfe_sensitivity_1680episodes.csv: raw iterative-method episodes\n- nfe_sensitivity_summary.csv: mean/SD/quantile/containment/runtime and 95% bootstrap CI\n- nfe_sensitivity_rrils_summary.csv: RR-ILS-focused summary\n- nfe_sensitivity_budget_contrasts.csv: paired within-method budget contrasts\n- nfe_sensitivity_rrils_pairwise.csv: RR-ILS vs all comparators by budget/condition\n- nfe_sensitivity_budget_saturation.csv: smallest NFE within 1% and 2% of each method's NFE=5000 mean\n- nfe_sensitivity_average_ranks.csv and nfe_sensitivity_friedman.csv\n- figures for mean loss, runtime, and RR-ILS saturation\n'''
    (OUT/'README_NFE_SENSITIVITY.txt').write_text(readme)

    # Package.
    import zipfile
    zpath=OUT/'nfe_sensitivity_package.zip'
    with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
        for fp in OUT.iterdir():
            if fp.is_file() and fp.name not in {zpath.name,'nfe_sensitivity_checkpoint.csv'}:
                z.write(fp,arcname=fp.name)

    print('\nRR-ILS SUMMARY\n',summary[summary.algorithm=='RR-ILS'].to_string(index=False),flush=True)
    print('\nBUDGET SATURATION\n',sat.to_string(index=False),flush=True)
    print('\nFINAL',zpath,'elapsed',time.perf_counter()-t0,flush=True)

if __name__=='__main__':
    main()
