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
import zipfile
from pathlib import Path
import multiprocessing as mp

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, rankdata

BASE = Path(os.environ.get('WILDFIRE_MASTER_ROOT', str(Path.cwd()/'wildfire_master_outputs')))
sys.path.insert(0, str(BASE))
import wildfire_multiscale_rrils_final as wf

OUT = BASE / 'candidate_sensitivity'
OUT.mkdir(parents=True, exist_ok=True)

# Pre-specified robustness design: approximately 0.75 K, 1.00 K, 1.25 K
# around the final baseline cap, on a medium-severe and a large-extreme condition.
CONDITIONS = [(15, 'Severe'), (30, 'Extreme')]
CAPS = {
    15: [23, 30, 38],   # round(0.75*30), 30, round(1.25*30)
    30: [53, 70, 88],   # round(0.75*70), 70, round(1.25*70)
}
BASELINE_CAP = {15: 30, 30: 70}
METHODS = list(wf.METHODS)  # includes Greedy + 7 optimization methods
OPT_METHODS = [m for m in METHODS if m != 'Greedy']
RUNS = int(os.environ.get('WILDFIRE_SENS_RUNS','30'))
NFE = int(os.environ.get('WILDFIRE_SENS_NFE','5000'))
POP = int(os.environ.get('WILDFIRE_POP','30'))
BOOT_REPS = int(os.environ.get('WILDFIRE_BOOT_REPS','10000'))


def simulate_with_candidate_diagnostics(sc, alg, cap):
    grid=sc['grid']; profile=sc['profile']; run_id=sc['run_id']
    max_steps=wf.MAX_STEPS[grid]
    active=sc['active'].copy(); burned=sc['burned'].copy(); age=np.zeros((grid,grid),np.int64); locs=sc['locs'].copy()
    travel=0.; containment=max_steps+1; tic=time.perf_counter()
    decision_epochs=0; candidate_sum=0; binding_epochs=0; active_sum=0; max_active=0
    for t in range(max_steps):
        nactive=int(active.sum())
        if nactive==0:
            containment=t; break
        decision_epochs += 1
        csz=min(nactive, cap)
        candidate_sum += csz
        active_sum += nactive
        max_active=max(max_active,nactive)
        if nactive > cap:
            binding_epochs += 1
        ass=wf.choose(sc,active,locs,alg,grid,profile,run_id,t,cap,POP,NFE,3)
        supp=np.zeros((grid,grid),np.float64)
        for r,(yy,xx) in enumerate(ass):
            travel += math.hypot(int(locs[r,0])-yy,int(locs[r,1])-xx)
            locs[r]=[yy,xx]; supp[yy,xx]+=wf.POWER[r]
        contained=set()
        for y,x in zip(*np.where(active==1)):
            y=int(y); x=int(x); s=supp[y,x]
            cp=max(0,min(.96,.025+.72*s-.06*(sc['sev']-1)))
            if sc['contain_u'][t,y,x] < cp:
                contained.add((y,x))
        newfires=[]
        for y,x in zip(*np.where(active==1)):
            y=int(y); x=int(x)
            if (y,x) in contained: continue
            damp=math.exp(-2.8*supp[y,x])
            for k,(dy,dx) in enumerate(wf.DIRS):
                ny,nx=y+int(dy),x+int(dx)
                if not(0<=ny<grid and 0<=nx<grid) or burned[ny,nx]==1: continue
                if sc['spread_u'][t,y,x,k] < sc['sp'][y,x,k]*damp:
                    newfires.append((ny,nx))
        nxt=active.copy()
        for c in contained: nxt[c]=0
        for y,x in zip(*np.where(active==1)):
            y=int(y); x=int(x)
            if (y,x) in contained: continue
            age[y,x]+=1
            if age[y,x]>=3:
                pb=min(.18+.08*(age[y,x]-3),.5)
                if sc['burnout_u'][t,y,x] < pb: nxt[y,x]=0
        for c in newfires:
            burned[c]=1; nxt[c]=1; age[c]=0
        active=nxt
    if active.sum()==0 and containment==max_steps+1: containment=max_steps
    runtime=time.perf_counter()-tic
    loss=float(sc['value'][burned.astype(bool)].sum())
    return dict(
        burned_cells=int(burned.sum()), burned_fraction=float(burned.sum()/(grid*grid)),
        weighted_loss=loss, loss_per_node=float(loss/(grid*grid)),
        containment_time=int(containment), containment_rate=float(containment<=max_steps),
        travel_effort=float(travel), runtime_s=float(runtime),
        decision_epochs=int(decision_epochs),
        mean_candidate_size=float(candidate_sum/decision_epochs) if decision_epochs else 0.0,
        mean_active_size=float(active_sum/decision_epochs) if decision_epochs else 0.0,
        max_active_size=int(max_active),
        cap_binding_epochs=int(binding_epochs),
        cap_binding_rate=float(binding_epochs/decision_epochs) if decision_epochs else 0.0,
    )


def run_task(args):
    grid, profile, run_id, cap = args
    sc = wf.build_scenario(grid, profile, run_id, wf.MAX_STEPS[grid])
    rows=[]
    for alg in METHODS:
        res=simulate_with_candidate_diagnostics(sc, alg, cap)
        rows.append(dict(
            grid=grid, nodes=grid*grid, profile=profile, run=run_id,
            algorithm=alg, NFE=NFE, POP=POP, R=wf.R,
            candidate_cap=cap, baseline_cap=BASELINE_CAP[grid],
            cap_ratio=float(cap/BASELINE_CAP[grid]),
            cap_level=('Low' if cap<BASELINE_CAP[grid] else ('Baseline' if cap==BASELINE_CAP[grid] else 'High')),
            max_steps=wf.MAX_STEPS[grid], n_ignitions=sc['n_ignitions'],
            block=f'{grid}_{profile}_{run_id}', scenario_seed=wf.scenario_seed(grid,profile,run_id),
            **res
        ))
    return rows


def q90(x): return float(np.quantile(x,.90))
def q95(x): return float(np.quantile(x,.95))


def bootstrap_mean_ci(values, seed, reps=BOOT_REPS):
    v=np.asarray(values,float); rng=np.random.default_rng(seed)
    idx=rng.integers(0,len(v),size=(reps,len(v)))
    means=v[idx].mean(axis=1)
    return np.quantile(means,[.025,.975])


def bootstrap_diff_ci(a,b,seed,reps=BOOT_REPS):
    a=np.asarray(a,float); b=np.asarray(b,float); d=a-b
    rng=np.random.default_rng(seed)
    idx=rng.integers(0,len(d),size=(reps,len(d)))
    means=d[idx].mean(axis=1)
    return np.quantile(means,[.025,.975])


def rank_biserial_a_better(a,b):
    # Positive means a tends to have LOWER loss than b.
    d=np.asarray(b,float)-np.asarray(a,float)
    d=d[d!=0]
    if len(d)==0:return 0.0
    rr=rankdata(np.abs(d),method='average')
    wp=float(rr[d>0].sum()); wn=float(rr[d<0].sum())
    return (wp-wn)/(wp+wn) if wp+wn>0 else 0.0


def holm_adjust(pvals):
    p=np.asarray(pvals,float); m=len(p); order=np.argsort(p); out=np.empty(m); running=0.0
    for rank,idx in enumerate(order):
        running=max(running,(m-rank)*p[idx]); out[idx]=min(1.0,running)
    return out


def safe_wilcoxon(d):
    d=np.asarray(d,float)
    if np.allclose(d,0): return 0.0,1.0
    try:return wilcoxon(d,zero_method='wilcox',alternative='two-sided',method=os.environ.get('WILDFIRE_WILCOXON_METHOD','auto'))
    except ValueError:return 0.0,1.0


def analyze(df):
    summary=(df.groupby(['grid','profile','candidate_cap','cap_level','cap_ratio','algorithm'],sort=False)
        .agg(n=('weighted_loss','size'),loss_mean=('weighted_loss','mean'),loss_sd=('weighted_loss','std'),
             loss_median=('weighted_loss','median'),p90=('weighted_loss',q90),p95=('weighted_loss',q95),
             containment_rate=('containment_rate','mean'),loss_per_node_mean=('loss_per_node','mean'),
             burned_fraction_mean=('burned_fraction','mean'),travel_mean=('travel_effort','mean'),
             runtime_mean=('runtime_s','mean'),mean_candidate_size=('mean_candidate_size','mean'),
             mean_active_size=('mean_active_size','mean'),cap_binding_rate=('cap_binding_rate','mean'),
             decision_epochs_mean=('decision_epochs','mean'))
        .reset_index())

    cirows=[]
    for _,row in summary.iterrows():
        x=df[(df.grid==row.grid)&(df.profile==row.profile)&(df.candidate_cap==row.candidate_cap)&(df.algorithm==row.algorithm)].sort_values('run')
        seed=20260918+int(row.grid)*100000+int(row.candidate_cap)*101+METHODS.index(row.algorithm)*1009
        lo,hi=bootstrap_mean_ci(x.weighted_loss.values,seed)
        cirows.append((int(row.grid),row.profile,int(row.candidate_cap),row.algorithm,float(lo),float(hi)))
    cidf=pd.DataFrame(cirows,columns=['grid','profile','candidate_cap','algorithm','ci95_low','ci95_high'])
    summary=summary.merge(cidf,on=['grid','profile','candidate_cap','algorithm'],how='left')
    summary.to_csv(OUT/'candidate_sensitivity_summary.csv',index=False)
    summary[summary.algorithm=='RR-ILS'].sort_values(['grid','candidate_cap']).to_csv(OUT/'candidate_sensitivity_rrils_summary.csv',index=False)

    # Within-method candidate-cap sensitivity: low vs baseline, baseline vs high, low vs high.
    contrastrows=[]; friedrows=[]
    for (g,p,alg),x in df.groupby(['grid','profile','algorithm']):
        caps=CAPS[int(g)]; low,base,high=caps
        wide=x.pivot(index='run',columns='candidate_cap',values='weighted_loss')
        # Friedman across the three caps.
        try:
            st,pv=friedmanchisquare(*[wide[c].values for c in caps])
            if not np.isfinite(st): st,pv=0.0,1.0
        except Exception:
            st,pv=0.0,1.0
        friedrows.append(dict(grid=g,profile=p,algorithm=alg,n_blocks=len(wide),friedman_chi2=float(st),p_value=float(pv)))
        raw=[]; temp=[]
        for c0,c1,label in [(low,base,'Low vs Baseline'),(base,high,'Baseline vs High'),(low,high,'Low vs High')]:
            a=wide[c0].values; b=wide[c1].values
            # difference second - first; negative means larger cap improved loss.
            d=b-a; ws,pv=safe_wilcoxon(d)
            lo,hi=bootstrap_diff_ci(b,a,seed=20260918+int(g)*100000+c0*31+c1*101+METHODS.index(alg)*1543)
            temp.append(dict(grid=g,profile=p,algorithm=alg,contrast=label,cap_first=c0,cap_second=c1,
                             mean_first=float(a.mean()),mean_second=float(b.mean()),
                             mean_change_second_minus_first=float(d.mean()),
                             relative_improvement_pct=float(100*(a.mean()-b.mean())/a.mean()) if a.mean()!=0 else 0.0,
                             ci95_low=float(lo),ci95_high=float(hi),wilcoxon_stat=float(ws),p_raw=float(pv),
                             second_cap_better_effect=float(rank_biserial_a_better(b,a)),
                             second_cap_wins=int(np.sum(d<0)),ties=int(np.sum(d==0)),second_cap_losses=int(np.sum(d>0))))
            raw.append(pv)
        adj=holm_adjust(raw)
        for r,pa in zip(temp,adj): r['p_holm_within_method']=float(pa); contrastrows.append(r)
    contrasts=pd.DataFrame(contrastrows)
    contrasts.to_csv(OUT/'candidate_sensitivity_cap_contrasts.csv',index=False)
    pd.DataFrame(friedrows).to_csv(OUT/'candidate_sensitivity_friedman.csv',index=False)

    # RR-ILS versus comparator at each cap and condition.
    pairrows=[]
    for (g,p,c),x in df[df.algorithm!='Greedy'].groupby(['grid','profile','candidate_cap']):
        wide=x.pivot(index='run',columns='algorithm',values='weighted_loss')
        raw=[]; temp=[]
        for other in [m for m in OPT_METHODS if m!='RR-ILS']:
            a=wide['RR-ILS'].values; b=wide[other].values; d=a-b
            ws,pv=safe_wilcoxon(d)
            lo,hi=bootstrap_diff_ci(a,b,seed=20260918+int(g)*100000+int(c)*197+OPT_METHODS.index(other)*7919)
            temp.append(dict(grid=g,profile=p,candidate_cap=c,method_a='RR-ILS',method_b=other,
                             rr_mean=float(a.mean()),other_mean=float(b.mean()),mean_diff_rr_minus_other=float(d.mean()),
                             ci95_low=float(lo),ci95_high=float(hi),wilcoxon_stat=float(ws),p_raw=float(pv),
                             rank_biserial_rr_better=float(rank_biserial_a_better(a,b)),
                             rr_wins=int(np.sum(d<0)),ties=int(np.sum(d==0)),rr_losses=int(np.sum(d>0))))
            raw.append(pv)
        adj=holm_adjust(raw)
        for r,pa in zip(temp,adj): r['p_holm']=float(pa); pairrows.append(r)
    pd.DataFrame(pairrows).to_csv(OUT/'candidate_sensitivity_rrils_pairwise.csv',index=False)

    # Trade-off relative to baseline cap: mean loss and runtime deltas.
    trade=[]
    for (g,p,alg),x in summary.groupby(['grid','profile','algorithm']):
        base=BASELINE_CAP[int(g)]
        b=x[x.candidate_cap==base].iloc[0]
        for _,r in x.sort_values('candidate_cap').iterrows():
            trade.append(dict(grid=g,profile=p,algorithm=alg,candidate_cap=int(r.candidate_cap),cap_ratio=float(r.cap_ratio),
                              loss_mean=float(r.loss_mean),runtime_mean=float(r.runtime_mean),
                              loss_change_vs_baseline_pct=float(100*(r.loss_mean-b.loss_mean)/b.loss_mean) if b.loss_mean!=0 else 0.0,
                              runtime_change_vs_baseline_pct=float(100*(r.runtime_mean-b.runtime_mean)/b.runtime_mean) if b.runtime_mean!=0 else 0.0,
                              cap_binding_rate=float(r.cap_binding_rate),mean_candidate_size=float(r.mean_candidate_size)))
    trade=pd.DataFrame(trade)
    trade.to_csv(OUT/'candidate_sensitivity_tradeoff.csv',index=False)

    return summary, contrasts, trade


def make_figures(summary,trade):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Mean loss by cap, all optimization methods, one chart per condition.
    for g,p in CONDITIONS:
        x=summary[(summary.grid==g)&(summary.profile==p)&(summary.algorithm!='Greedy')]
        fig,ax=plt.subplots(figsize=(8.2,5.2))
        for alg in OPT_METHODS:
            z=x[x.algorithm==alg].sort_values('candidate_cap')
            ax.plot(z.candidate_cap,z.loss_mean,marker='o',label=alg)
        ax.axvline(BASELINE_CAP[g],linestyle='--',linewidth=1)
        ax.set_xlabel('Candidate-set limit Kmax')
        ax.set_ylabel('Mean weighted wildfire loss')
        ax.set_title(f'Candidate-set sensitivity: {g}x{g} {p}')
        ax.grid(True,alpha=.25); ax.legend(fontsize=8,ncol=2)
        fig.tight_layout(); fig.savefig(OUT/f'candidate_sensitivity_mean_loss_{g}x{g}_{p.lower()}.png',dpi=220); plt.close(fig)

        fig,ax=plt.subplots(figsize=(8.2,5.2))
        for alg in OPT_METHODS:
            z=x[x.algorithm==alg].sort_values('candidate_cap')
            ax.plot(z.candidate_cap,z.runtime_mean,marker='o',label=alg)
        ax.axvline(BASELINE_CAP[g],linestyle='--',linewidth=1)
        ax.set_xlabel('Candidate-set limit Kmax')
        ax.set_ylabel('Mean wall-clock runtime (s)')
        ax.set_title(f'Runtime vs candidate-set limit: {g}x{g} {p}')
        ax.grid(True,alpha=.25); ax.legend(fontsize=8,ncol=2)
        fig.tight_layout(); fig.savefig(OUT/f'candidate_sensitivity_runtime_{g}x{g}_{p.lower()}.png',dpi=220); plt.close(fig)

    # RR-ILS normalized loss/runtime trade-off across the two conditions.
    fig,ax=plt.subplots(figsize=(7.8,5.0))
    for g,p in CONDITIONS:
        z=trade[(trade.grid==g)&(trade.profile==p)&(trade.algorithm=='RR-ILS')].sort_values('candidate_cap')
        ax.plot(z.cap_ratio,z.loss_change_vs_baseline_pct,marker='o',label=f'{g}x{g} {p}')
    ax.axhline(0,linewidth=1); ax.axvline(1,linewidth=1,linestyle='--')
    ax.set_xlabel('Candidate cap relative to baseline')
    ax.set_ylabel('RR-ILS mean-loss change vs baseline cap (%)')
    ax.set_title('RR-ILS candidate-set robustness')
    ax.grid(True,alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(OUT/'candidate_sensitivity_rrils_loss_robustness.png',dpi=220); plt.close(fig)

    fig,ax=plt.subplots(figsize=(7.8,5.0))
    for g,p in CONDITIONS:
        z=trade[(trade.grid==g)&(trade.profile==p)&(trade.algorithm=='RR-ILS')].sort_values('candidate_cap')
        ax.plot(z.cap_ratio,z.runtime_change_vs_baseline_pct,marker='o',label=f'{g}x{g} {p}')
    ax.axhline(0,linewidth=1); ax.axvline(1,linewidth=1,linestyle='--')
    ax.set_xlabel('Candidate cap relative to baseline')
    ax.set_ylabel('RR-ILS runtime change vs baseline cap (%)')
    ax.set_title('RR-ILS runtime sensitivity to candidate-set size')
    ax.grid(True,alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(OUT/'candidate_sensitivity_rrils_runtime_robustness.png',dpi=220); plt.close(fig)

    # Candidate-cap binding diagnostic for RR-ILS.
    fig,ax=plt.subplots(figsize=(7.8,5.0))
    for g,p in CONDITIONS:
        z=summary[(summary.grid==g)&(summary.profile==p)&(summary.algorithm=='RR-ILS')].sort_values('candidate_cap')
        ax.plot(z.candidate_cap,100*z.cap_binding_rate,marker='o',label=f'{g}x{g} {p}')
    ax.set_xlabel('Candidate-set limit Kmax')
    ax.set_ylabel('Decision epochs with binding cap (%)')
    ax.set_title('How often the candidate-set limit is active for RR-ILS')
    ax.grid(True,alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(OUT/'candidate_sensitivity_rrils_cap_binding.png',dpi=220); plt.close(fig)


def main():
    t0=time.perf_counter()
    # Warm numba before forking.
    dummy=wf.build_scenario(15,'Severe',999,2)
    _=wf.rh_obj(np.full(wf.R,.5),1,BASELINE_CAP[15],dummy['active'],dummy['locs'],dummy['value'],dummy['slope'],dummy['sp'],dummy['risk'],dummy['sev'])

    tasks=[(g,p,r,c) for g,p in CONDITIONS for c in CAPS[g] for r in range(RUNS)]
    rows=[]; total=len(tasks); checkpoint=OUT/'candidate_sensitivity_checkpoint.csv'
    ctx=mp.get_context('fork'); workers=int(os.environ.get('WILDFIRE_WORKERS', str(min(6,os.cpu_count() or 1))))
    with ctx.Pool(processes=workers) as pool:
        for k,outrows in enumerate(pool.imap_unordered(run_task,tasks,chunksize=1),1):
            rows.extend(outrows)
            if k%10==0 or k==total:
                pd.DataFrame(rows).to_csv(checkpoint,index=False)
                print(f'blocks {k}/{total}; episodes {len(rows)}; elapsed {time.perf_counter()-t0:.1f}s',flush=True)

    df=pd.DataFrame(rows).sort_values(['grid','profile','candidate_cap','run','algorithm']).reset_index(drop=True)
    df.to_csv(OUT/'candidate_sensitivity_1440episodes.csv',index=False)

    summary,contrasts,trade=analyze(df)
    make_figures(summary,trade)

    # Verify that baseline-cap outputs reproduce the final full benchmark exactly in outcome columns.
    final=pd.read_csv(BASE/'wildfire_final8_all_2880episodes.csv')
    checks=[]
    for g,p in CONDITIONS:
        base=BASELINE_CAP[g]
        a=df[(df.grid==g)&(df.profile==p)&(df.candidate_cap==base)].copy()
        b=final[(final.grid==g)&(final.profile==p)].copy()
        keys=['run','algorithm']; cols=['weighted_loss','burned_cells','containment_time','travel_effort']
        m=a[keys+cols].merge(b[keys+cols],on=keys,suffixes=('_sens','_final'))
        diffs={col:float(np.max(np.abs(m[f'{col}_sens'].to_numpy(float)-m[f'{col}_final'].to_numpy(float)))) for col in cols}
        checks.append(dict(grid=g,profile=p,candidate_cap=base,n_matched=len(m),**{f'max_abs_diff_{k}':v for k,v in diffs.items()}))
    checkdf=pd.DataFrame(checks); checkdf.to_csv(OUT/'candidate_sensitivity_baseline_reproduction_check.csv',index=False)

    meta={
        'experiment':'Candidate-set sensitivity for final wildfire simulation-optimization framework',
        'date':'2026-09-18','conditions':[{'grid':g,'profile':p} for g,p in CONDITIONS],
        'candidate_caps':{str(g):CAPS[g] for g,p in CONDITIONS},
        'baseline_caps':{str(g):BASELINE_CAP[g] for g,p in CONDITIONS},
        'design':'Approximately 0.75x, 1.00x, and 1.25x the final baseline Kmax, rounded to nearest integer.',
        'methods':METHODS,'runs_per_condition_cap':RUNS,'NFE':NFE,'population_size':POP,
        'common_random_numbers':True,'same_search_seed_across_caps':True,
        'total_episodes':int(len(df)),'bootstrap_reps':BOOT_REPS,
        'purpose':'Robustness analysis of the risk-informed candidate-set limit; not a tuning exercise.',
        'diagnostics':'Tracks mean candidate size and the fraction of decision epochs at which active cells exceed Kmax.',
        'elapsed_wall_s':time.perf_counter()-t0,
    }
    with open(OUT/'candidate_sensitivity_metadata.json','w') as f:json.dump(meta,f,indent=2)

    readme=f'''CANDIDATE-SET SENSITIVITY\n=========================\n\nDesign\n------\nConditions: 15x15 Severe and 30x30 Extreme\nCandidate caps: 15x15 -> {CAPS[15]} (baseline 30); 30x30 -> {CAPS[30]} (baseline 70)\nMethods: {METHODS}\nRuns: {RUNS} paired stochastic scenarios per condition and cap\nNFE: {NFE} per decision epoch for iterative methods\nTotal episodes: {len(df)}\n\nThe low/high caps are approximately 0.75x and 1.25x the manuscript baseline Kmax.\nAll cap levels use identical stochastic scenarios. Search seeds are also identical across cap levels for a fixed scenario and algorithm because the final search_seed function does not depend on Kmax.\n\nThe experiment is a robustness analysis, not a parameter-tuning exercise.\n\nOutputs include raw episodes, summaries with 95% bootstrap CIs, paired cap contrasts with Wilcoxon/Holm/effect sizes, RR-ILS-vs-comparator statistics, candidate-binding diagnostics, trade-off tables, reproduction checks, and figures.\n'''
    (OUT/'README_CANDIDATE_SENSITIVITY.txt').write_text(readme)

    zpath=OUT/'candidate_sensitivity_package.zip'
    with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
        for fp in OUT.iterdir():
            if fp.is_file() and fp.name not in {zpath.name,'candidate_sensitivity_checkpoint.csv'}:
                z.write(fp,arcname=fp.name)

    rr=summary[summary.algorithm=='RR-ILS'].sort_values(['grid','candidate_cap'])
    print('\nRR-ILS SUMMARY\n',rr.to_string(index=False),flush=True)
    print('\nRR-ILS CAP CONTRASTS\n',contrasts[contrasts.algorithm=='RR-ILS'].to_string(index=False),flush=True)
    print('\nBASELINE REPRODUCTION CHECK\n',checkdf.to_string(index=False),flush=True)
    print('\nFINAL',zpath,'elapsed',time.perf_counter()-t0,flush=True)

if __name__=='__main__':
    main()
