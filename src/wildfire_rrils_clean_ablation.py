from __future__ import annotations

import os
os.environ.setdefault('NUMBA_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')

import math
import time
import json
import sys
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, rankdata

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import wildfire_multiscale_rrils_final as wf

VARIANTS = ['ILS-base','ILS-R','ILS-RR','RR-ILS']


def shared_seed(grid:int, profile:str, run_id:int, t:int) -> int:
    # All ablation variants start from the exact same search seed.
    # The full RR-ILS therefore reproduces the main benchmark's RR-ILS seed.
    return wf.search_seed(grid, profile, run_id, t, 'RR-ILS')


def feasible_indices(sc, coords, r):
    out=[]
    for q,(y,x) in enumerate(coords):
        if wf.ENGINE[r] == 1 and sc['slope'][y,x] > .80:
            continue
        out.append(q)
    return out


def generic_random_initial(sc, active, locs, cap, rng):
    coords,_ = wf.candidate_data(sc,active,locs,cap)
    n=len(coords)
    if n==0:
        return np.zeros(wf.R)
    idx=np.zeros(wf.R,dtype=int)
    for r in range(wf.R):
        feas=feasible_indices(sc,coords,r)
        if not feas:
            feas=list(range(n))
        idx[r]=int(rng.choice(feas))
    return wf.indices_to_vector(idx,n)


def risk_only_initial(sc, active, locs, cap, rng, diversify=0.0):
    coords,_ = wf.candidate_data(sc,active,locs,cap)
    n=len(coords)
    if n==0:
        return np.zeros(wf.R)
    # coords are already in descending scenario-risk order.
    idx=np.zeros(wf.R,dtype=int)
    used=[]
    # Natural resource order avoids injecting POWER/SPEED into the risk-only stage.
    for r in range(wf.R):
        feas=feasible_indices(sc,coords,r)
        if not feas:
            feas=list(range(n))
        # Soft duplicate penalty based only on whether a candidate is already used.
        # Since risk is descending with q, retain the top feasible risk candidates.
        scores=[]
        for q in feas:
            y,x=coords[q]
            val=float(sc['risk'][y,x])
            if q in used:
                val -= .18*max(1.0,abs(val))
            scores.append((val,q))
        scores.sort(reverse=True)
        choices=[q for _,q in scores[:min(8,len(scores))]]
        if diversify>0 and len(choices)>1 and rng.random()<diversify:
            w=np.arange(len(choices),0,-1,dtype=float); w/=w.sum()
            q=int(rng.choice(choices,p=w))
        else:
            q=int(choices[0])
        idx[r]=q; used.append(q)
    return wf.indices_to_vector(idx,n)


def make_rankings(sc,active,locs,cap,rng,mode):
    coords,scores=wf.candidate_data(sc,active,locs,cap)
    n=len(coords)
    ranked=[]
    for r in range(wf.R):
        feas=feasible_indices(sc,coords,r)
        if not feas:
            feas=[0] if n else []
        if mode=='generic':
            arr=np.array(feas,dtype=int)
            if len(arr)>1:
                arr=rng.permutation(arr)
            rr=[int(q) for q in arr]
        elif mode=='risk':
            # top_candidates returns descending risk order, so q order is risk order.
            rr=[int(q) for q in feas]
        elif mode=='resource':
            rr=wf.feasible_best(scores,r,topk=n)
            if not rr and n:
                rr=[0]
        else:
            raise ValueError(mode)
        ranked.append(rr)
    return coords,scores,ranked


def nested_ils(fun,sc,active,locs,cap,seed,variant,nfe=5000):
    """Clean nested ablation engine.

    Common to all variants:
      * identical risk-informed candidate set C_t;
      * identical one-step surrogate objective and NFE budget;
      * identical operational greedy seed;
      * 14 initial solutions total;
      * same relocation head/tail sizes and stagnation schedule.

    Incremental components:
      ILS-base: generic random starts/ranking/perturbation.
      ILS-R: + explicit risk-guided construction and risk-ranked relocation.
      ILS-RR: + resource-aware construction and resource-specific ranking.
      RR-ILS: + heterogeneous pair swap and high-risk fire-front perturbation.
    """
    if variant=='RR-ILS':
        # Use the exact final implementation to guarantee consistency with the main benchmark.
        return wf.rr_ils(fun,sc,active,locs,cap,seed,nfe)

    rng=np.random.default_rng(seed)
    coords,scores=wf.candidate_data(sc,active,locs,cap)
    n=len(coords)
    if n==0:
        return np.zeros(wf.R)

    evals=0
    def evaluate(x):
        nonlocal evals
        if evals>=nfe:
            return np.inf
        v=float(fun(x)); evals+=1
        return v

    # Common strong operational seed.
    starts=[wf.vector_from_assignment(sc,active,wf.greedy_assignment(sc,active,locs,cap),cap)]

    if variant=='ILS-base':
        for _ in range(13):
            starts.append(generic_random_initial(sc,active,locs,cap,rng))
        rank_mode='generic'
    elif variant=='ILS-R':
        starts.append(risk_only_initial(sc,active,locs,cap,rng,diversify=0.0))
        for _ in range(12):
            starts.append(risk_only_initial(sc,active,locs,cap,rng,diversify=.65))
        rank_mode='risk'
    elif variant=='ILS-RR':
        starts.append(wf.risk_resource_initial(sc,active,locs,cap,rng,diversify=0.0))
        for _ in range(12):
            starts.append(wf.risk_resource_initial(sc,active,locs,cap,rng,diversify=.65))
        rank_mode='resource'
    else:
        raise ValueError(variant)

    best=None; bestf=np.inf
    for x in starts:
        if evals>=nfe: break
        f=evaluate(x)
        if f<bestf:
            best,bestf=x.copy(),f
    current,currentf=best.copy(),bestf

    # Build search order after initialization so all variants use their intended guidance.
    _,_,ranked=make_rankings(sc,active,locs,cap,rng,rank_mode)
    stagnation=0

    while evals<nfe:
        improved=False
        cand_best,cand_f=current.copy(),currentf
        cidx=wf.vector_to_indices(current,n)

        # Identical best-improvement relocation structure across variants.
        for r in rng.permutation(wf.R):
            if evals>=nfe: break
            rr=ranked[r]
            head=rr[:min(12,len(rr))]
            tail=rr[min(12,len(rr)):]
            qs=list(head)
            if tail:
                take=min(4,len(tail))
                qs += [int(q) for q in rng.choice(tail,size=take,replace=False)]
            if int(cidx[r]) not in qs:
                qs.append(int(cidx[r]))
            for q in qs:
                if evals>=nfe: break
                if int(q)==int(cidx[r]):
                    continue
                yidx=cidx.copy(); yidx[r]=int(q)
                y=wf.indices_to_vector(yidx,n)
                fy=evaluate(y)
                if fy<cand_f-1e-12:
                    cand_best,cand_f=y.copy(),fy; improved=True

        if improved:
            current,currentf=cand_best,cand_f
            if currentf<bestf:
                best,bestf=current.copy(),currentf
            stagnation=0
            continue

        # No pair swap in the first three ablation stages.
        stagnation += 1
        if evals>=nfe: break
        bidx=wf.vector_to_indices(best,n)
        pert=bidx.copy()
        k=min(wf.R,2+stagnation//3)
        selected=rng.choice(wf.R,size=min(k,wf.R),replace=False)

        # Generic perturbation for A0--A2: same strength schedule, no explicit risk-front direction.
        for r in selected:
            feas=feasible_indices(sc,coords,int(r))
            if not feas:
                feas=list(range(n))
            alt=[q for q in feas if q!=int(pert[int(r)])]
            if alt:
                pert[int(r)]=int(rng.choice(alt))

        px=wf.indices_to_vector(pert,n)
        pf=evaluate(px)
        current,currentf=px,pf
        if pf<bestf-1e-12:
            best,bestf=px.copy(),pf
            stagnation=0

    return best


def choose_variant(sc,active,locs,variant,grid,profile,run_id,t,cap,nfe=5000):
    fun=wf.make_fun(sc,active,locs,1,cap)
    seed=shared_seed(grid,profile,run_id,t)
    x=nested_ils(fun,sc,active,locs,cap,seed,variant,nfe)
    return wf.decode_first(sc,x,1,active,locs,cap)


def simulate_variant(sc,variant,nfe=5000,max_steps=None,cap=None):
    grid=sc['grid']; profile=sc['profile']; run_id=sc['run_id']
    if max_steps is None: max_steps=wf.MAX_STEPS[grid]
    if cap is None: cap=wf.CANDIDATE_CAPS[grid]
    active=sc['active'].copy(); burned=sc['burned'].copy(); age=np.zeros((grid,grid),np.int64); locs=sc['locs'].copy()
    travel=0.; containment=max_steps+1; tic=time.perf_counter()
    for t in range(max_steps):
        if active.sum()==0:
            containment=t; break
        ass=choose_variant(sc,active,locs,variant,grid,profile,run_id,t,cap,nfe)
        supp=np.zeros((grid,grid),np.float64)
        for r,(yy,xx) in enumerate(ass):
            travel += math.hypot(int(locs[r,0])-yy,int(locs[r,1])-xx)
            locs[r]=[yy,xx]; supp[yy,xx]+=wf.POWER[r]
        contained=set()
        for y,x in zip(*np.where(active==1)):
            y=int(y); x=int(x); s=supp[y,x]
            cp=max(0,min(.96,.025+.72*s-.06*(sc['sev']-1)))
            if sc['contain_u'][t,y,x]<cp:
                contained.add((y,x))
        newfires=[]
        for y,x in zip(*np.where(active==1)):
            y=int(y); x=int(x)
            if (y,x) in contained: continue
            damp=math.exp(-2.8*supp[y,x])
            for k,(dy,dx) in enumerate(wf.DIRS):
                ny,nx=y+int(dy),x+int(dx)
                if not(0<=ny<grid and 0<=nx<grid) or burned[ny,nx]==1:
                    continue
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
                if sc['burnout_u'][t,y,x]<pb:
                    nxt[y,x]=0
        for c in newfires:
            burned[c]=1; nxt[c]=1; age[c]=0
        active=nxt
    if active.sum()==0 and containment==max_steps+1:
        containment=max_steps
    runtime=time.perf_counter()-tic
    loss=float(sc['value'][burned.astype(bool)].sum())
    return dict(burned_cells=int(burned.sum()),burned_fraction=float(burned.sum()/(grid*grid)),
                weighted_loss=loss,loss_per_node=float(loss/(grid*grid)),
                containment_time=int(containment),containment_rate=float(containment<=max_steps),
                travel_effort=float(travel),runtime_s=float(runtime))


def run_block(args):
    grid,profile,run_id,nfe=args
    max_steps=wf.MAX_STEPS[grid]; cap=wf.CANDIDATE_CAPS[grid]
    sc=wf.build_scenario(grid,profile,run_id,max_steps)
    rows=[]
    for variant in VARIANTS:
        res=simulate_variant(sc,variant,nfe=nfe,max_steps=max_steps,cap=cap)
        rows.append(dict(grid=grid,nodes=grid*grid,profile=profile,run=run_id,variant=variant,R=wf.R,NFE=nfe,
                         candidate_cap=cap,n_ignitions=sc['n_ignitions'],max_steps=max_steps,
                         block=f'{grid}_{profile}_{run_id}',scenario_seed=wf.scenario_seed(grid,profile,run_id),
                         shared_search_seed=shared_seed(grid,profile,run_id,0),**res))
    return rows


def holm_adjust(pvals):
    p=np.asarray(pvals,float); m=len(p); order=np.argsort(p); out=np.empty(m); running=0.0
    for rank,idx in enumerate(order):
        running=max(running,(m-rank)*p[idx]); out[idx]=min(1.0,running)
    return out


def rank_biserial_a_better(a,b):
    # positive means lower loss for a than b
    d=np.asarray(b,float)-np.asarray(a,float); d=d[d!=0]
    if len(d)==0: return 0.0
    rr=rankdata(np.abs(d),method='average')
    wp=float(rr[d>0].sum()); wn=float(rr[d<0].sum())
    return (wp-wn)/(wp+wn) if wp+wn>0 else 0.0


def boot_ci_diff(a,b,idx):
    d=np.asarray(a,float)-np.asarray(b,float)
    vals=d[idx].mean(axis=1)
    lo,hi=np.quantile(vals,[.025,.975])
    return float(lo),float(hi)


def analyze(df,outdir:Path,boot_reps=10000):
    outdir.mkdir(parents=True,exist_ok=True)
    q90=lambda x: np.quantile(x,.90)
    q95=lambda x: np.quantile(x,.95)
    overall=(df.groupby('variant',sort=False)
             .agg(n=('weighted_loss','size'),loss_mean=('weighted_loss','mean'),loss_sd=('weighted_loss','std'),
                  loss_median=('weighted_loss','median'),p90=('weighted_loss',q90),p95=('weighted_loss',q95),
                  loss_per_node_mean=('loss_per_node','mean'),burned_fraction_mean=('burned_fraction','mean'),
                  containment_rate=('containment_rate','mean'),travel_mean=('travel_effort','mean'),runtime_mean=('runtime_s','mean'))
             .reset_index())
    overall.to_csv(outdir/'rrils_ablation_overall.csv',index=False)

    cond=(df.groupby(['grid','profile','variant'],sort=False)
          .agg(n=('weighted_loss','size'),loss_mean=('weighted_loss','mean'),loss_sd=('weighted_loss','std'),
               p90=('weighted_loss',q90),p95=('weighted_loss',q95),containment_rate=('containment_rate','mean'),
               runtime_mean=('runtime_s','mean'))
          .reset_index())
    cond.to_csv(outdir/'rrils_ablation_by_condition.csv',index=False)

    wide=df.pivot(index=['grid','profile','run'],columns='variant',values='weighted_loss').dropna()
    stat,p=friedmanchisquare(*[wide[v].values for v in VARIANTS])
    fried=pd.DataFrame([{'n_blocks':len(wide),'friedman_chi2':float(stat),'p_value':float(p)}])
    fried.to_csv(outdir/'rrils_ablation_friedman.csv',index=False)

    rankmat=np.vstack([rankdata(row,method='average') for row in wide[VARIANTS].to_numpy()])
    ranks=pd.DataFrame({'variant':VARIANTS,'average_rank':rankmat.mean(axis=0)}).sort_values('average_rank')
    ranks.to_csv(outdir/'rrils_ablation_average_ranks.csv',index=False)

    rng=np.random.default_rng(20260918)
    idx=rng.integers(0,len(wide),size=(boot_reps,len(wide)))
    pairs=[]; raw=[]
    for i,a in enumerate(VARIANTS):
        for b in VARIANTS[i+1:]:
            av=wide[a].values; bv=wide[b].values
            try:
                st,pv=wilcoxon(av,bv,alternative='two-sided',zero_method='wilcox',method=os.environ.get('WILDFIRE_WILCOXON_METHOD','auto'))
            except ValueError:
                st,pv=0.0,1.0
            lo,hi=boot_ci_diff(av,bv,idx)
            rec={'variant_a':a,'variant_b':b,'mean_a':float(av.mean()),'mean_b':float(bv.mean()),
                 'mean_a_minus_b':float((av-bv).mean()),'ci95_low':lo,'ci95_high':hi,
                 'wilcoxon_stat':float(st),'p_raw':float(pv),'rank_biserial_a_better':rank_biserial_a_better(av,bv),
                 'wins_a':int(np.sum(av<bv)),'ties':int(np.sum(av==bv)),'losses_a':int(np.sum(av>bv))}
            pairs.append(rec); raw.append(pv)
    adj=holm_adjust(raw)
    for rec,pa in zip(pairs,adj): rec['p_holm']=float(pa)
    pairdf=pd.DataFrame(pairs).sort_values(['p_holm','p_raw'])
    pairdf.to_csv(outdir/'rrils_ablation_pairwise_holm.csv',index=False)

    adjacent=[]
    for a,b,component in [
        ('ILS-base','ILS-R','Risk-guided construction and risk-ranked relocation'),
        ('ILS-R','ILS-RR','Resource-aware construction and resource-specific relocation'),
        ('ILS-RR','RR-ILS','Heterogeneous pair swap and fire-front perturbation')]:
        row=pairdf[((pairdf.variant_a==a)&(pairdf.variant_b==b))|((pairdf.variant_a==b)&(pairdf.variant_b==a))].iloc[0].to_dict()
        # Normalize direction to a -> b where positive improvement means lower mean for b.
        ma=float(wide[a].mean()); mb=float(wide[b].mean())
        improvement=(ma-mb)/ma*100 if ma!=0 else np.nan
        d=wide[b].values-wide[a].values
        brng=np.random.default_rng(20260918+len(adjacent))
        bidx=brng.integers(0,len(d),size=(boot_reps,len(d)))
        vals=d[bidx].mean(axis=1); dlo,dhi=np.quantile(vals,[.025,.975])
        try:
            st,praw=wilcoxon(wide[b].values,wide[a].values,alternative='two-sided',zero_method='wilcox',method=os.environ.get('WILDFIRE_WILCOXON_METHOD','auto'))
        except ValueError:
            st,praw=0.0,1.0
        adjacent.append({'from_variant':a,'to_variant':b,'added_component':component,
                         'mean_from':ma,'mean_to':mb,'relative_improvement_pct':improvement,
                         'mean_to_minus_from':float(d.mean()),'ci95_low':float(dlo),'ci95_high':float(dhi),
                         'p_raw':float(praw),'rank_biserial_to_better':rank_biserial_a_better(wide[b].values,wide[a].values),
                         'wins_to':int(np.sum(wide[b].values<wide[a].values)),'ties':int(np.sum(wide[b].values==wide[a].values)),
                         'losses_to':int(np.sum(wide[b].values>wide[a].values))})
    # Holm only across the three planned adjacent contrasts.
    adjp=holm_adjust([x['p_raw'] for x in adjacent])
    for x,pa in zip(adjacent,adjp): x['p_holm_adjacent']=float(pa)
    adjdf=pd.DataFrame(adjacent)
    adjdf.to_csv(outdir/'rrils_ablation_adjacent_components.csv',index=False)

    # Condition-wise adjacent improvements (descriptive; no inferential multiplicity claim here).
    rows=[]
    for (g,pr),sub in df.groupby(['grid','profile']):
        w=sub.pivot(index='run',columns='variant',values='weighted_loss').dropna()
        for a,b,component in [
            ('ILS-base','ILS-R','Risk'),('ILS-R','ILS-RR','Resource'),('ILS-RR','RR-ILS','Swap+front')]:
            ma=w[a].mean(); mb=w[b].mean();
            rows.append({'grid':g,'profile':pr,'from_variant':a,'to_variant':b,'component':component,
                         'mean_from':ma,'mean_to':mb,'relative_improvement_pct':(ma-mb)/ma*100 if ma else np.nan,
                         'wins_to':int(np.sum(w[b]<w[a])),'ties':int(np.sum(w[b]==w[a])),'losses_to':int(np.sum(w[b]>w[a]))})
    pd.DataFrame(rows).to_csv(outdir/'rrils_ablation_condition_component_effects.csv',index=False)

    return overall,cond,fried,ranks,pairdf,adjdf


def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--runs',type=int,default=30)
    ap.add_argument('--nfe',type=int,default=5000)
    ap.add_argument('--workers',type=int,default=max(1,min(4,(os.cpu_count() or 2)//2)))
    ap.add_argument('--outdir',default=str(HERE/'clean_ablation'))
    args=ap.parse_args()
    outdir=Path(args.outdir); outdir.mkdir(parents=True,exist_ok=True)

    tasks=[(g,p,r,args.nfe) for g in wf.GRIDS for p in ['Moderate','Severe','Extreme'] for r in range(args.runs)]
    t0=time.perf_counter(); rows=[]
    print(f'Clean ablation: {len(tasks)} paired scenario blocks x {len(VARIANTS)} variants = {len(tasks)*len(VARIANTS)} episodes',flush=True)
    print(f'Workers={args.workers}, NFE={args.nfe}',flush=True)
    if args.workers<=1:
        for k,t in enumerate(tasks,1):
            rows.extend(run_block(t))
            if k%10==0: print(f'completed {k}/{len(tasks)} blocks; elapsed {time.perf_counter()-t0:.1f}s',flush=True)
    else:
        ctx=mp.get_context('fork')
        with ctx.Pool(args.workers) as pool:
            for k,blockrows in enumerate(pool.imap_unordered(run_block,tasks,chunksize=1),1):
                rows.extend(blockrows)
                if k%10==0: print(f'completed {k}/{len(tasks)} blocks; elapsed {time.perf_counter()-t0:.1f}s',flush=True)

    df=pd.DataFrame(rows).sort_values(['grid','profile','run','variant']).reset_index(drop=True)
    raw=outdir/'rrils_clean_ablation_1440episodes.csv'; df.to_csv(raw,index=False)
    overall,cond,fried,ranks,pairdf,adjdf=analyze(df,outdir,boot_reps=10000)
    meta={
        'experiment':'Clean nested RR-ILS ablation across the full multi-scale paired design',
        'variants':VARIANTS,'grids':wf.GRIDS,'profiles':['Moderate','Severe','Extreme'],'runs_per_condition':args.runs,
        'episodes':int(len(df)),'NFE':args.nfe,'candidate_caps':wf.CANDIDATE_CAPS,'max_steps':wf.MAX_STEPS,
        'shared_search_seed':'All four variants use the RR-ILS search seed for the same grid/profile/run/epoch.',
        'common_components':['risk-informed candidate set','same one-step surrogate','same NFE','same operational greedy seed','14 starts','same relocation head/tail size','same perturbation-strength schedule'],
        'incremental_components':{
            'ILS-base':'generic random additional starts + generic randomized relocation ranking + generic perturbation',
            'ILS-R':'adds explicit risk-only multi-start and risk-ranked relocation; perturbation remains generic',
            'ILS-RR':'adds POWER/SPEED/travel-aware construction and resource-specific candidate ranking; no pair swap; perturbation remains generic',
            'RR-ILS':'adds heterogeneous pair-swap intensification and high-risk fire-front perturbation; exact final implementation'
        },
        'excluded_components':['dynamic warm start','adaptive operator selection','risk destroy-repair'],
        'bootstrap_reps':10000,'elapsed_s':time.perf_counter()-t0,
        'note':'This is an internal nested ablation. ILS-base is deliberately a shared-control-flow ablation baseline and is distinct from the external ILS-adapted comparator in the main eight-method benchmark.'
    }
    with open(outdir/'rrils_clean_ablation_metadata.json','w') as f: json.dump(meta,f,indent=2)
    print('\nOVERALL\n',overall.to_string(index=False),flush=True)
    print('\nFRIEDMAN\n',fried.to_string(index=False),flush=True)
    print('\nRANKS\n',ranks.to_string(index=False),flush=True)
    print('\nADJACENT COMPONENTS\n',adjdf.to_string(index=False),flush=True)
    print('\nALL PAIRS\n',pairdf.to_string(index=False),flush=True)
    print(f'\nSaved to {outdir}',flush=True)

if __name__=='__main__':
    main()
