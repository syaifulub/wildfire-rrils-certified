from __future__ import annotations
import os, math, time, json, importlib.util, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix, csr_matrix

ROOT=Path(os.environ.get('WILDFIRE_MASTER_ROOT', str(Path.cwd()/'wildfire_master_outputs')))
OUT=ROOT/'exact_h1_rrils'
OUT.mkdir(parents=True,exist_ok=True)

spec=importlib.util.spec_from_file_location('wildfire_multiscale_rrils_final', ROOT/'wildfire_multiscale_rrils_final.py')
wf=importlib.util.module_from_spec(spec); sys.modules['wildfire_multiscale_rrils_final']=wf; spec.loader.exec_module(wf)

GRID=15
CAP=wf.CANDIDATE_CAPS[GRID]
SNAPSHOT_EPOCH=2
PROFILES=['Moderate','Severe','Extreme']
RUNS=range(int(os.environ.get('WILDFIRE_EXACT_RUNS','5')))
NFE=int(os.environ.get('WILDFIRE_EXACT_NFE','5000'))
REPS=int(os.environ.get('WILDFIRE_EXACT_REPS','30'))


def advance_no_suppression(sc, epochs:int):
    """Advance the same stochastic fire model without suppression for `epochs` transitions.
    Resources remain at their initial locations; state generation is optimizer-independent.
    """
    g=sc['grid']
    active=sc['active'].copy(); burned=sc['burned'].copy(); age=np.zeros((g,g),np.int64)
    for t in range(epochs):
        if active.sum()==0: break
        contained=set()
        # u=0 under no suppression; background containment probability remains as in simulator
        for y,x in zip(*np.where(active==1)):
            y=int(y); x=int(x)
            cp=max(0.0,min(.96,.025-.06*(sc['sev']-1.0)))
            if sc['contain_u'][t,y,x] < cp:
                contained.add((y,x))
        newfires=[]
        for y,x in zip(*np.where(active==1)):
            y=int(y); x=int(x)
            if (y,x) in contained: continue
            for k,(dy,dx) in enumerate(wf.DIRS):
                ny=y+int(dy); nx=x+int(dx)
                if not (0<=ny<g and 0<=nx<g) or burned[ny,nx]==1:
                    continue
                if sc['spread_u'][t,y,x,k] < sc['sp'][y,x,k]:
                    newfires.append((ny,nx))
        nxt=active.copy()
        for c in contained: nxt[c]=0
        for y,x in zip(*np.where(active==1)):
            y=int(y); x=int(x)
            if (y,x) in contained: continue
            age[y,x]+=1
            if age[y,x]>=3:
                pb=min(.18+.08*(age[y,x]-3),.5)
                if sc['burnout_u'][t,y,x] < pb:
                    nxt[y,x]=0
        for c in newfires:
            burned[c]=1; nxt[c]=1; age[c]=0
        active=nxt
    return active, sc['locs'].copy()


def fire_cell_cost(sc,y,x,supp):
    cp=.03+.72*supp-.06*(sc['sev']-1.0)
    cp=min(.95,max(0.0,cp))
    residual=1.0-cp
    c=.55*sc['value'][y,x]*residual
    damp=math.exp(-2.8*supp)
    g=sc['grid']
    for k,(dy,dx) in enumerate(wf.DIRS):
        ny=y+int(dy); nx=x+int(dx)
        if 0<=ny<g and 0<=nx<g:
            c += .35*sc['sp'][y,x,k]*damp*sc['value'][ny,nx]
    return float(c)


def exact_h1_set_partition(sc,active,locs,cap=CAP,time_limit=120.0):
    """Exact H=1 surrogate solver via set-partitioning MILP.

    For each candidate cell q and each feasible subset S of the six resources,
    one binary y[q,S] selects exactly which resources are colocated at q.
    Cell fire cost is precomputed for total suppression sum_{r in S} q_r;
    travel is additive. Each candidate selects one subset (possibly empty), and
    every resource appears in exactly one selected subset.
    """
    cy,cx=wf.top_candidates(active,sc['risk'],cap)
    coords=[(int(y),int(x)) for y,x in zip(cy,cx)]
    n=len(coords)
    if n==0:
        return dict(obj=0.0,success=True,mip_gap=0.0,runtime_s=0.0,assignment=[],n_candidates=0,n_vars=0,crosscheck=0.0)
    candset=set(coords); g=sc['grid']
    const=0.0
    # Active cells excluded by TopK cannot receive suppression and contribute a constant.
    for y,x in zip(*np.where(active==1)):
        y=int(y); x=int(x)
        if (y,x) not in candset:
            const += fire_cell_cost(sc,y,x,0.0)

    var_meta=[]; costs=[]
    for q,(y,x) in enumerate(coords):
        for mask in range(1<<wf.R):
            feasible=True
            for r in range(wf.R):
                if ((mask>>r)&1) and wf.ENGINE[r]==1 and sc['slope'][y,x]>.80:
                    feasible=False; break
            if not feasible: continue
            supp=sum(float(wf.POWER[r]) for r in range(wf.R) if (mask>>r)&1)
            cost=fire_cell_cost(sc,y,x,supp)
            for r in range(wf.R):
                if (mask>>r)&1:
                    dd=math.hypot(int(locs[r,0])-y,int(locs[r,1])-x)
                    cost += .012*dd/float(wf.SPEED[r])
            var_meta.append((q,mask)); costs.append(cost)

    nv=len(var_meta); m=n+wf.R
    A=lil_matrix((m,nv),dtype=float)
    lo=np.ones(m); hi=np.ones(m)
    for j,(q,mask) in enumerate(var_meta):
        A[q,j]=1.0
        for r in range(wf.R):
            if (mask>>r)&1: A[n+r,j]=1.0
    t0=time.perf_counter()
    res=milp(np.asarray(costs),integrality=np.ones(nv,dtype=int),
             bounds=Bounds(np.zeros(nv),np.ones(nv)),
             constraints=LinearConstraint(csr_matrix(A),lo,hi),
             options={'time_limit':float(time_limit),'mip_rel_gap':0.0})
    runtime=time.perf_counter()-t0
    if res.x is None or res.fun is None:
        return dict(obj=np.nan,success=False,mip_gap=np.nan,runtime_s=runtime,assignment=[],n_candidates=n,n_vars=nv,crosscheck=np.nan,status=str(res.message))
    assignment=[None]*wf.R
    for j,val in enumerate(res.x):
        if val>.5:
            q,mask=var_meta[j]
            for r in range(wf.R):
                if (mask>>r)&1: assignment[r]=coords[q]
    # Every resource must be assigned exactly once.
    assert all(a is not None for a in assignment)
    vec=wf.vector_from_assignment(sc,active,assignment,cap)
    f=wf.make_fun(sc,active,locs,1,cap)
    cross=float(f(vec))
    obj=const+float(res.fun)
    if abs(cross-obj)>1e-7:
        raise RuntimeError(f'Exact solver cross-check failed: MILP {obj} vs rh_obj {cross}')
    return dict(obj=obj,success=bool(res.success),mip_gap=float(getattr(res,'mip_gap',np.nan)),runtime_s=runtime,
                assignment=assignment,n_candidates=n,n_vars=nv,crosscheck=cross,status=str(res.message))


def rr_seed(profile,run,rep):
    base=wf.search_seed(GRID,profile,run,SNAPSHOT_EPOCH,'RR-ILS')
    return int((base + rep*104729 + 7919) % (2**32-1))

rows=[]; states=[]
start=time.perf_counter()
for profile in PROFILES:
    for run in RUNS:
        sc=wf.build_scenario(GRID,profile,run,wf.MAX_STEPS[GRID])
        active,locs=advance_no_suppression(sc,SNAPSHOT_EPOCH)
        if active.sum()==0:
            raise RuntimeError(f'Empty selected state {profile} run {run}')
        ex=exact_h1_set_partition(sc,active,locs,CAP)
        if not ex['success'] or not np.isfinite(ex['obj']):
            raise RuntimeError(f'Exact solve failed {profile} run {run}: {ex}')
        fun=wf.make_fun(sc,active,locs,1,CAP)
        objs=[]
        for rep in range(REPS):
            seed=rr_seed(profile,run,rep)
            tic=time.perf_counter()
            x=wf.rr_ils(fun,sc,active,locs,CAP,seed,nfe=NFE)
            rt=time.perf_counter()-tic
            obj=float(fun(x)); gap=100.0*(obj-ex['obj'])/ex['obj']
            # eliminate negligible negative numerical noise
            if abs(gap)<1e-10: gap=0.0
            rows.append(dict(profile=profile,run=run,snapshot_epoch=SNAPSHOT_EPOCH,active_cells=int(active.sum()),
                             candidates=ex['n_candidates'],rep=rep,seed=seed,exact_obj=ex['obj'],rrils_obj=obj,
                             gap_pct=gap,exact_solver_runtime_s=ex['runtime_s'],rrils_runtime_s=rt,
                             exact_mip_gap=ex['mip_gap']))
            objs.append(obj)
        gaps=100*(np.asarray(objs)-ex['obj'])/ex['obj']; gaps[np.abs(gaps)<1e-10]=0
        states.append(dict(profile=profile,run=run,snapshot_epoch=SNAPSHOT_EPOCH,active_cells=int(active.sum()),
                           candidates=ex['n_candidates'],exact_obj=ex['obj'],exact_solver_runtime_s=ex['runtime_s'],
                           exact_mip_gap=ex['mip_gap'],rrils_best_obj=float(np.min(objs)),rrils_mean_obj=float(np.mean(objs)),
                           best_gap_pct=float(np.min(gaps)),mean_gap_pct=float(np.mean(gaps)),median_gap_pct=float(np.median(gaps)),
                           max_gap_pct=float(np.max(gaps)),exact_hits=int(np.sum(gaps<=1e-8)),reps=REPS))
        print(profile,run,'active',int(active.sum()),'exact',ex['obj'],'bestgap',float(np.min(gaps)),'meangap',float(np.mean(gaps)),'hits',int(np.sum(gaps<=1e-8)),flush=True)

raw=pd.DataFrame(rows)
state=pd.DataFrame(states)
raw.to_csv(OUT/'rrils_exact_h1_450runs.csv',index=False)
state.to_csv(OUT/'rrils_exact_h1_15states.csv',index=False)

# One canonical run/state: rep 0, useful for a table comparable to a single heuristic realization.
canon=raw[raw.rep==0].copy()
canon.to_csv(OUT/'rrils_exact_h1_canonical_15runs.csv',index=False)

summary=pd.DataFrame([{
    'states':len(state),'rrils_reps_per_state':REPS,'total_rrils_runs':len(raw),
    'mean_best_gap_pct':state.best_gap_pct.mean(),'median_best_gap_pct':state.best_gap_pct.median(),
    'max_best_gap_pct':state.best_gap_pct.max(),'states_with_best_exact_hit':int((state.exact_hits>0).sum()),
    'mean_run_gap_pct':raw.gap_pct.mean(),'median_run_gap_pct':raw.gap_pct.median(),'p90_run_gap_pct':raw.gap_pct.quantile(.90),
    'max_run_gap_pct':raw.gap_pct.max(),'exact_run_hits':int((raw.gap_pct<=1e-8).sum()),
    'exact_run_hit_rate':float((raw.gap_pct<=1e-8).mean()),
    'canonical_mean_gap_pct':canon.gap_pct.mean(),'canonical_median_gap_pct':canon.gap_pct.median(),
    'canonical_max_gap_pct':canon.gap_pct.max(),'canonical_exact_hits':int((canon.gap_pct<=1e-8).sum()),
    'mean_exact_solver_runtime_s':state.exact_solver_runtime_s.mean(),'mean_rrils_runtime_s':raw.rrils_runtime_s.mean(),
}])
summary.to_csv(OUT/'rrils_exact_h1_summary.csv',index=False)

byprof=(raw.groupby('profile',sort=False).agg(states=('run','nunique'),runs=('gap_pct','size'),mean_gap_pct=('gap_pct','mean'),
        median_gap_pct=('gap_pct','median'),p90_gap_pct=('gap_pct',lambda x:np.quantile(x,.9)),max_gap_pct=('gap_pct','max'),
        exact_hits=('gap_pct',lambda x:int(np.sum(np.asarray(x)<=1e-8))),mean_runtime_s=('rrils_runtime_s','mean')).reset_index())
byprof.to_csv(OUT/'rrils_exact_h1_by_profile.csv',index=False)

meta={
 'experiment':'Exact one-step optimality-gap validation for final RR-ILS',
 'grid':GRID,'candidate_cap':CAP,'profiles':PROFILES,'scenario_runs':[0,1,2,3,4],
 'snapshot_generation':'Two stochastic fire transitions with no suppression; resources remain at initial base. This creates optimizer-independent developed fire-front states.',
 'snapshot_epoch':SNAPSHOT_EPOCH,'states':15,'rrils_repetitions_per_state':REPS,'NFE_per_RRILS_run':NFE,
 'exact_formulation':'Set-partitioning MILP over candidate-cell/resource-subset combinations; 2^6 subsets per candidate before terrain-feasibility filtering.',
 'exact_backend':'scipy.optimize.milp (HiGHS)','exact_mip_rel_gap':0.0,
 'objective':'Final H=1 surrogate used in wildfire_multiscale_rrils_final.py',
 'elapsed_wall_s':time.perf_counter()-start
}
with open(OUT/'rrils_exact_h1_metadata.json','w') as f: json.dump(meta,f,indent=2)
with open(OUT/'README_EXACT_H1_RRILS.txt','w') as f:
    f.write('Exact H=1 RR-ILS validation\n\n')
    f.write(json.dumps(meta,indent=2))
    f.write('\n\nSUMMARY\n'+summary.to_string(index=False)+'\n')

print('\nSUMMARY\n',summary.to_string(index=False))
print('\nBY PROFILE\n',byprof.to_string(index=False))
print('elapsed',time.perf_counter()-start)
