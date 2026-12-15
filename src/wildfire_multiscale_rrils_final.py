from __future__ import annotations

import os
os.environ.setdefault('NUMBA_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')

import math
import time
import json
from dataclasses import dataclass
from pathlib import Path
from itertools import combinations
import multiprocessing as mp

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, rankdata
try:
    from numba import njit
except Exception:
    def njit(*args, **kwargs):
        def deco(fn): return fn
        return deco

# ------------------------------
# Global experimental constants
# ------------------------------
R = 6
DIRS = np.array([[-1,-1],[-1,0],[-1,1],[0,-1],[0,1],[1,-1],[1,0],[1,1]], dtype=np.int64)
ENGINE = np.array([0,0,0,1,1,0], dtype=np.int64)
POWER = np.array([.20,.20,.20,.30,.30,.46], dtype=np.float64)
SPEED = np.array([1.0,1.0,1.0,1.8,1.8,4.5], dtype=np.float64)
PROFILES = {
    'Moderate': {'severity':0.92,'wind':0.78,'ignitions':3,'seed_base':310000},
    'Severe':   {'severity':1.10,'wind':1.08,'ignitions':4,'seed_base':410000},
    'Extreme':  {'severity':1.25,'wind':1.35,'ignitions':5,'seed_base':510000},
}
GRIDS = [10,15,20,30]
CANDIDATE_CAPS = {10:20,15:30,20:45,30:70}
MAX_STEPS = {10:6,15:7,20:8,30:10}
METHODS = ['Greedy','ILS-adapted','RR-ILS','FPSO-inspired','PSO','GWO','DE','RH-PSO']
ALG_OFFSET = {
    'ILS-adapted':37, 'RR-ILS':211, 'FPSO-inspired':74,
    'PSO':101, 'GWO':131, 'DE':163, 'RH-PSO':197,
}

# A new, explicit and fully reproducible scenario seed function.
# It intentionally includes grid size so all scale/profile/run blocks are unique.
def scenario_seed(grid:int, profile:str, run_id:int) -> int:
    return int(PROFILES[profile]['seed_base'] * 1009 + grid * 100003 + run_id * 1009 + 20260918) % (2**32-1)

def search_seed(grid:int, profile:str, run_id:int, t:int, alg:str) -> int:
    ss = scenario_seed(grid, profile, run_id)
    return int(ss * 31 + t * 1009 + ALG_OFFSET[alg] * 10007 + 17) % (2**32-1)

@njit(cache=True)
def top_candidates(active, risk, maxc):
    G = active.shape[0]
    ys=np.empty(G*G,np.int64)
    xs=np.empty(G*G,np.int64)
    vals=np.empty(G*G,np.float64)
    n=0
    for y in range(G):
        for x in range(G):
            if active[y,x]==1:
                ys[n]=y; xs[n]=x; vals[n]=risk[y,x]; n+=1
    if n==0:
        return ys[:0], xs[:0]
    idx=np.argsort(vals[:n])[::-1]
    m=min(maxc,n)
    oy=np.empty(m,np.int64); ox=np.empty(m,np.int64)
    for i in range(m):
        oy[i]=ys[idx[i]]; ox[i]=xs[idx[i]]
    return oy,ox

@njit(cache=True)
def rh_obj(x,H,cap,active0,locs0,value,slope,sp,risk,sev):
    G=active0.shape[0]
    schedule=x.reshape((H,R))
    active=active0.copy()
    locs=locs0.copy()
    total=0.0
    disc=1.0
    for h in range(H):
        cy,cx=top_candidates(active,risk,cap)
        n=len(cy)
        if n==0:
            break
        supp=np.zeros((G,G),np.float64)
        travel=0.0
        for r in range(R):
            j=int(schedule[h,r]*n)
            if j>=n: j=n-1
            yy=cy[j]; xx=cx[j]
            if ENGINE[r]==1 and slope[yy,xx]>.80:
                best=-1; bd=1e18
                for q in range(n):
                    yq=cy[q]; xq=cx[q]
                    if slope[yq,xq]<=.80:
                        dy=locs[r,0]-yq; dx=locs[r,1]-xq
                        dd=(dy*dy+dx*dx)**0.5
                        if dd<bd:
                            bd=dd; best=q
                if best>=0:
                    yy=cy[best]; xx=cx[best]
            dy=locs[r,0]-yy; dx=locs[r,1]-xx
            dd=(dy*dy+dx*dx)**0.5
            travel += dd/SPEED[r]
            locs[r,0]=yy; locs[r,1]=xx
            supp[yy,xx]+=POWER[r]

        nxt=np.zeros((G,G),np.uint8)
        neigh=np.zeros((G,G),np.float64)
        for y in range(G):
            for x0 in range(G):
                if active[y,x0]==0:
                    continue
                s=supp[y,x0]
                cp=.03+.72*s-.06*(sev-1.0)
                if cp<0: cp=0
                if cp>.95: cp=.95
                residual=1.0-cp
                total += disc*.55*value[y,x0]*residual
                if residual>.34:
                    nxt[y,x0]=1
                damp=math.exp(-2.8*s)
                for k in range(8):
                    dy=DIRS[k,0]; dx=DIRS[k,1]
                    ny=y+dy; nx=x0+dx
                    if ny<0 or ny>=G or nx<0 or nx>=G:
                        continue
                    p=sp[y,x0,k]*damp
                    total += disc*.35*p*value[ny,nx]
                    if p>.24 and p>neigh[ny,nx]:
                        neigh[ny,nx]=p
        for y in range(G):
            for x0 in range(G):
                if neigh[y,x0]>.30:
                    nxt[y,x0]=1
        total += disc*.012*travel
        active=nxt
        disc*=.72
    return total


def n_ignitions(grid, profile):
    return max(1, int(round(PROFILES[profile]['ignitions'] * grid / 15.0)))


def build_scenario(grid:int, profile:str, run_id:int, max_steps:int):
    cfg=PROFILES[profile]
    rng=np.random.default_rng(scenario_seed(grid,profile,run_id))
    fuel=rng.uniform(.25,1,(grid,grid))
    slope=rng.uniform(0,1,(grid,grid))
    yy,xx=np.mgrid[0:grid,0:grid]
    value=.65+.55*rng.random((grid,grid))

    # Scale the original 15x15 spatial value pattern continuously.
    scale=(grid-1)/14.0
    shift=(run_id%3)-1
    hotspots=[
        (4.0*scale, (11.0+shift)*scale, 1.55),
        ((11.0-shift)*scale, 4.0*scale, 1.40),
        (7.0*scale, 7.0*scale, 1.05),
    ]
    sigma=max(0.75,2.2*scale)
    for cy,cx,amp in hotspots:
        value += amp*np.exp(-((yy-cy)**2+(xx-cx)**2)/(2*sigma**2))

    sev=cfg['severity']*float(rng.uniform(.96,1.04))
    ws=cfg['wind']*float(rng.uniform(.92,1.08))
    wa=float(rng.uniform(0,2*np.pi))

    ign=set()
    ni=n_ignitions(grid,profile)
    margin=max(1,int(round(2.0*grid/15.0)))
    if 2*margin>=grid:
        margin=1
    while len(ign)<ni:
        ign.add((int(rng.integers(margin,grid-margin)), int(rng.integers(margin,grid-margin))))
    active=np.zeros((grid,grid),np.uint8)
    burned=np.zeros((grid,grid),np.uint8)
    for c in ign:
        active[c]=1; burned[c]=1

    locs=np.zeros((R,2),np.int64)
    locs[:,0]=grid-1; locs[:,1]=grid//2

    sp=np.zeros((grid,grid,8),np.float64)
    for y in range(grid):
        for x in range(grid):
            for k,(dy,dx) in enumerate(DIRS):
                ny,nx=y+int(dy),x+int(dx)
                if 0<=ny<grid and 0<=nx<grid:
                    align=max(0.0,math.cos(math.atan2(int(dy),int(dx))-wa))
                    p=.02+.12*fuel[y,x]+.09*fuel[ny,nx]+.10*ws*align
                    p+=.04*max(0.0,slope[ny,nx]-slope[y,x])
                    sp[y,x,k]=min(.74,max(.01,p*sev))

    risk=value.copy()
    for y in range(grid):
        for x in range(grid):
            for k,(dy,dx) in enumerate(DIRS):
                ny,nx=y+int(dy),x+int(dx)
                if 0<=ny<grid and 0<=nx<grid:
                    risk[y,x]+=sp[y,x,k]*value[ny,nx]

    return dict(
        grid=grid, profile=profile, run_id=run_id, value=value, slope=slope, sp=sp,
        risk=risk, sev=sev, active=active, burned=burned, locs=locs,
        spread_u=rng.random((max_steps,grid,grid,8)),
        contain_u=rng.random((max_steps,grid,grid)),
        burnout_u=rng.random((max_steps,grid,grid)),
        ignitions=tuple(sorted(ign)), n_ignitions=ni,
    )


def decode_first(sc,x,H,active,locs,cap):
    cy,cx=top_candidates(active,sc['risk'],cap)
    n=len(cy)
    if n==0: return []
    z=np.asarray(x).reshape(H,R)[0]
    out=[]
    for r in range(R):
        j=min(n-1,int(z[r]*n))
        yy,xx=int(cy[j]),int(cx[j])
        if ENGINE[r]==1 and sc['slope'][yy,xx]>.80:
            best=None; bd=1e18
            for q in range(n):
                yq,xq=int(cy[q]),int(cx[q])
                if sc['slope'][yq,xq]<=.80:
                    dd=math.hypot(int(locs[r,0])-yq,int(locs[r,1])-xq)
                    if dd<bd:
                        bd=dd; best=(yq,xq)
            if best is not None: yy,xx=best
        out.append((yy,xx))
    return out


def make_fun(sc,active,locs,H,cap):
    return lambda x: rh_obj(np.asarray(x,dtype=np.float64),H,cap,active,locs,
                            sc['value'],sc['slope'],sc['sp'],sc['risk'],sc['sev'])

# ------------------------------
# Generic optimization baselines
# ------------------------------
def pso(fun,D,seed,pop=30,nfe=5000):
    rng=np.random.default_rng(seed)
    X=rng.random((pop,D)); V=np.zeros((pop,D))
    fv=np.array([fun(x) for x in X]); used=pop
    pb=X.copy(); pf=fv.copy(); j=int(np.argmin(pf)); gb=pb[j].copy(); gf=float(pf[j])
    while used<nfe:
        frac=used/nfe; w=.90-.50*frac
        V=w*V+2*rng.random((pop,D))*(pb-X)+2*rng.random((pop,D))*(gb-X)
        X=np.clip(X+np.clip(V,-.25,.25),0,.999999)
        b=min(pop,nfe-used)
        vals=np.array([fun(X[i]) for i in range(b)]); used+=b
        for i in range(b):
            if vals[i]<pf[i]: pf[i]=vals[i]; pb[i]=X[i].copy()
        j=int(np.argmin(pf))
        if pf[j]<gf: gf=float(pf[j]); gb=pb[j].copy()
    return gb


def gwo(fun,D,seed,pop=30,nfe=5000):
    rng=np.random.default_rng(seed)
    X=rng.random((pop,D)); used=0; bx=X[0].copy(); bf=np.inf
    while used<nfe:
        b=min(pop,nfe-used)
        vals=np.array([fun(X[i]) for i in range(b)]); used+=b
        j=int(np.argmin(vals))
        if vals[j]<bf: bf=float(vals[j]); bx=X[j].copy()
        if b<pop: break
        o=np.argsort(vals); leaders=[X[o[k]].copy() for k in range(3)]
        a=2*(1-used/nfe); Xn=np.empty_like(X)
        for i in range(pop):
            pts=[]
            for L in leaders:
                A=2*a*rng.random(D)-a; C=2*rng.random(D)
                pts.append(L-A*np.abs(C*L-X[i]))
            Xn[i]=np.clip(np.mean(pts,axis=0),0,.999999)
        X=Xn
    return bx


def de(fun,D,seed,pop=30,nfe=5000):
    rng=np.random.default_rng(seed)
    X=rng.random((pop,D)); fv=np.array([fun(x) for x in X]); used=pop
    while used<nfe:
        for i in range(pop):
            if used>=nfe: break
            pool=[j for j in range(pop) if j!=i]
            a,b,c=rng.choice(pool,3,replace=False)
            mut=np.clip(X[a]+.65*(X[b]-X[c]),0,.999999)
            mask=rng.random(D)<.9; mask[int(rng.integers(D))]=True
            tr=np.where(mask,mut,X[i]); ft=float(fun(tr)); used+=1
            if ft<fv[i]: X[i]=tr; fv[i]=ft
    return X[int(np.argmin(fv))].copy()


def greedy_assignment(sc,active,locs,cap):
    cy,cx=top_candidates(active,sc['risk'],cap); n=len(cy)
    if n==0: return []
    chosen=[]; used=set()
    for r in range(R):
        best=None; bestscore=-1e99
        for q in range(n):
            c=(int(cy[q]),int(cx[q]))
            if ENGINE[r]==1 and sc['slope'][c]>.80: continue
            travel=math.hypot(int(locs[r,0])-c[0],int(locs[r,1])-c[1])/SPEED[r]
            score=sc['risk'][c]-.08*travel-(.18 if c in used else 0.0)
            if score>bestscore: bestscore=score; best=c
        if best is None: best=(int(cy[0]),int(cx[0]))
        chosen.append(best); used.add(best)
    return chosen


def vector_from_assignment(sc,active,assignment,cap):
    cy,cx=top_candidates(active,sc['risk'],cap); n=len(cy); out=np.zeros(R)
    if n==0: return out
    for r,c in enumerate(assignment):
        j=0
        for q in range(n):
            if int(cy[q])==c[0] and int(cx[q])==c[1]: j=q; break
        out[r]=(j+.5)/n
    return np.clip(out,0,.999999)


def ils_adapted(fun,sc,active,locs,cap,seed,nfe=5000):
    rng=np.random.default_rng(seed); evals=0
    best=vector_from_assignment(sc,active,greedy_assignment(sc,active,locs,cap),cap)
    bestf=float(fun(best)); evals+=1
    cy,cx=top_candidates(active,sc['risk'],cap); nc=max(1,len(cy))
    for _ in range(min(20,nfe-evals)):
        x=best.copy()
        for r in range(R):
            q=int(rng.integers(0,min(nc,6))); x[r]=(q+rng.random())/nc
        f=float(fun(x)); evals+=1
        if f<bestf: best,bestf=x.copy(),f
    current=best.copy(); currentf=bestf; no_improve=0
    while evals<nfe:
        improved=False; cand_best=current.copy(); cand_f=currentf
        for r in rng.permutation(R):
            qs=list(range(min(nc,8)))
            if nc>8: qs += list(rng.choice(np.arange(8,nc),size=min(4,nc-8),replace=False))
            rng.shuffle(qs)
            for q in qs:
                if evals>=nfe: break
                y=current.copy(); y[r]=(int(q)+.5)/nc
                fy=float(fun(y)); evals+=1
                if fy<cand_f: cand_best,cand_f=y.copy(),fy; improved=True
            if evals>=nfe: break
        if improved:
            current,currentf=cand_best,cand_f
            if currentf<bestf: best,bestf=current.copy(),currentf
            no_improve=0
        else:
            no_improve+=1; current=best.copy(); k=2 if no_improve<4 else 3
            for r in rng.choice(R,size=min(k,R),replace=False):
                q=int(rng.integers(nc)); current[r]=(q+rng.random())/nc
            if evals<nfe: currentf=float(fun(current)); evals+=1
            else: currentf=bestf
    return best


def fpso_inspired(fun,sc,active,locs,cap,seed,pop=30,nfe=5000):
    rng=np.random.default_rng(seed)
    X=rng.random((pop,R)); V=np.zeros((pop,R))
    cy,cx=top_candidates(active,sc['risk'],cap); nc=max(1,len(cy))
    gvec=vector_from_assignment(sc,active,greedy_assignment(sc,active,locs,cap),cap)
    for i in range(pop//2): X[i]=np.clip(gvec+rng.normal(0,.06,R),0,.999999)
    fv=np.array([fun(x) for x in X]); used=pop
    pb=X.copy(); pf=fv.copy(); j=int(np.argmin(pf)); gb=pb[j].copy(); gf=float(pf[j]); gen=0
    while used<nfe:
        gen+=1; frac=used/nfe; w=.88-.48*frac
        V=w*V+1.8*rng.random((pop,R))*(pb-X)+2.1*rng.random((pop,R))*(gb-X)
        X=np.clip(X+np.clip(V,-.22,.22),0,.999999)
        if gen%12==0 and nc>0:
            worst=np.argsort(pf)[-max(1,pop//6):]
            for i in worst:
                z=gb.copy()
                for r in range(R):
                    if rng.random()<.45:
                        q=int(rng.integers(0,min(nc,8))); z[r]=(q+rng.random())/nc
                X[i]=np.clip(z,0,.999999)
        b=min(pop,nfe-used); vals=np.array([fun(X[i]) for i in range(b)]); used+=b
        for i in range(b):
            if vals[i]<pf[i]: pf[i]=vals[i]; pb[i]=X[i].copy()
        j=int(np.argmin(pf))
        if pf[j]<gf: gf=float(pf[j]); gb=pb[j].copy()
    return gb

# ------------------------------
# RR-ILS final
# ------------------------------
def candidate_data(sc,active,locs,cap):
    cy,cx=top_candidates(active,sc['risk'],cap)
    coords=[(int(y),int(x)) for y,x in zip(cy,cx)]; n=len(coords)
    scores=np.full((R,max(1,n)),-1e18,dtype=float)
    if n==0: return coords,scores
    for r in range(R):
        for q,(y,x) in enumerate(coords):
            if ENGINE[r]==1 and sc['slope'][y,x]>.80: continue
            travel_t=math.hypot(int(locs[r,0])-y,int(locs[r,1])-x)/SPEED[r]
            scores[r,q]=sc['risk'][y,x]*(0.80+1.35*POWER[r])-0.085*travel_t
    return coords,scores


def indices_to_vector(idx,n):
    if n<=0:return np.zeros(R)
    return np.clip((np.asarray(idx,dtype=float)+.5)/n,0,.999999)

def vector_to_indices(x,n):
    if n<=0:return np.zeros(R,dtype=int)
    return np.minimum(n-1,(np.asarray(x)*n).astype(int))

def feasible_best(scores,r,banned=None,topk=None):
    vals=scores[r].copy()
    if banned:
        for q in banned:
            if 0<=q<len(vals): vals[q]-=.18*max(1.0,abs(vals[q]))
    order=np.argsort(vals)[::-1]
    order=[int(q) for q in order if np.isfinite(vals[q]) and vals[q]>-1e17]
    if topk is not None: order=order[:topk]
    return order

def risk_resource_initial(sc,active,locs,cap,rng,diversify=0.0):
    coords,scores=candidate_data(sc,active,locs,cap); n=len(coords)
    if n==0:return np.zeros(R)
    idx=np.zeros(R,dtype=int); used=[]; order_r=np.argsort(-(POWER*SPEED))
    for r in order_r:
        choices=feasible_best(scores,int(r),banned=used,topk=min(8,n))
        if not choices: choices=list(range(n))
        if diversify>0 and len(choices)>1 and rng.random()<diversify:
            weights=np.arange(len(choices),0,-1,dtype=float); weights/=weights.sum(); q=int(rng.choice(choices,p=weights))
        else:q=int(choices[0])
        idx[r]=q; used.append(q)
    return indices_to_vector(idx,n)

def rr_ils(fun,sc,active,locs,cap,seed,nfe=5000):
    rng=np.random.default_rng(seed); coords,scores=candidate_data(sc,active,locs,cap); n=len(coords)
    if n==0:return np.zeros(R)
    evals=0
    def evaluate(x):
        nonlocal evals
        if evals>=nfe:return np.inf
        v=float(fun(x)); evals+=1; return v

    starts=[vector_from_assignment(sc,active,greedy_assignment(sc,active,locs,cap),cap)]
    starts.append(risk_resource_initial(sc,active,locs,cap,rng,diversify=0.0))
    for _ in range(12): starts.append(risk_resource_initial(sc,active,locs,cap,rng,diversify=.65))
    best=None; bestf=np.inf
    for x in starts:
        if evals>=nfe:break
        f=evaluate(x)
        if f<bestf:best,bestf=x.copy(),f
    current,currentf=best.copy(),bestf
    ranked=[]
    for r in range(R):
        rr=feasible_best(scores,r,topk=n)
        if not rr:rr=[0]
        ranked.append(rr)
    stagnation=0; perturb_strength=2
    while evals<nfe:
        improved=False; cand_best,cand_f=current.copy(),currentf; cidx=vector_to_indices(current,n)
        for r in rng.permutation(R):
            if evals>=nfe:break
            rr=ranked[r]; head=rr[:min(12,len(rr))]; tail=rr[min(12,len(rr)):]; qs=list(head)
            if tail:
                take=min(4,len(tail)); qs += [int(q) for q in rng.choice(tail,size=take,replace=False)]
            if int(cidx[r]) not in qs:qs.append(int(cidx[r]))
            for q in qs:
                if evals>=nfe:break
                if q==cidx[r]:continue
                yidx=cidx.copy(); yidx[r]=int(q); y=indices_to_vector(yidx,n); fy=evaluate(y)
                if fy<cand_f-1e-12:cand_best,cand_f=y.copy(),fy; improved=True
        if improved:
            current,currentf=cand_best,cand_f
            if currentf<bestf:best,bestf=current.copy(),currentf
            stagnation=0; perturb_strength=2; continue

        cidx=vector_to_indices(current,n); swap_best,swap_f=current.copy(),currentf
        pairs=[(a,b) for a in range(R) for b in range(a+1,R)]
        pairs.sort(key=lambda ab: abs(POWER[ab[0]]-POWER[ab[1]])+.1*abs(SPEED[ab[0]]-SPEED[ab[1]]),reverse=True)
        for r1,r2 in pairs:
            if evals>=nfe:break
            q1,q2=int(cidx[r1]),int(cidx[r2])
            if q1==q2:continue
            if scores[r1,q2]<=-1e17 or scores[r2,q1]<=-1e17:continue
            yidx=cidx.copy(); yidx[r1],yidx[r2]=q2,q1; y=indices_to_vector(yidx,n); fy=evaluate(y)
            if fy<swap_f-1e-12:swap_best,swap_f=y.copy(),fy
        if swap_f<currentf-1e-12:
            current,currentf=swap_best,swap_f
            if currentf<bestf:best,bestf=current.copy(),currentf
            stagnation=0; perturb_strength=2; continue

        stagnation+=1
        if evals>=nfe:break
        bidx=vector_to_indices(best,n); pert=bidx.copy(); perturb_strength=min(R,2+stagnation//3)
        highrisk=list(range(min(n,max(3,perturb_strength+1))))
        selected=rng.choice(R,size=min(perturb_strength,R),replace=False)
        for r in selected:
            feasible=[q for q in highrisk if scores[int(r),q]>-1e17]
            if feasible:pert[int(r)]=int(rng.choice(feasible))
        px=indices_to_vector(pert,n); pf=evaluate(px); current,currentf=px,pf
        if pf<bestf-1e-12:best,bestf=px.copy(),pf; perturb_strength=2
    return best


def choose(sc,active,locs,alg,grid,profile,run_id,t,cap,pop=30,nfe=5000,h_rh=3):
    if alg=='Greedy': return greedy_assignment(sc,active,locs,cap)
    if alg=='RH-PSO':
        H=h_rh; fun=make_fun(sc,active,locs,H,cap); x=pso(fun,H*R,search_seed(grid,profile,run_id,t,alg),pop,nfe)
        return decode_first(sc,x,H,active,locs,cap)
    H=1; fun=make_fun(sc,active,locs,H,cap); seed=search_seed(grid,profile,run_id,t,alg)
    if alg=='ILS-adapted': x=ils_adapted(fun,sc,active,locs,cap,seed,nfe)
    elif alg=='RR-ILS': x=rr_ils(fun,sc,active,locs,cap,seed,nfe)
    elif alg=='FPSO-inspired': x=fpso_inspired(fun,sc,active,locs,cap,seed,pop,nfe)
    elif alg=='PSO': x=pso(fun,R,seed,pop,nfe)
    elif alg=='GWO': x=gwo(fun,R,seed,pop,nfe)
    elif alg=='DE': x=de(fun,R,seed,pop,nfe)
    else: raise ValueError(alg)
    return decode_first(sc,x,H,active,locs,cap)


def simulate_from_scenario(sc,alg,nfe=5000,pop=30,h_rh=3,max_steps=None,cap=None):
    grid=sc['grid']; profile=sc['profile']; run_id=sc['run_id']
    if max_steps is None:max_steps=MAX_STEPS[grid]
    if cap is None:cap=CANDIDATE_CAPS[grid]
    active=sc['active'].copy(); burned=sc['burned'].copy(); age=np.zeros((grid,grid),np.int64); locs=sc['locs'].copy()
    travel=0.; containment=max_steps+1; tic=time.perf_counter()
    for t in range(max_steps):
        if active.sum()==0:containment=t;break
        ass=choose(sc,active,locs,alg,grid,profile,run_id,t,cap,pop,nfe,h_rh)
        supp=np.zeros((grid,grid),np.float64)
        for r,(yy,xx) in enumerate(ass):
            travel += math.hypot(int(locs[r,0])-yy,int(locs[r,1])-xx)
            locs[r]=[yy,xx]; supp[yy,xx]+=POWER[r]
        contained=set()
        for y,x in zip(*np.where(active==1)):
            y=int(y);x=int(x); s=supp[y,x]; cp=max(0,min(.96,.025+.72*s-.06*(sc['sev']-1)))
            if sc['contain_u'][t,y,x]<cp:contained.add((y,x))
        newfires=[]
        for y,x in zip(*np.where(active==1)):
            y=int(y);x=int(x)
            if (y,x) in contained:continue
            damp=math.exp(-2.8*supp[y,x])
            for k,(dy,dx) in enumerate(DIRS):
                ny,nx=y+int(dy),x+int(dx)
                if not(0<=ny<grid and 0<=nx<grid) or burned[ny,nx]==1:continue
                if sc['spread_u'][t,y,x,k] < sc['sp'][y,x,k]*damp:newfires.append((ny,nx))
        nxt=active.copy()
        for c in contained:nxt[c]=0
        for y,x in zip(*np.where(active==1)):
            y=int(y);x=int(x)
            if (y,x) in contained:continue
            age[y,x]+=1
            if age[y,x]>=3:
                pb=min(.18+.08*(age[y,x]-3),.5)
                if sc['burnout_u'][t,y,x]<pb:nxt[y,x]=0
        for c in newfires:burned[c]=1;nxt[c]=1;age[c]=0
        active=nxt
    if active.sum()==0 and containment==max_steps+1:containment=max_steps
    runtime=time.perf_counter()-tic
    return dict(burned_cells=int(burned.sum()),burned_fraction=float(burned.sum()/(grid*grid)),
                weighted_loss=float(sc['value'][burned.astype(bool)].sum()),
                loss_per_node=float(sc['value'][burned.astype(bool)].sum()/(grid*grid)),
                containment_time=int(containment),containment_rate=float(containment<=max_steps),
                travel_effort=float(travel),runtime_s=float(runtime))


def run_block(args):
    grid,profile,run_id,nfe,pop=args; max_steps=MAX_STEPS[grid]; cap=CANDIDATE_CAPS[grid]
    sc=build_scenario(grid,profile,run_id,max_steps)
    rows=[]
    for alg in METHODS:
        res=simulate_from_scenario(sc,alg,nfe=nfe,pop=pop,h_rh=3,max_steps=max_steps,cap=cap)
        rows.append(dict(grid=grid,nodes=grid*grid,profile=profile,run=run_id,algorithm=alg,R=R,POP=pop,NFE=nfe,
                         candidate_cap=cap,n_ignitions=sc['n_ignitions'],max_steps=max_steps,
                         block=f'{grid}_{profile}_{run_id}',scenario_seed=scenario_seed(grid,profile,run_id),**res))
    return rows


def holm_adjust(pvals):
    p=np.asarray(pvals,float); m=len(p); order=np.argsort(p); out=np.empty(m); running=0.0
    for rank,idx in enumerate(order):
        running=max(running,(m-rank)*p[idx]); out[idx]=min(1.0,running)
    return out


def rank_biserial_a_better(a,b):
    # positive means lower loss for a than b
    d=np.asarray(b,float)-np.asarray(a,float); nz=d!=0
    d=d[nz]
    if len(d)==0:return 0.0
    rr=rankdata(np.abs(d),method='average'); wp=float(rr[d>0].sum()); wn=float(rr[d<0].sum())
    return (wp-wn)/(wp+wn) if wp+wn>0 else 0.0


def bootstrap_ci_mean(x,idx):
    x=np.asarray(x,float); vals=x[idx].mean(axis=1); return np.quantile(vals,[.025,.975])

def bootstrap_ci_diff(a,b,idx):
    d=np.asarray(a,float)-np.asarray(b,float); vals=d[idx].mean(axis=1); return np.quantile(vals,[.025,.975])


def analyze(df,outdir:Path,boot_reps=10000):
    outdir.mkdir(parents=True,exist_ok=True)
    # summaries by grid/profile and overall
    def q90(x):return np.quantile(x,.90)
    def q95(x):return np.quantile(x,.95)
    gp=(df.groupby(['grid','profile','algorithm'],sort=False)
          .agg(n=('weighted_loss','size'),loss_mean=('weighted_loss','mean'),loss_sd=('weighted_loss','std'),
               loss_median=('weighted_loss','median'),p90=('weighted_loss',q90),p95=('weighted_loss',q95),
               burned_mean=('burned_cells','mean'),burned_fraction_mean=('burned_fraction','mean'),
               loss_per_node_mean=('loss_per_node','mean'),containment_rate=('containment_rate','mean'),
               containment_time_mean=('containment_time','mean'),travel_mean=('travel_effort','mean'),runtime_mean=('runtime_s','mean'))
          .reset_index())
    gp.to_csv(outdir/'wildfire_final8_summary_grid_profile.csv',index=False)

    ov=(df.groupby('algorithm',sort=False)
          .agg(n=('weighted_loss','size'),loss_mean=('weighted_loss','mean'),loss_sd=('weighted_loss','std'),
               loss_median=('weighted_loss','median'),p90=('weighted_loss',q90),p95=('weighted_loss',q95),
               burned_mean=('burned_cells','mean'),burned_fraction_mean=('burned_fraction','mean'),
               loss_per_node_mean=('loss_per_node','mean'),containment_rate=('containment_rate','mean'),
               containment_time_mean=('containment_time','mean'),travel_mean=('travel_effort','mean'),runtime_mean=('runtime_s','mean'))
          .reset_index())

    wide=df.pivot(index=['grid','profile','run'],columns='algorithm',values='weighted_loss').loc[:,METHODS]
    rng=np.random.default_rng(20260918); idx=rng.integers(0,len(wide),size=(boot_reps,len(wide)))
    cirows=[]
    for alg in METHODS:
        lo,hi=bootstrap_ci_mean(wide[alg].values,idx); cirows.append((alg,lo,hi))
    cidf=pd.DataFrame(cirows,columns=['algorithm','loss_mean_ci95_low','loss_mean_ci95_high'])
    ov=ov.merge(cidf,on='algorithm',how='left')
    ov.to_csv(outdir/'wildfire_final8_summary_overall.csv',index=False)

    comp=[m for m in METHODS if m!='Greedy']
    rmat=np.vstack([rankdata(row,method='average') for row in wide[comp].to_numpy()])
    ranks=pd.DataFrame({'algorithm':comp,'average_rank':rmat.mean(axis=0)}).sort_values('average_rank')
    ranks.to_csv(outdir/'wildfire_final8_average_ranks.csv',index=False)
    stat,p=friedmanchisquare(*[wide[m].values for m in comp])
    pd.DataFrame([{'n_blocks':len(wide),'n_methods':len(comp),'friedman_chi2':stat,'p_value':p}]).to_csv(outdir/'wildfire_final8_friedman.csv',index=False)

    rec=[]; raw=[]
    for a,b in combinations(comp,2):
        av=wide[a].values; bv=wide[b].values; d=av-bv
        try: ws,pv=wilcoxon(d,zero_method='wilcox',alternative='two-sided',method=os.environ.get('WILDFIRE_WILCOXON_METHOD','auto'))
        except ValueError: ws,pv=0.,1.
        lo,hi=bootstrap_ci_diff(av,bv,idx)
        rec.append(dict(method_a=a,method_b=b,mean_diff_a_minus_b=float(d.mean()),median_diff=float(np.median(d)),
                        ci95_low=float(lo),ci95_high=float(hi),wilcoxon_stat=float(ws),p_raw=float(pv),
                        rank_biserial_a_better=float(rank_biserial_a_better(av,bv)),
                        a_wins=int(np.sum(d<0)),ties=int(np.sum(d==0)),a_losses=int(np.sum(d>0))))
        raw.append(pv)
    adj=holm_adjust(raw)
    for r,pa in zip(rec,adj):r['p_holm']=float(pa)
    pair=pd.DataFrame(rec).sort_values(['p_holm','p_raw'])
    pair.to_csv(outdir/'wildfire_final8_pairwise_holm.csv',index=False)

    # RR-focused pairwise
    rr=pair[(pair.method_a=='RR-ILS')|(pair.method_b=='RR-ILS')].copy()
    rr.to_csv(outdir/'wildfire_final8_rrils_pairwise.csv',index=False)

    # condition winners
    means=gp[['grid','profile','algorithm','loss_mean']]
    wins=[]
    for (g,pr),x in means.groupby(['grid','profile']):
        best=x.loss_mean.min(); names=x[np.isclose(x.loss_mean,best,rtol=0,atol=1e-12)].algorithm.tolist()
        wins.append(dict(grid=g,profile=pr,best_mean_loss=best,best_methods=';'.join(names)))
    pd.DataFrame(wins).to_csv(outdir/'wildfire_final8_condition_winners.csv',index=False)

    # RR condition comparison against ILS and best non-RR
    rrrows=[]
    for (g,pr),x in df.groupby(['grid','profile']):
        w=x.pivot(index='run',columns='algorithm',values='weighted_loss')
        rrmean=w['RR-ILS'].mean(); ilsmean=w['ILS-adapted'].mean()
        others=[m for m in comp if m!='RR-ILS']; best_other=min(others,key=lambda m:w[m].mean())
        rrrows.append(dict(grid=g,profile=pr,rr_mean=rrmean,ils_mean=ilsmean,
                           rr_vs_ils_improvement_pct=100*(ilsmean-rrmean)/ilsmean if ilsmean else 0,
                           best_non_rr=best_other,best_non_rr_mean=w[best_other].mean(),
                           rr_vs_best_non_rr_improvement_pct=100*(w[best_other].mean()-rrmean)/w[best_other].mean() if w[best_other].mean() else 0))
    pd.DataFrame(rrrows).to_csv(outdir/'wildfire_final8_rrils_by_condition.csv',index=False)
    return ov,ranks,pair,gp


def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--runs',type=int,default=30)
    ap.add_argument('--nfe',type=int,default=5000)
    ap.add_argument('--pop',type=int,default=30)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--outdir',default='/mnt/data/wildfire_final8_reproducible')
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    outdir=Path(args.outdir); outdir.mkdir(parents=True,exist_ok=True)

    # Warm numba before forking.
    dummy=build_scenario(10,'Moderate',999,2)
    _=rh_obj(np.full(R,.5),1,20,dummy['active'],dummy['locs'],dummy['value'],dummy['slope'],dummy['sp'],dummy['risk'],dummy['sev'])

    if args.smoke:
        tasks=[(10,'Moderate',0,min(args.nfe,300),min(args.pop,10)),(15,'Severe',0,min(args.nfe,300),min(args.pop,10))]
    else:
        tasks=[(g,p,r,args.nfe,args.pop) for g in GRIDS for p in PROFILES for r in range(args.runs)]
    total=len(tasks); t0=time.perf_counter(); allrows=[]
    checkpoint=outdir/'wildfire_final8_all_episodes_checkpoint.csv'
    if args.workers<=1:
        for k,t in enumerate(tasks,1):
            allrows.extend(run_block(t))
            if k%5==0 or k==total:
                pd.DataFrame(allrows).to_csv(checkpoint,index=False)
                print(f'blocks {k}/{total}; episodes {len(allrows)}; elapsed {time.perf_counter()-t0:.1f}s',flush=True)
    else:
        ctx=mp.get_context('fork')
        with ctx.Pool(processes=args.workers) as pool:
            for k,rows in enumerate(pool.imap_unordered(run_block,tasks,chunksize=1),1):
                allrows.extend(rows)
                if k%5==0 or k==total:
                    pd.DataFrame(allrows).to_csv(checkpoint,index=False)
                    print(f'blocks {k}/{total}; episodes {len(allrows)}; elapsed {time.perf_counter()-t0:.1f}s',flush=True)

    df=pd.DataFrame(allrows).sort_values(['grid','profile','run','algorithm']).reset_index(drop=True)
    final=outdir/('wildfire_final8_smoke.csv' if args.smoke else 'wildfire_final8_all_2880episodes.csv')
    df.to_csv(final,index=False)
    if not args.smoke:
        ov,ranks,pair,gp=analyze(df,outdir,boot_reps=10000)
        meta={
            'experiment':'Definitive reproducible full multi-scale benchmark including RR-ILS',
            'date':'2026-09-18','grid_sizes':GRIDS,'severities':list(PROFILES),'runs_per_condition':args.runs,
            'methods':METHODS,'population_size':args.pop,'NFE_per_decision_epoch':args.nfe,'resources':R,
            'rolling_horizon_H':3,'candidate_caps':CANDIDATE_CAPS,'max_steps':MAX_STEPS,
            'ignition_rule':'round(base_ignitions * grid_size / 15), base Moderate=3, Severe=4, Extreme=5',
            'scenario_seed_rule':'seed_base*1009 + grid*100003 + run*1009 + 20260918 modulo 2^32-1',
            'common_random_numbers':True,'total_algorithm_episodes':int(len(df)),
            'rrils_components':['operational greedy seed','risk-resource deterministic start','12 diversified risk-resource starts','resource-specific relocation','heterogeneous pair swap','fire-front perturbation'],
            'rrils_excluded_components':['dynamic warm start','adaptive operator selection','risk destroy-repair'],
            'elapsed_wall_s':time.perf_counter()-t0,
            'note':'This experiment reruns all eight methods under one consolidated variable-grid implementation to guarantee exact paired scenarios and reproducibility.'
        }
        with open(outdir/'wildfire_final8_metadata.json','w') as fh:json.dump(meta,fh,indent=2)
        print('\nOVERALL\n',ov.to_string(index=False),flush=True)
        print('\nRANKS\n',ranks.to_string(index=False),flush=True)
        print('\nRR PAIRWISE\n',pair[(pair.method_a=='RR-ILS')|(pair.method_b=='RR-ILS')].to_string(index=False),flush=True)
    print('FINAL',final,'rows',len(df),'elapsed',time.perf_counter()-t0,flush=True)

if __name__=='__main__':
    main()
