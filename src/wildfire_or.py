
import numpy as np, pandas as pd, math, time, heapq
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix, csr_matrix

def make_canonical_instance(size=6, severity="Moderate", seed=1):
    rng=np.random.default_rng(seed)
    nodes=[(i,j) for i in range(size) for j in range(size)]
    root=(size//2,size//2)
    dirs=[(-1,0),(1,0),(0,-1),(0,1)]
    sev_par={"Moderate":(8.5,1.4,0.85),"Severe":(6.5,1.2,1.15),"Extreme":(5.0,1.0,1.45)}
    mu,sd,wind=sev_par[severity]
    wind_angle=rng.uniform(0,2*np.pi)
    node_set=set(nodes)
    arcs={}
    for u in nodes:
        for di,dj in dirs:
            v=(u[0]+di,u[1]+dj)
            if v not in node_set: continue
            ang=math.atan2(di,dj); align=math.cos(ang-wind_angle)
            base=max(1.0,rng.normal(mu,sd))
            tt=base/(1.0+0.22*wind*align)
            arcs[(u,v)]=max(1.0,float(tt))
    return dict(nodes=nodes,arcs=arcs,ignitions=[root],delay=20.0,target=60.0,
                res={10.0:2,20.0:2,30.0:2},size=size,severity=severity,seed=seed)

def graph_maps(inst):
    inn={n:[] for n in inst["nodes"]}; out={n:[] for n in inst["nodes"]}
    for a in inst["arcs"]:
        out[a[0]].append(a); inn[a[1]].append(a)
    return inn,out

def shortest_paths(inst, placed):
    nodes=inst["nodes"]; arcs=inst["arcs"]; delay=inst["delay"]
    _,out=graph_maps(inst)
    arr={n:float("inf") for n in nodes}; path={n:None for n in nodes}; pred={n:None for n in nodes}
    Q=[]
    for r in inst["ignitions"]:
        arr[r]=0.0; path[r]=[]; heapq.heappush(Q,(0.0,r))
    while Q:
        cd,u=heapq.heappop(Q)
        if cd>arr[u]+1e-12: continue
        for a in out[u]:
            v=a[1]
            nd=cd+arcs[a]+delay*(1 if u in placed else 0)
            if nd<arr[v]-1e-12:
                arr[v]=nd; path[v]=path[u]+[v]; pred[v]=u
                heapq.heappush(Q,(nd,v))
    return arr,path,pred

def evaluate_placement(inst,zset):
    placed=set(n for n,t in zset)
    arr,path,pred=shortest_paths(inst,placed)
    feasible=all(arr[n]>=t-1e-8 for n,t in zset)
    burned=sum(arr[n]<inst["target"]-1e-8 for n in inst["nodes"])
    return burned,feasible,arr,path

def direct_mip(inst,time_limit=30):
    nodes=inst["nodes"]; arcs=list(inst["arcs"].keys()); A=inst["arcs"]
    T=list(inst["res"].keys()); root=inst["ignitions"][0]
    N=len(nodes); inn,out=graph_maps(inst)
    k=0
    ix={a:k+i for i,a in enumerate(arcs)}; k+=len(arcs)
    ilam={n:k+i for i,n in enumerate(nodes)}; k+=len(nodes)
    isl={a:k+i for i,a in enumerate(arcs)}; k+=len(arcs)
    nts=[(n,t) for n in nodes for t in T]
    iz={nt:k+i for i,nt in enumerate(nts)}; k+=len(nts)
    iq={a:k+i for i,a in enumerate(arcs)}; k+=len(arcs)
    iy={n:k+i for i,n in enumerate(nodes)}; k+=len(nodes)
    nv=k
    c=np.zeros(nv)
    for n in nodes: c[iy[n]]=1
    lb=np.zeros(nv); ub=np.full(nv,np.inf)
    for n in nodes: lb[ilam[n]]=-np.inf
    lb[ilam[root]]=0; ub[ilam[root]]=0
    integrality=np.zeros(nv,dtype=int)
    for idx in list(iz.values())+list(iq.values())+list(iy.values()):
        integrality[idx]=1; ub[idx]=1
    rows=[]; lows=[]; highs=[]
    def add(d,lo=-np.inf,hi=np.inf):
        rows.append(d); lows.append(lo); highs.append(hi)
    d={}
    for a in out[root]: d[ix[a]]=1
    add(d,N-1,N-1)
    for n in nodes:
        if n==root: continue
        d={}
        for a in inn[n]: d[ix[a]]=d.get(ix[a],0)+1
        for a in out[n]: d[ix[a]]=d.get(ix[a],0)-1
        add(d,1,1)
    for a in arcs: add({ix[a]:1,iq[a]:-(N-1)},hi=0)
    for a in arcs:
        u,v=a; d={ilam[v]:1,ilam[u]:-1,isl[a]:1}
        for t in T: d[iz[u,t]]=d.get(iz[u,t],0)-inst["delay"]
        add(d,A[a],A[a])
    BigM=(N-1)*max(A.values())+(sum(inst["res"].values())-1)*inst["delay"]+1e-4
    for a in arcs: add({isl[a]:1,iq[a]:BigM},hi=BigM)
    for n in nodes: add({iz[n,t]:1 for t in T},hi=1)
    for t in T: add({iz[n,t]:1 for n in nodes},hi=inst["res"][t])
    for n in nodes:
        for t in T: add({iz[n,t]:t,ilam[n]:-1},hi=0)
    for n in nodes: add({iy[n]:1,ilam[n]:1/inst["target"]},lo=1)
    M=lil_matrix((len(rows),nv),dtype=float)
    for r,d in enumerate(rows):
        for j,v in d.items(): M[r,j]=v
    t0=time.perf_counter()
    res=milp(c,integrality=integrality,bounds=Bounds(lb,ub),
             constraints=LinearConstraint(csr_matrix(M),np.array(lows),np.array(highs)),
             options={"time_limit":float(time_limit),"mip_rel_gap":0.0})
    zset=set()
    if res.x is not None:
        for nt,idx in iz.items():
            if res.x[idx]>.5: zset.add(nt)
    return dict(obj=float(res.fun) if res.fun is not None else np.nan,
                bound=getattr(res,"mip_dual_bound",np.nan),gap=getattr(res,"mip_gap",np.nan),
                runtime=time.perf_counter()-t0,success=bool(res.success),zset=zset,status=res.message)

def solve_lbbd(inst,caps=None,fixed1=None,time_limit=30,max_iter=500):
    nodes=inst["nodes"]; T=list(inst["res"].keys())
    caps=dict(inst["res"] if caps is None else caps)
    fixed1=set() if fixed1 is None else set(fixed1)
    rootset=set(inst["ignitions"])
    arr0,path0,_=shortest_paths(inst,set())
    nts=[(n,t) for n in nodes for t in T]
    iz={nt:i for i,nt in enumerate(nts)}
    offset=len(iz); ib={n:offset+i for i,n in enumerate(nodes)}; nv=offset+len(nodes)
    c=np.zeros(nv)
    for n in nodes: c[ib[n]]=1
    integrality=np.ones(nv,dtype=int); lb=np.zeros(nv); ub=np.ones(nv)
    for n in rootset:
        for t in T: ub[iz[n,t]]=0
    base_rows=[]; base_lo=[]; base_hi=[]
    def add_base(d,lo=-np.inf,hi=np.inf):
        base_rows.append(d); base_lo.append(lo); base_hi.append(hi)
    for t in T: add_base({iz[n,t]:1 for n in nodes},hi=caps[t])
    for n in nodes: add_base({iz[n,t]:1 for t in T},hi=1)
    for nt in fixed1: add_base({iz[nt]:1},lo=1,hi=1)
    cuts=[]; cut_keys=set()
    for n in nodes:
        if arr0[n]<inst["target"]-1e-9 and path0[n] is not None:
            req=max(1,math.ceil((inst["target"]-arr0[n])/inst["delay"]))
            d={ib[n]:1.0}
            for nn in path0[n][:-1]:
                for t in T:
                    if t<=arr0[nn]+(req-1)*inst["delay"]+1e-9:
                        d[iz[nn,t]]=d.get(iz[nn,t],0)+1.0/req
            key=("init",n,req,tuple(sorted(d.items())))
            if key not in cut_keys:
                cuts.append((d,1,np.inf)); cut_keys.add(key)
    t_start=time.perf_counter(); last=None
    for it in range(max_iter):
        if time.perf_counter()-t_start>time_limit: break
        rows=base_rows+[x[0] for x in cuts]
        lows=base_lo+[x[1] for x in cuts]
        highs=base_hi+[x[2] for x in cuts]
        M=lil_matrix((len(rows),nv),dtype=float)
        for r,d in enumerate(rows):
            for j,v in d.items(): M[r,j]=v
        remaining=max(.05,time_limit-(time.perf_counter()-t_start))
        res=milp(c,integrality=integrality,bounds=Bounds(lb,ub),
                 constraints=LinearConstraint(csr_matrix(M),np.array(lows),np.array(highs)),
                 options={"time_limit":remaining,"mip_rel_gap":0.0})
        last=res
        if res.x is None: break
        zval={nt:int(res.x[idx]>.5) for nt,idx in iz.items()}
        bval={n:int(res.x[ib[n]]>.5) for n in nodes}
        placed=set(n for (n,t),v in zval.items() if v)
        arr,path,_=shortest_paths(inst,placed)
        newcuts=0
        for n in nodes:
            for tt in T:
                if zval[n,tt] and arr[n]<tt-1e-8:
                    req=max(1,math.ceil((tt-arr0[n])/inst["delay"]))
                    d={iz[n,tt]:-1.0}
                    if path[n] is not None:
                        for nn in path[n][:-1]:
                            for t in T:
                                if (not zval[nn,t]) and t<=arr[nn]+(req-1)*inst["delay"]+1e-9:
                                    d[iz[nn,t]]=d.get(iz[nn,t],0)+1.0/req
                    key=("feas",n,tt,req,tuple(sorted(d.items())))
                    if key not in cut_keys:
                        cuts.append((d,0,np.inf)); cut_keys.add(key); newcuts+=1
        for n in nodes:
            if not bval[n] and arr[n]<inst["target"]-1e-8:
                req=max(1,math.ceil((inst["target"]-arr[n])/inst["delay"]))
                d={ib[n]:1.0}
                if path[n] is not None:
                    for nn in path[n][:-1]:
                        for t in T:
                            if (not zval[nn,t]) and t<=arr[nn]+(req-1)*inst["delay"]+1e-9:
                                d[iz[nn,t]]=d.get(iz[nn,t],0)+1.0/req
                key=("opt",n,req,tuple(sorted(d.items())))
                if key not in cut_keys:
                    cuts.append((d,1,np.inf)); cut_keys.add(key); newcuts+=1
        if newcuts==0:
            zset=set(nt for nt,v in zval.items() if v)
            burned,feasible,_,_=evaluate_placement(inst,zset)
            return dict(obj=burned,bound=float(res.fun),runtime=time.perf_counter()-t_start,
                        success=True,zset=zset,iterations=it+1,cuts=len(cuts),status="optimal/cut-consistent")
    zset=set()
    burned=np.nan
    if last is not None and last.x is not None:
        zset=set(nt for nt,idx in iz.items() if last.x[idx]>.5)
        burned,_,_,_=evaluate_placement(inst,zset)
    return dict(obj=burned,bound=(float(last.fun) if last is not None and last.fun is not None else np.nan),
                runtime=time.perf_counter()-t_start,success=False,zset=zset,iterations=max_iter,
                cuts=len(cuts),status="time/iteration limit")

def greedy_lbbd(inst,time_limit=30):
    T=sorted(inst["res"]); fixed=set(); last=None; t0=time.perf_counter()
    for t in T:
        remaining=max(.1,time_limit-(time.perf_counter()-t0))
        caps={tt:(inst["res"][tt] if tt<=t else 0) for tt in T}
        last=solve_lbbd(inst,caps=caps,fixed1=fixed,time_limit=remaining,max_iter=300)
        for nt in last["zset"]:
            if abs(nt[1]-t)<1e-9: fixed.add(nt)
        if time.perf_counter()-t0>=time_limit: break
    if last is None:
        return dict(obj=np.nan,bound=np.nan,runtime=time.perf_counter()-t0,success=False,zset=set())
    burned,feasible,_,_=evaluate_placement(inst,last["zset"])
    return dict(obj=burned,bound=last.get("bound",np.nan),runtime=time.perf_counter()-t0,
                success=feasible,zset=last["zset"],iterations=last.get("iterations",0),
                cuts=last.get("cuts",0),status="greedy sequential LBBD")


def ils_ma(inst,seed=0):
    """
    Independent implementation following the Mendes-Alvelos ILS structure and
    parameterization used in the public wildfire benchmark repository.
    """
    rng=np.random.default_rng(seed)
    nodes=inst["nodes"]; T=sorted(inst["res"])
    MultiStarts=50
    MaxCandidates=5
    p1=0.075
    p2=0.025
    MaxNeighbours=20
    MaxModifications=5
    MaxFailures=100
    MaxNoImprovements=50

    def empty_sol():
        return {(n,t):0 for n in nodes for t in T}

    def obj(Z):
        placed=set(n for n,t in Z if Z[n,t]>.5)
        arr,_,_=shortest_paths(inst,placed)
        return sum(arr[n]<inst["target"]-1e-8 for n in nodes),arr

    def construct():
        Z=empty_sol()
        total=sum(inst["res"].values())
        while sum(Z.values())<total:
            avail=[t for t in T if sum(Z[n,t] for n in nodes)<inst["res"][t]]
            if not avail: break
            tt=min(avail)
            placed=set(n for n,t in Z if Z[n,t]>.5)
            arr,_,_=shortest_paths(inst,placed)
            U=sorted((arr[n],n) for n in nodes
                     if arr[n]>=tt and not any(Z[n,t] for t in T))
            if not U: break
            cand=[n for _,n in U][:MaxCandidates]
            choice=cand[int(rng.integers(len(cand)))]
            Z[choice,tt]=1
        return Z

    def multistart():
        best=construct(); bestobj,_=obj(best)
        for _ in range(MultiStarts-1):
            z=construct(); o,_=obj(z)
            if o<bestobj:
                best=z; bestobj=o
        return best

    def neigh1(n):
        i,j=n
        return {(i-1,j),(i+1,j),(i,j-1),(i,j+1),
                (i-1,j-1),(i+1,j-1),(i-1,j+1),(i+1,j+1)}.intersection(set(nodes))

    def local_search(Z):
        improvement=1
        temp=Z.copy()
        while improvement>.5:
            improvement=0
            has=set(n for n,t in Z if Z[n,t]>.5)
            arr,_,_=shortest_paths(inst,has)
            bestobj=sum(arr[n]<inst["target"]-1e-8 for n in nodes)
            for n in list(has):
                tt=min(t for t in T if Z[n,t]>.5)
                removed=has-{n}
                rarr,_,_=shortest_paths(inst,removed)
                nb=set()
                for i in list(removed):
                    nb |= neigh1(i)
                nb -= removed
                S=sorted((rarr[i],i) for i in nb if rarr[i]>=tt)
                nb=[i for _,i in S][:MaxNeighbours]
                for nn in nb:
                    add=removed|{nn}
                    aarr,_,_=shortest_paths(inst,add)
                    infeas=False
                    for nnn,t in Z:
                        if nnn!=nn and Z[nnn,t]>.5 and aarr[nnn]<t-1e-8:
                            infeas=True; break
                    if infeas: continue
                    oa=sum(aarr[i]<inst["target"]-1e-8 for i in nodes)
                    ni=bestobj-oa
                    if ni>improvement:
                        bestobj=oa; improvement=ni
                        temp=Z.copy(); temp[n,tt]=0; temp[nn,tt]=1
            if improvement>0:
                Z=temp
        return Z

    def perturb1(Z):
        ZN=Z.copy()
        used=[(n,t) for n,t in ZN if ZN[n,t]>.5]
        if not used: return ZN
        tmax=max(t for _,t in used)
        tn=[n for n,t in used if t==tmax]
        nc=tn[int(rng.integers(len(tn)))]
        ZN[nc,tmax]=0
        return ZN

    def perturb2(Z):
        ZN=Z.copy()
        if sum(Z.values())>=sum(inst["res"].values())-1e-4:
            return Z
        avail=[t for t in T if sum(ZN[n,t] for n in nodes)<inst["res"][t]]
        if not avail: return ZN
        tt=min(avail)
        placed=set(n for n,t in ZN if ZN[n,t]>.5)
        arr,_,_=shortest_paths(inst,placed)
        U=sorted((arr[n],n) for n in nodes
                 if arr[n]>=tt and not any(ZN[n,t]>.5 for t in T))
        if not U: return ZN
        amin=min(a for a,_ in U)
        cand=[n for a,n in U if a<amin+1e-4]
        choice=cand[int(rng.integers(len(cand)))]
        ZN[choice,tt]=1
        return ZN

    def perturb3(Z):
        mod=0; fail=0; ZN=Z.copy()
        while mod<MaxModifications and fail<MaxFailures:
            has=set(n for n,t in ZN if ZN[n,t]>.5)
            if not has: break
            n=list(has)[int(rng.integers(len(has)))]
            tt=min(t for nn,t in ZN if nn==n and ZN[n,t]>.5)
            removed=has-{n}
            rarr,_,_=shortest_paths(inst,removed)
            nb=[nn for nn in nodes if nn!=n and ZN[nn,tt]<.5]
            S=sorted((rarr[i],i) for i in nb if rarr[i]>=tt)
            cand=[n for _,n in S][:MaxNeighbours]
            if not cand:
                fail+=1; continue
            choice=cand[int(rng.integers(len(cand)))]
            add=removed|{choice}
            aarr,_,_=shortest_paths(inst,add)
            infeas=False
            for nn,t in ZN:
                if nn!=choice and ZN[nn,t]>.5 and aarr[nn]<t-1e-8:
                    infeas=True; break
            if infeas:
                fail+=1
            else:
                fail=0; mod+=1
                ZN[n,tt]=0; ZN[choice,tt]=1
        return ZN

    def perturb(Z):
        pp1=p1; pp2=p2
        if sum(Z.values())<.5:
            pp1=0
        # follows the public repository condition
        if sum(Z.values())<sum(inst["res"].values()):
            pp2=0
        u=rng.random()
        if u<pp1:
            return perturb1(Z)
        if u<pp1+pp2:
            return perturb2(Z)
        return perturb3(Z)

    t0=time.perf_counter()
    best=multistart()
    best=local_search(best)
    bestobj,_=obj(best)
    noimp=0
    while noimp<MaxNoImprovements:
        temp=perturb(best)
        temp=local_search(temp)
        newobj,_=obj(temp)
        if newobj<bestobj:
            best=temp.copy(); bestobj=newobj; noimp=0
        else:
            noimp+=1
    zset=set(nt for nt,v in best.items() if v>.5)
    return dict(obj=bestobj,bound=np.nan,runtime=time.perf_counter()-t0,
                success=True,zset=zset,status="ILS Mendes-Alvelos independent implementation")
