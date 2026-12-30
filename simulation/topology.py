"""Graph construction and structural metrics."""
from __future__ import annotations
from collections import deque
import numpy as np

def watts_strogatz_adjacency(n,degree,rewiring,seed):
    """Canonical Watts-Strogatz oriented-edge rewiring.

    Start from ring lattice where each node joins degree/2 neighbours on each
    side. Visit each oriented lattice edge (i,(i+j) mod n), j=1..degree/2,
    once in deterministic order. With probability rewiring, replace its far
    endpoint by a uniform node that is neither i nor a current neighbour of
    i. Edge count is preserved when a candidate exists; connectivity is not
    guaranteed. Separate graph RNG preserves simulation RNG.
    """
    if n<3: raise ValueError("small_world requires at least 3 agents")
    degree=min(degree,n-1 if n%2 else n-2); degree=max(2,degree-(degree%2))
    a=np.zeros((n,n),dtype=float); half=degree//2
    for i in range(n):
        for j in range(1,half+1):
            k=(i+j)%n; a[i,k]=a[k,i]=1
    rng=np.random.default_rng((seed+0x9E3779B9)%2**32)
    for i in range(n):
        for j in range(1,half+1):
            k=(i+j)%n
            if a[i,k]==0: continue
            if rng.random()<rewiring:
                candidates=[x for x in range(n) if x!=i and a[i,x]==0]
                if candidates:
                    x=int(rng.choice(candidates)); a[i,k]=a[k,i]=0; a[i,x]=a[x,i]=1
    np.fill_diagonal(a,0); return a

def graph_metrics(adjacency):
    a=(np.asarray(adjacency)>0).astype(int); n=len(a); degrees=a.sum(axis=1)
    clustering=[]
    for i in range(n):
        nbr=np.flatnonzero(a[i]); k=len(nbr)
        if k<2: clustering.append(0.0); continue
        links=a[np.ix_(nbr,nbr)].sum()/2; clustering.append(2*links/(k*(k-1)))
    seen=set(); components=[]
    for s in range(n):
        if s in seen: continue
        q=deque([s]); seen.add(s); comp=[]
        while q:
            u=q.popleft(); comp.append(u)
            for v in np.flatnonzero(a[u]):
                if int(v) not in seen: seen.add(int(v)); q.append(int(v))
        components.append(comp)
    largest=max(components,key=len) if components else []
    distances=[]
    for s in largest:
        dist={s:0}; q=deque([s])
        while q:
            u=q.popleft()
            for v in np.flatnonzero(a[u]):
                v=int(v)
                if v not in dist: dist[v]=dist[u]+1; q.append(v)
        distances += [d for t,d in dist.items() if t>s]
    return {"edge_count":int(a.sum()//2),"degree_mean":float(degrees.mean()) if n else 0.0,
      "degree_std":float(degrees.std()) if n else 0.0,"degree_min":int(degrees.min()) if n else 0,
      "degree_max":int(degrees.max()) if n else 0,"clustering_coefficient":float(np.mean(clustering)) if n else 0.0,
      "connected":len(components)==1,"component_count":len(components),"largest_component_size":len(largest),
      "mean_shortest_path_largest_component":float(np.mean(distances)) if distances else None}

def dynamic_rewire(adjacency, probability, rng):
    """Rewire each existing undirected edge once with given probability.

    Preserves edge count and symmetry; prevents self-loops/duplicates.
    Returns (new_adjacency, rewired_count). Isolated/complete graphs are
    natural no-ops (no candidates / no edges).
    """
    a = (np.asarray(adjacency) > 0).astype(float).copy()
    n = len(a)
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if a[i, j]]
    rewired = 0
    for i, j in edges:
        if a[i, j] == 0:
            continue
        if rng.random() < probability:
            # Keep endpoint i, replace j with a current non-neighbour.
            candidates = [x for x in range(n) if x != i and a[i, x] == 0]
            if candidates:
                x = int(rng.choice(candidates))
                a[i, j] = a[j, i] = 0
                a[i, x] = a[x, i] = 1
                rewired += 1
    np.fill_diagonal(a, 0)
    return a, rewired
