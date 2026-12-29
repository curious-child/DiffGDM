"""Recompute Table 2 and Table S6 from the same per-seed, per-network FVSs."""
import math
from fractions import Fraction
from functools import lru_cache
from statistics import mean, variance

import igraph as ig
from paper_results import paired05, read, winner, SEEDS, GUIDES05, real, MODEL, ROOT


@lru_cache(maxsize=18000)
def tree_stats(parents):
    """Return trace(exp(A)) and the sum of inverse distances over unordered pairs."""
    import numpy as np
    import scipy.sparse as sp
    from scipy.linalg import eigvalsh
    k = len(parents)+1
    if k==1:
        return 1., 0.
    side = [0]
    for p in parents:
        side.append(1-side[p])
    # All eigenvalues of bipartite A are +/- singular values of B plus zero modes.
    # Form the smaller Gram matrix without truncation of the spectrum.
    a0 = int(2*sum(side)<k)
    left, right = {}, {}
    ix, jx = [], []
    for v,p in enumerate(parents,1):
        i,j = (v,p) if side[v]==a0 else (p,v)
        ix.append(left.setdefault(i,len(left)))
        jx.append(right.setdefault(j,len(right)))
    d = len(left)
    assert d<=k//2 and d+len(right)==k
    if d==1:
        trace = k-2 + 2*math.cosh(math.sqrt(k-1))
    else:
        if k<=48:
            B = np.zeros((d,k-d))
            B[ix,jx] = 1
            gram = B @ B.T
        else:
            B = sp.csr_matrix((np.ones(k-1),(ix,jx)),shape=(d,k-d))
            gram = (B @ B.T).toarray(order='F')
        w = eigvalsh(gram,overwrite_a=True,check_finite=False)
        assert w[0] > -1.e-8 and abs(float(w.sum())-(k-1))<1e-7*k
        trace = k-2*d+float((2*np.cosh(np.sqrt(np.maximum(w,0)))).sum())
    # In a tree every pair has one path. At the common ancestor, convolve
    # existing and incoming depth histograms. Each unordered pair is counted once.
    depths = [None]*k
    distances = np.zeros(k,dtype=np.int64)
    one = np.ones(1,dtype=np.int64)
    for v in range(k-1,0,-1):
        p = parents[v-1]
        lhs = one if depths[p] is None else depths[p]
        rhs = one if depths[v] is None else depths[v]
        counts = np.convolve(lhs,rhs)
        distances[1:1+len(counts)] += counts
        if len(lhs)<=len(rhs):
            tmp = np.zeros(len(rhs)+1,dtype=np.int64)
            tmp[:len(lhs)] = lhs
            lhs = tmp
        lhs[1:len(rhs)+1] += rhs
        depths[p], depths[v] = lhs, None
    assert distances.sum()==k*(k-1)//2
    return trace, float((distances[1:]/np.arange(1,k)).sum())


def forest(G,nodes,C):
    import networkx as nx
    # Induce on all retained nodes; constructing a graph from edges would drop isolates.
    drop = set(nodes)
    H = G.subgraph([v for v in G if v not in drop])
    n,m = len(H),H.number_of_edges()
    seen = set()
    sizes, traces, efficiencies = [], [], []
    for root in H:
        if root in seen:
            continue
        queue = [root]
        seen.add(root)
        parents = []
        for i,u in enumerate(queue):
            for v in H[u]:
                if v not in seen:
                    seen.add(v)
                    queue.append(v)
                    parents.append(i)
        trace,eff = tree_stats(tuple(parents))
        sizes.append(len(queue))
        traces.append(trace)
        efficiencies.append(eff)
    assert m==n-len(sizes) and sum(sizes)==n==len(G)-len(drop)>0
    lcc = max(sizes)
    stats = dict(n=n,m=m,trees=len(sizes),isolates=sizes.count(1),
                 lcc=lcc,LCC=lcc/n,lcc_over_N=lcc/len(G),
                 K=sum(t>C for t in sizes),GCC=0,ACC=0,
                 Density=2*m/(n*(n-1)) if n>1 else 0,
                 NC=math.log(math.fsum(traces)/n),
                 GE=2*math.fsum(efficiencies)/(n*(n-1)) if n>1 else 0)
    return stats


def counts(graph, raw, threshold, result):
    forest = graph.copy()
    forest.delete_vertices(raw)
    sizes = forest.connected_components().sizes()
    assert forest.ecount() == forest.vcount() - len(sizes)
    small = [q for q in sizes if 2 <= q <= threshold]
    cuts, final = result['treebreak_nodes'], result['remove_nodes']
    before = set(raw + cuts)
    assert len(before) == len(raw) + len(cuts) and set(final) <= before
    assert len(set(final)) == len(final)
    for ids, expected in [(list(before), None), (final, result['final_lcc'])]:
        h = graph.copy()
        h.delete_vertices(ids)
        largest = max(h.connected_components().sizes(), default=0)
        assert largest <= threshold and (expected is None or largest == expected)
    return [len(raw), len(small), sum(small), max(sizes), len(cuts), len(before)-len(final), len(final)]


METRICS = {'MVC':'lcc', 'LCC':'lcc', 'NC':'NC', 'Density':'Density', 'GE':'GE'}
METHODS = ('Random-Decycle','MinSum','BPD','base','MVC','ens')


def summarize():
    nets = paired05()['networks']
    controls = read(ROOT/'multi_threshold/baselines.json.gz')
    dec = {(h,s):read(ROOT/'real_world'/('DiffGDM_'+h)/f'seed_{s}.json')['results']
           for s in SEEDS for h in ('base', *GUIDES05)}
    results = {}
    comparisons = {h:[0,0,0,0] for h in METRICS}
    for g,net in nets.items():
        G = real.read_real_network(str(MODEL/'dataset/dataset_real_all'/(g+'.graphml')))
        n = len(G)
        target = (n+99)//100
        graph = ig.Graph(n,list(G.edges()))
        runs = net['runs']
        for m in METHODS:
            series = []
            for s in ([None] if m in ('MinSum','BPD') else SEEDS):
                if m in controls[g]:
                    record = controls[g][m][str(s)]
                    row, raw = record['10'], record['raw_fvs_nodes']
                else:
                    h = winner(runs[str(s)],'decycle') if m=='ens' else m
                    row = dec[h,s][g]['decycle']
                    raw = row['raw_fvs_nodes']
                point = counts(graph,raw,target,row)
                series.append([v if j==1 else 100*v/n for j,v in enumerate(point)])
            results[g,m] = list(zip(*series))
        def measurements(h):
            return [forest(G,dec[h,s][g]['decycle']['raw_fvs_nodes'],target) for s in SEEDS]
        base = measurements('base')
        for h,field in METRICS.items():
            def avg(rows):
                if field=='Density':
                    return mean(Fraction(2*r['m'], r['n']*(r['n']-1)) if r['n']>1 else 0 for r in rows)
                return mean(r[field] for r in rows)
            x,y = avg(measurements(h)),avg(base)
            tolerance = 1e-10*max(1,abs(x),abs(y)) if field in ('NC','GE') else 0
            if y-x > tolerance:
                gap = sum(r[h]['decycle'] - r['base']['decycle'] for r in runs.values())
                comparisons[h][0] += 1
                comparisons[h][1 if gap<0 else 3 if gap>0 else 2] += 1
    table = {}
    for m in METHODS:
        table[m] = []
        for i in range(7):
            x = [results[g,m][i] for g in nets]
            sd = math.sqrt(mean(map(variance,x))) if len(x[0])>1 else None
            table[m].append((mean(map(mean,x)), sd))
    return table,comparisons


if __name__=='__main__':
    table, counts_s6 = summarize()
    for m,row in table.items():
        print(m, *[f'{v:.2f}' + (f'±{sd:.2f}' if sd is not None else '') for v,sd in row])
    for h,row in counts_s6.items():
        print(h, *row)
