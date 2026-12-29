"""Figure 8. Recompute both routes from the original predictions, not a previous summary."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import math
from pathlib import Path
import sys
import tempfile

import igraph as ig

from ablation_table import GUIDES05, SEEDS, real
from method.NodeRein.TreeBreak import TreeBreak
from paper_results import ROOT, MODEL, read
from result_cache import _validate, result_path

if sys.platform == 'win32':
    from method.NodeRein.noderein import NodeRein
else:
    from method.noderein_linux.noderein_linux import NodeRein_linux as NodeRein

LEVELS = (1, .5, 2, 5)


def curve(g,order):
    """LCC after each prefix via reverse insertion. Not a new stopping rule."""
    n=len(g)
    p=[-1]*n
    size=[1]*n
    ans=[0]*(n+1)
    def root(i):
        while p[i]!=i:
            p[i]=p[p[i]]
            i=p[i]
        return i
    for i in range(n-1,-1,-1):
        v=order[i]
        p[v]=v
        for w in g[v]:
            if p[w]<0:
                continue
            x,y=root(v),root(w)
            if x!=y:
                if size[x]<size[y]:
                    x,y=y,x
                p[y]=x
                size[x]+=size[y]
        ans[i]=max(ans[i+1],size[root(v)])
    return ans


def prefix(order,lc,c):
    # Same >= cutoff and 1% LCC batches as modelGym_evaluation and Random_dismantle.
    k=0
    while lc[k]>=c:
        k+=math.ceil(lc[k]*.01)
    return order[:k]


@lru_cache(maxsize=1)
def graph(name):
    path = MODEL/f'dataset/dataset_real_all/{name}.graphml'
    g = real.read_real_network(str(path))
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 4*len(g)+1000))
    return g, ig.Graph(len(g),list(g.edges())), real._paired_sha(path)


def process(task):
    name, seed, guide, row = task
    g, original, digest = graph(name)
    if row['graph_sha256'] != digest or row['node_count'] != len(g):
        raise ValueError((name,seed,guide,'graph mismatch'))
    raw = row['decycle']['raw_fvs_nodes']
    if guide != 'base':
        order = row['direct']['ranking']
        sizes = curve(g,order)
    counts = {}
    with tempfile.TemporaryDirectory() as work:
        for c in ((1,) if guide=='base' else LEVELS):
            cap = max(2,(len(g)*round(10*c)+999)//1000)
            cuts = TreeBreak(g,raw.copy(),cap)
            routes = [('decycle',raw+cuts)]
            if guide != 'base':
                routes.append(('direct',prefix(order,sizes,cap)))
            for route,before in routes:
                removed = NodeRein(g,before,cap,work_dir=work)
                if len(set(removed)) != len(removed) or not set(removed) <= set(before):
                    raise ValueError((name,c,route,'reinsertion'))
                sub = original.copy()
                sub.delete_vertices(removed)
                if max(sub.connected_components().sizes(),default=0)>cap:
                    raise ValueError((name,c,route,'LCC'))
                if c==1 and (cuts != row['decycle']['treebreak_nodes'] or
                             set(removed) != set(row[route]['remove_nodes'])):
                    raise ValueError((name,seed,guide,route,'1% mismatch',len(removed),len(row[route]['remove_nodes'])))
                counts[route,c] = len(removed)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=result_path, default=ROOT, help='root containing real_world/')
    parser.add_argument('--output',type=result_path)
    parser.add_argument('--graphs',nargs='+',choices=real.PAIRED_GRAPHS,default=real.PAIRED_GRAPHS)
    parser.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    parser.add_argument('--check-base', action='store_true', help='Check unguided decycling at 1% without writing files')
    parser.add_argument('--workers',type=int,default=1)
    args = parser.parse_args()
    directory = (args.output or args.root)/'multi_threshold/ratio05'
    guides = ('base',) if args.check_base else GUIDES05
    if not args.check_base and any((directory/f'{r}.csv').exists() for r in ('direct','decycle')):
        parser.error('Select a fresh output root with --output.')
    rows = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for seed in args.seeds:
            tasks = {}
            for guide in guides:
                doc = read(args.root/f'real_world/DiffGDM_{guide}/seed_{seed}.json')
                if doc['method'] != 'DiffGDM_'+guide or doc['seed'] != seed:
                    raise ValueError((guide,seed))
                for net in args.graphs:
                    row = doc['results'][net]
                    for r in (('decycle',) if guide == 'base' else ('direct','decycle')):
                        cfg = doc['config']['records'][row[r]['config_id']]
                        _validate(row[r], r, cfg)
                        if guide=='base':
                            if cfg['infer_param']['rewrite']:
                                raise ValueError((net,seed,guide))
                        elif cfg['infer_param']['infer_direction'] != guide or cfg['infer_param']['rewrite_ratio'] != .5:
                            raise ValueError((net,seed,guide))
                    tasks[net,guide] = net, seed, guide, row
            jobs = [tasks[g,h] for g in args.graphs for h in guides]
            for (g,s,h,row),result in zip(jobs,pool.map(process,jobs)):
                for (r,c),count in result.items():
                    rows.setdefault((r,c,g,row['node_count'],s),[]).append(count)
            print(seed, len(jobs), 'branches checked', flush=True)
    if args.check_base:
        return
    directory.mkdir(parents=True,exist_ok=True)
    for route in ('direct','decycle'):
        with (directory/f'{route}.csv').open('x',encoding='utf8',newline='') as out:
            writer = csv.writer(out)
            writer.writerow(['c_percent','network','N','seed',*GUIDES05])
            for (r,c,g,n,s),counts in sorted(rows.items()):
                if r==route:
                    writer.writerow([c,g,n,s,*counts])


if __name__=='__main__':
    main()
