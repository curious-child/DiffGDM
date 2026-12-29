"""Recompute the fixed controls. MinSum and BPD can use their exported FVSs on Linux."""
import argparse
import gzip
import json
from pathlib import Path
import random
import subprocess
import sys

import networkx as nx
import numpy as np

from real_seed_variance import read_real_network
from real05_post import NodeRein, TreeBreak, curve, prefix
from result_cache import ROOT, MODEL, result_path
from paper_results import read

LEVELS = (5,10,20,50)


def postprocess(graph, nodes, method, cap):
    """The two original Windows solvers use 1-based IDs during postprocessing."""
    n = len(graph)
    g = graph.copy()
    one = method in ('MinSum','BPD')
    if one:
        nx.relabel_nodes(g,{0:n},copy=False)
    raw = [n if one and v==0 else int(v) for v in nodes]
    if len(raw)!=len(set(raw)) or not set(raw)<=set(g):
        raise ValueError(method)
    rest = g.copy()
    rest.remove_nodes_from(raw)
    if rest and not nx.is_forest(rest):
        raise ValueError('Not a feedback vertex set')
    if method in ('MinSum','CoreHD'):
        folder = 'COREHD' if method=='CoreHD' else 'MinSum'
        tree = MODEL/'method'/folder/'treebreaker.py'
        stream = ''.join('D '+e+'\n' for e in nx.generate_edgelist(g,delimiter=' ',data=False))
        stream += ''.join(f'S {v}\n' for v in raw)
        broken = subprocess.run([sys.executable,str(tree),str(cap)],input=stream.encode('ascii'),
                                capture_output=True,check=True).stdout
        if b'# the graph is acyclic' not in broken:
            raise ValueError('Failed to break trees')
        cuts = [int(l.split()[1]) for l in broken.splitlines() if l.startswith(b'S ')]
    else:
        cuts = list(map(int,TreeBreak(g,raw,cap)))
    before = raw+cuts
    rest.remove_nodes_from(cuts)
    if max(map(len,nx.connected_components(rest)),default=0)>max(2,cap):
        raise ValueError('Tree breaking failed')
    final = NodeRein(g,before,cap)
    rest = g.copy()
    rest.remove_nodes_from(final)
    size = max(map(len,nx.connected_components(rest)),default=0)
    if not set(final)<=set(before) or len(set(final))!=len(final) or size>max(2,cap):
        raise ValueError('Invalid final set')
    def decode(v):
        return [0 if one and i==n else int(i) for i in v]
    return dict(node_count=n,threshold=cap,raw_fvs_nodes=decode(raw),treebreak_nodes=decode(cuts),
                remove_nodes=decode(final),final_lcc=size,cfn=len(final)/n)


def run_fvs(g,method,seed,cap=None):
    if method=='CoreHD':
        from method.COREHD.chouffe import destroy
        random.seed(seed)
        nodes,_ = destroy(2,g.copy(),scm="HD")
    elif method=='GFD':
        import torch
        from method.modelGym.GFlow_model.glow_eval import eval_graph
        torch.set_num_threads(1)
        nodes = eval_graph(g.copy(),seed=seed,step_ratio=.001,device=torch.device("cpu"))["decycle_list"]
    else:
        raise ValueError(method)
    return postprocess(g,list(map(int,nodes)),method,cap or (len(g)+99)//100)


def random_raw(g,seed):
    from method.modelGym import models
    models.seed_torch(seed)
    row = {}
    models.Random_decycle_dismantle(g,1,'Random-Decycle',result_record=row)
    return row['raw_fvs_nodes']


def extra(g, name, sources, methods):
    out = {}
    for m in methods:
        items = out[m] = {}
        for s in (range(123,128) if m in ('MinSum','Random-Decycle') else [None if m=='BPD' else 123]):
            if m in ('CoreHD','GFD'):
                value = run_fvs(g,m,s)
            else:
                raw = random_raw(g,s) if m=='Random-Decycle' else sources[name][m][str(s)]['raw_fvs_nodes']
                value = postprocess(g,raw,m,(len(g)+99)//100)
            items[str(s)] = value
            print(name,m,s,len(value['remove_nodes']),flush=True)
    return out


def replay(g, data, method, seed):
    key = str(seed)
    if method=='Random-Decycle':
        nodes = random_raw(g,seed)
    elif method=='Random_direct':
        scores = np.random.RandomState(seed).rand(len(g))
        nodes = sorted(g,key=lambda v:-scores[v])
    elif method=='HB':
        scores = nx.betweenness_centrality(g)
        nodes = sorted(g,key=lambda v:-scores[v])
    elif method=='GDM':
        from method.modelGym import models
        r = {}
        models.modelGym_evaluation(g,1,'GDM',False,infer_param={},result_record=r)
        nodes = r['ranking']
    else:
        nodes = data[method][key]['raw_fvs_nodes']
    direct = method in ('GDM','HB','Random_direct')
    if direct:
        sizes = curve(g,nodes)
    item = {'ranking' if direct else 'raw_fvs_nodes':nodes}
    for k in LEVELS:
        cap = max(2,(len(g)*k+999)//1000)
        if direct:
            before = prefix(nodes,sizes,cap)
            final = NodeRein(g,before,cap)
            h = g.copy()
            h.remove_nodes_from(final)
            last = max(map(len,nx.connected_components(h)),default=0)
            if len(set(final))!=len(final) or not set(final)<=set(before) or last>cap:
                raise ValueError(method)
            item[str(k)] = dict(remove_nodes=final,final_lcc=last)
        else:
            result = postprocess(g,nodes,method,cap)
            item[str(k)] = {f:result[f] for f in ('remove_nodes','treebreak_nodes','final_lcc')}
    return item

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graphs',nargs='+')
    parser.add_argument('--output',type=result_path,default=ROOT)
    parser.add_argument('--native-input',type=Path,help='Optional JSON exported by extra10_fvs.py')
    which = parser.add_mutually_exclusive_group()
    which.add_argument('--thresholds',action='store_true')
    which.add_argument('--original',action='store_true',help='Original-network controls outside the threshold sweep')
    parser.add_argument('--methods',nargs='+')
    args = parser.parse_args()
    methods = ['MinSum','BPD','Random-Decycle']+(['Random_direct','HB','GDM'] if args.thresholds else ['CoreHD','GFD'])
    if args.original:
        methods = ['HD','HDA','DomiRank','DCRS','SPR','NIRM','T2T_decycle','T2T_direct','CoreHD','GFD','CI','GND']
    if args.methods and not set(args.methods)<=set(methods):
        parser.error('Unknown method for this dataset.')
    rel = ('multi_threshold' if args.thresholds else 'real_world_extra10')+'/baselines.json.gz'
    graphs = 'dataset_real_all' if args.thresholds or args.original else 'dataset_real_extra10'
    files = {p.stem:p for p in (MODEL/'dataset'/graphs).glob('*.graphml')}
    if set(args.graphs or [])-files.keys() or not files:
        parser.error('Unknown graph')
    if args.original:
        rel = 'real_world/baselines.json.gz'
    dest = args.output/rel
    if dest.exists():
        parser.error('Choose a fresh --output directory')
    source = args.native_input or ROOT/rel
    native = read(source) if {'MinSum','BPD'}&set(args.methods or methods) else {}
    if args.original and {'SPR','DCRS','CI'}&set(args.methods or methods):
        native = read(source)
    out = {}
    for name in args.graphs or sorted(files):
        g = read_real_network(str(files[name]))
        sys.setrecursionlimit(max(sys.getrecursionlimit(),4*len(g)+1000))
        if args.original:
            from method.method import run_control
            from real_seed_variance import _paired_sha
            rec = out[name] = dict(node_count=len(g),graph_sha256=_paired_sha(files[name]))
            if name in native and native[name]['graph_sha256']!=rec['graph_sha256']:
                raise ValueError('Input network changed')
            for m in args.methods or methods:
                if m=='GFD':
                    # This original comparison retained isolates, unlike the extra cohort.
                    import igraph as ig
                    original = nx.Graph(ig.Graph.Read_GraphML(str(files[name])).to_networkx())
                    original.remove_edges_from(nx.selfloop_edges(original))
                    row = run_fvs(original,m,123)
                    rec[m] = dict(node_count=len(original), fvs=len(row['raw_fvs_nodes']),
                                  deleted=len(row['remove_nodes']))
                elif m=='CoreHD':
                    rec[m] = run_fvs(g,m,123)
                else:
                    rec[m] = run_control(g,name,m,native.get(name,{}))
                print(name,m,flush=True)
        elif args.thresholds:
            out[name] = {m:{str(s):replay(g,native.get(name,{}),m,s)
                            for s in (range(123,128) if m.startswith('Random') else [None])}
                         for m in args.methods or methods}
            print(name,len(out[name]),flush=True)
        else:
            out[name] = extra(g,name,native,args.methods or methods)
    dest.parent.mkdir(exist_ok=True,parents=True)
    with gzip.open(dest,'xt') as stream:
        json.dump(out,stream,separators=(',',':'),allow_nan=False)


if __name__=='__main__':
    main()
