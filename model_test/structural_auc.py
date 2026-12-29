"""Sequential deletion for Figure S4, separate from the FVS-based analysis."""
import argparse
import gzip
import json
import igraph as ig
import numpy as np
from result_cache import ROOT, MODEL, result_path


def recalculate(name, n, metric, ranking):
    path = MODEL/'dataset/dataset_real_all'/(name+'.graphml')
    graph = ig.Graph.Read_GraphML(str(path))
    graph.to_undirected(mode='collapse')
    graph.simplify()
    graph.delete_vertices([i for i,d in enumerate(graph.degree()) if not d])
    if graph.vcount()!=n or sorted(ranking)!=list(range(n)):
        raise ValueError((name, metric, 'invalid ranking'))
    graph.vs['original'] = range(n)
    out = []
    for v in ranking:
        graph.delete_vertices(graph.vs.find(original=v).index)
        k = graph.vcount()
        if not k:
            value = 0
        elif metric == 'LCC':
            value = max(graph.connected_components().sizes())
        elif metric == 'ACC':
            value = graph.transitivity_avglocal_undirected(mode='zero')
        elif metric == 'NC':
            eig = np.linalg.eigvalsh(np.array(graph.get_adjacency().data, dtype=float))
            value = np.log(np.exp(eig).mean())
        elif metric == 'GE':
            lengths = np.asarray(graph.distances())
            value = (1/lengths[lengths>0]).sum()/(k*(k-1)) if k>1 else 0
        else:
            raise ValueError(metric)
        out.append(float(value)/n)
    return out


def curves(root=ROOT):
    with gzip.open(root/'structural_guidance/auc.json.gz') as f:
        return json.load(f)


def auc(root=ROOT):
    result = {h:{} for h in ('LCC','ACC','NC','GE')}
    for g, rec in curves(root).items():
        for h, methods in rec['curves'].items():
            label = g
            if h in ('NC','GE'):
                label = label.replace('moreno_crime_', 'moreno_crime\n_')
            if h=='GE':
                label = label.replace('maayan-', 'maayan\n-')
            result[h][label] = {m:sum(v)/rec['node_count'] for m,v in methods.items()}
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--graphs', nargs='+')
    p.add_argument('--output', type=result_path, default=ROOT)
    args = p.parse_args()
    dest = args.output/'structural_guidance/auc.json.gz'
    if dest.exists():
        p.error('Choose a fresh --output directory.')
    with gzip.open(ROOT/'structural_guidance/rankings.json.gz') as f:
        records = json.load(f)
    out = {}
    for g in args.graphs or records:
        rec = records[g]
        res = out[g] = dict(node_count=rec['node_count'], curves={})
        for h, methods in rec['methods'].items():
            res['curves'][h] = {}
            for m in methods:
                vals = recalculate(g, rec['node_count'], h, rec['rankings'][m])
                res['curves'][h][m] = vals
            print(g, h, len(methods), flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest, 'xt') as f:
        json.dump(out, f, separators=(',',':'))
