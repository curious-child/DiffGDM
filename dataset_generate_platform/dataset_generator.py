"""Enumerate minimum FVS labels without depending on an external solver."""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import networkx as nx


def minimum_fvs(graph):
    """Maximize the induced forest. A new vertex must not close a cycle."""
    best = 0
    answers = []
    adj = [sum(1 << w for w in graph[v]) for v in graph]
    n = len(adj)

    def extend(start, selected, components):
        nonlocal best
        size = selected.bit_count()
        if size >= best:
            if size > best:
                answers.clear()
                best = size
            answers.append(tuple(i for i in range(n) if not selected >> i & 1))
        for v in range(start, n):
            if size+n-v < best:
                break
            neighbors = selected & adj[v]
            merged = 1 << v
            rest = []
            for comp in components:
                hit = comp & neighbors
                if not hit:
                    rest.append(comp)
                elif hit & (hit-1):
                    break
                else:
                    merged |= comp
            else:
                extend(v+1, selected | 1 << v, rest+[merged])
    extend(0, 0, [])
    return sorted(answers)


def main():
    sys.path.append(str(Path(__file__).resolve().parents[1]/'model_test'))
    from result_cache import ROOT, result_path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=result_path, default=ROOT/'training/labels')
    parser.add_argument('--graphs', nargs='+')
    args = parser.parse_args()
    folder = Path(__file__).resolve().parents[1]/'model_train/dataset/train_dataset_new'
    groups = defaultdict(list)
    for f in folder.glob('*.graphml'):
        groups[f.stem.rsplit('_',1)[0]].append(f)
    if not groups or set(args.graphs or [])-groups.keys():
        parser.error('Unknown training graph')
    args.output.mkdir(parents=True, exist_ok=False)
    for key in args.graphs or sorted(groups):
        paths = groups[key]
        graph = nx.read_graphml(folder/(key+'_0.graphml'))
        # Use only the input edges and the number of label files for this graph.
        sols = minimum_fvs(nx.convert_node_labels_to_integers(graph))
        if len(sols)<len(paths):
            raise ValueError(key)
        # The original generator enumerated combinations into a set before export.
        for j,nodes in enumerate(set(sols[:len(paths)])):
            for i,v in enumerate(graph):
                graph.nodes[v]['2-core decycling'] = float(i in nodes)
            nx.write_graphml(graph, args.output/f'{key}_{j}.graphml')
        print(key,len(paths),flush=True)


if __name__ == '__main__':
    main()
