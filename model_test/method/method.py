"""Other Figure 4 and Table S4 methods, using the published network order."""
import math
import networkx as nx
from real05_post import NodeRein, prefix, curve
from result_cache import GUIDE_DIR


def ranking(graph, method):
    if method=='NIRM':
        from .NIRM.evaluation import ranking as predict
        return predict(graph)
    if method=='DomiRank':
        from .Domirank import domirank as dr
        mat = nx.to_scipy_sparse_array(graph)
        lam = dr.find_eigenvalue(mat, maxIter=1000, dt=0.1, checkStep=100)
        sigma, _ = dr.optimal_sigma(mat, lam, iterationNo=10)
        _, scores = dr.domirank(mat, sigma)
        return [i for i,_ in sorted(zip(graph,scores.tolist()),key=lambda p:-p[1])]
    if method=='HD':
        return sorted(graph, key=lambda v:-graph.degree[v])
    raise ValueError(method)


def gnd(graph, cap):
    import os
    from pathlib import Path
    import subprocess
    import tempfile
    # The unit-cost solver uses local, one-based IDs and fixed file names.
    if not hasattr(gnd, 'build'):
        gnd.build = tempfile.TemporaryDirectory()
        cpp = Path(__file__).parent/'GND/checked_zero.cpp'
        gnd.solver = str(Path(gnd.build.name)/'gnd')
        subprocess.run(['g++','-std=c++14','-O2',str(cpp),'-o',gnd.solver], check=True)
    removed = []
    components = [sorted(c) for c in nx.connected_components(graph) if len(c)>cap]
    for nodes in sorted(components):
        ids = {v:i+1 for i,v in enumerate(nodes)}
        with tempfile.TemporaryDirectory() as work:
            edges = sorted(tuple(sorted((ids[u],ids[v]))) for u,v in graph.subgraph(nodes).edges)
            with (Path(work)/'CrimeNet.txt').open('w') as stream:
                for u,v in edges:
                    print(u,v,file=stream)
            env = dict(os.environ, GND_NODE_NUM=str(len(nodes)), GND_TARGET=str(cap))
            subprocess.run([gnd.solver], cwd=work, env=env, check=True, timeout=3600,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            output = Path(work)/'NodeSet_GND_weighted_CrimeNet.txt'
            for line in output.read_text().splitlines():
                i = int(line)
                if not 1<=i<=len(nodes):
                    raise ValueError('Invalid GND node')
                removed.append(nodes[i-1])
    return removed


def run_control(graph, name, method, inputs):
    cap = (len(graph)+99)//100
    row = {}
    if method.startswith('T2T_'):
        from .modelGym.models import DiffGDM_dismantle_evaluation
        cfg = dict(parallel_sampling=4, sequential_sampling=1, rewrite=True,
                   inference_diffusion_steps=20, rewrite_steps=7, rewrite_ratio=.9,
                   target_weight=10, use_tag=True, MVC_P=1000, infer_direction='MVC',
                   guided_model_path=GUIDE_DIR, gradient_estimator_type='cost_estimator')
        export = {}
        nodes,_ = DiffGDM_dismantle_evaluation(graph, 1, 'T2T', graph_name=name,
            infer_param=cfg, postprocess=method.split('_')[-1], result_record=export)
        if method=='T2T_decycle':
            row['raw_fvs_nodes'] = export['raw_fvs_nodes']
    elif method=='HDA':
        g = graph.copy()
        nodes = []
        while max(map(len,nx.connected_components(g)),default=0)>cap:
            node = max(g,key=lambda v:g.degree[v])
            g.remove_node(node)
            nodes.append(node)
    elif method=='GND':
        nodes = gnd(graph,cap)
    elif method=='CI' and 'ranking' not in inputs[method]:
        nodes = inputs[method]['remove_nodes']
    elif method in ('NIRM','DomiRank','CI'):
        # The archived controls used IDs 1..N (0 was moved to N, not shifted).
        n = len(graph)
        one = graph.copy()
        nx.relabel_nodes(one,{0:n},copy=False)
        if method=='CI':
            order = inputs[method]['ranking']
            if len(set(order))!=len(order) or not set(order)<=set(graph):
                raise ValueError((name,method,'ranking'))
            lc = curve(graph,order+sorted(set(graph)-set(order)))
            k = next(i for i in range(len(order)+1) if lc[i]<=cap)
            before = order[:k]
        else:
            order = [v%n for v in ranking(one, method)]
            lc = curve(graph,order)
            if method=='NIRM':
                before = prefix(order,lc,cap)
            else:
                k = 0
                while lc[k]>=cap:
                    k += math.ceil(lc[k]*.1)
                before = order[:k]
        nodes = [0 if v==n else v for v in NodeRein(one,[v or n for v in before],cap)]
        if not set(nodes)<=set(before):
            raise ValueError((name,method,'reinsertion'))
    else:
        if method in ('SPR','DCRS'):
            # SPR may rank only the sampled vertices. Other vertices stay in the graph.
            order = inputs[method]['ranking']
            if len(set(order))!=len(order) or not set(order)<=set(graph):
                raise ValueError((name,method,'ranking'))
            lc = curve(graph, order + sorted(set(graph)-set(order)))
            k = next(i for i in range(len(order)+1) if lc[i]<=cap)
            before = order[:k]
            row['ranking'] = order
        else:
            order = ranking(graph,method)
            before = prefix(order, curve(graph, order), cap)
            row['before'] = before
        nodes = NodeRein(graph,before,cap)
    row['remove_nodes'] = list(map(int,nodes))
    g = graph.copy()
    if len(set(nodes))!=len(nodes) or not set(nodes)<=set(g):
        raise ValueError((name,method,'node set'))
    g.remove_nodes_from(nodes)
    if max(map(len,nx.connected_components(g)),default=0)>cap:
        raise ValueError((name,method,'LCC'))
    return row
