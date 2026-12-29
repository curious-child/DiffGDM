"""Deterministic CPU inference for the no-diffusion row of Table 3."""
import argparse
import gzip
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import networkx as nx
import numpy as np
import torch
from method.modelGym import models as mm
from real_seed_variance import read_real_network

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "model_train"))
from agnn_direct import DirectFVSAGNN

from result_cache import ROOT, result_path
WEIGHT = HERE / "method/modelGym/trained_models/AGNN/final.pt"
SEEDS = [123, 124, 125, 126, 127]


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def endpoint(g, before, final, threshold):
    final = list(map(int, final))
    check(len(set(final)) == len(final) and set(final) <= set(before) <= set(g), "bad deletion set")
    remaining = g.copy()
    remaining.remove_nodes_from(final)
    lcc = max(map(len, nx.connected_components(remaining)), default=0)
    check(lcc <= threshold, "dismantling threshold exceeded")
    return dict(remove_nodes=final, cfn=len(final)/len(g), final_lcc=lcc, threshold=threshold)


@torch.inference_mode()
def evaluate(model, g, batch, seed, work_dir):
    n = len(g)
    limit = math.ceil(.01*n)
    mm.seed_torch(seed)
    start = time.perf_counter()
    scores = model.membership_scores(batch.edge_index, n).numpy()
    forward = time.perf_counter() - start
    check(np.isfinite(scores).all() and len(scores) == n, "invalid probabilities")
    start = time.perf_counter()
    fvs = np.flatnonzero(mm.fvs_decode_np_fast(scores, batch)).tolist()
    decode = time.perf_counter() - start
    residual = g.copy()
    residual.remove_nodes_from(fvs)
    check(len(residual) == 0 or nx.is_forest(residual), "invalid FVS")
    mm.seed_torch(seed)
    graph = g.copy()
    start = time.perf_counter()
    cuts = list(map(int,mm.TreeBreak(graph, fvs.copy(), limit)))
    final = mm.NodeRein(graph, fvs + cuts, limit, work_dir=work_dir)
    seconds = forward + decode + time.perf_counter() - start
    dec = endpoint(g, fvs+cuts, final, limit)
    dec.update(raw_fvs_nodes=fvs, treebreak_nodes=cuts, raw_fvs_ratio=len(fvs)/n)
    return dict(decycle=dec, seconds=seconds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=result_path,default=ROOT)
    p.add_argument('--graphs',nargs='+')
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    dst = args.output/'ablation/AGNN/paired.json.gz'
    files = sorted((HERE/'dataset/dataset_real_all').glob('*.graphml'))
    if args.graphs and not set(args.graphs)<={g.stem for g in files}:
        p.error('Unknown graph')
    digest = hashlib.sha256(WEIGHT.read_bytes()).hexdigest()
    check(digest == "6b9d1f5b39a4266eb4ab1ca5bb3b3b0ec17e20fdf6bbec53ef56dd54bf1771b7", "wrong weight")
    ck = torch.load(WEIGHT, map_location="cpu", weights_only=True)
    check(ck["epoch"] == 400 and ck["figure3_profile"] == "figure3_inference", "weight profile")
    model = DirectFVSAGNN(ck["encoder"], profile=ck["figure3_profile"])
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    graphs = {}
    if dst.exists():
        with gzip.open(dst) as src:
            data = json.load(src)
        check(data['weight_sha256']==digest,'weight mismatch')
        graphs = data['graphs']
    previous_count = len(graphs)
    with tempfile.TemporaryDirectory() as work:
        for p in files:
            if args.graphs and p.stem not in args.graphs:
                continue
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            if p.stem in graphs:
                check(graphs[p.stem]['graph_sha256']==sha, p.stem)
                continue
            g = read_real_network(str(p))
            sys.setrecursionlimit(max(sys.getrecursionlimit(),4*len(g)+1000))
            batch = mm.to_gnngraph(g.copy(),p.stem,['None'])
            row = dict(graph_sha256=sha,node_count=len(g),edge_count=g.number_of_edges())
            row.update(evaluate(model,g,batch,SEEDS[0],work))
            graphs[p.stem] = row
            print(p.stem,len(row['decycle']['remove_nodes']),flush=True)
    if len(graphs) == previous_count:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    body = dict(method='AGNN',weight_sha256=digest,profile=ck['figure3_profile'],
                target_percent=1,seeds=SEEDS,graphs=graphs)
    temp = dst.with_suffix('.tmp')
    with gzip.open(temp,'xt') as stream:
        json.dump(body,stream)
    temp.replace(dst)


if __name__=='__main__':
    main()
