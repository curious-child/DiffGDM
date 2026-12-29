"""Verify the scale ensemble or remeasure CPU postprocessing from its saved FVSs."""
from paper_results import read
import argparse
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

from real_seed_variance import _paired_sha, read_real_network
from result_cache import ROOT, MODEL

GUIDES = ("MVC", "LCC", "GCC", "ACC", "Density")  # Also the tie order.
SCALE = ROOT / "scalability"


def saved_graphs():
    for name,row in read(SCALE/'records.json.gz').items():
        path = MODEL/'dataset/dataset_synth_size'/(name+'.graphml')
        if _paired_sha(path)!=row['sha256'] or set(row['branches'])!=set(GUIDES):
            raise ValueError(name)
        yield name, path, row['n'], row['branches']


def _branch(path, row, branch, folder):
    import networkx as nx
    from method.NodeRein.TreeBreak import TreeBreak
    if os.name == "nt":
        from method.NodeRein.noderein import NodeRein
    else:
        from method.noderein_linux.noderein_linux import NodeRein_linux as NodeRein

    graph = read_real_network(str(path))
    n = len(graph)
    if n!=row:
        raise ValueError("Preprocessing changed: " + path.stem)
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 4 * n + 1000))
    fvs = branch["raw_fvs_nodes"]
    if len(set(fvs)) != len(fvs) or not set(fvs).issubset(graph):
        raise ValueError("Invalid FVS membership")
    rest = graph.copy()
    rest.remove_nodes_from(fvs)
    if rest and not nx.is_forest(rest):
        raise ValueError("Invalid FVS: " + path.stem)
    del rest
    stop = math.ceil(n * .01)
    _ready.wait()  # All five graphs are ready; exclude loading and FVS checks.
    started = time.monotonic()
    removed = fvs + TreeBreak(graph, fvs, stop)
    final = NodeRein(graph, removed, stop, work_dir=folder)
    finished = time.monotonic()
    if final != branch["final_nodes"] or not set(final).issubset(removed):
        raise ValueError("Ordered deletion set changed: " + path.stem)
    graph.remove_nodes_from(final)
    if max(map(len, nx.connected_components(graph)), default=0) > max(2, stop):
        raise ValueError("Final LCC changed: " + branch["direction"])
    return started, finished

def _init_worker(barrier):
    global _ready
    _ready = barrier
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

def measure(graphs):
    import psutil
    count = len(GUIDES)
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(count, timeout=300)
    timings = {}
    # One private directory for this invocation, reused for every graph.
    with TemporaryDirectory(dir=MODEL / "method", prefix="scale_work_") as work, ProcessPoolExecutor(
            count, mp_context=ctx, initializer=_init_worker, initargs=(barrier,)) as pool:
        for name in GUIDES:
            (Path(work) / name).mkdir()
        for graph,path,n,branches in graphs:
            edges = read_real_network(str(path)).number_of_edges()
            budget = 1.5 * count * (512 * 1024**2 + 1024*n + 768*edges)
            cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
            if (cpus or 1) < count or psutil.virtual_memory().available * .8 < budget:
                raise RuntimeError("Insufficient CPU or memory for five workers")
            try:
                jobs = [pool.submit(_branch, path, n, branches[g], Path(work) / g) for g in GUIDES]
                starts, ends = zip(*(job.result() for job in as_completed(jobs)))
            except BaseException:
                barrier.abort()
                raise
            timings[graph] = max(ends) - min(starts)
    return timings



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graphs', nargs='+')
    args = parser.parse_args()
    print(measure(item for item in saved_graphs() if not args.graphs or item[0] in args.graphs))
