"""Read cached real-network ablations only. Table 3: MVC 0.5, original 27 graphs, decycling."""
from fractions import Fraction
from itertools import combinations
import csv
import gzip
import json
import math
from statistics import mean, variance

import real_seed_variance as real
from result_cache import MODEL, ROOT

SEEDS = range(123, 128)
METHODS = ("AGNN", "DDPM_AGNN", "D3PM_AGNN", "DFM_GAT", "DFM_ResGatedGNN", "DFM_AGNN")


GUIDES05 = ("MVC", "LCC", "GCC", "ACC", "GE", "Density", "NC")


def mvc05_records():
    paths = [("DFM_AGNN", ROOT/"real_world/DiffGDM_MVC")]
    paths += [(m, ROOT/"ablation/mvc_05/real_world"/m) for m in METHODS[1:-1]]
    for m, folder in paths:
        name = "DiffGDM" if m == "DFM_AGNN" else m
        checkpoint = real._paired_sha(MODEL/"method/modelGym/trained_models"/name/name)
        for s in SEEDS:
            doc = json.loads((folder/f"seed_{s}.json").read_bytes())
            if doc["seed"] != s or doc["method"] != folder.name:
                raise ValueError((folder, s))
            for g, row in doc["results"].items():
                if g not in real.PAIRED_GRAPHS:
                    raise ValueError(g)
                dec = row["decycle"]
                cfg = doc["config"]["records"][dec["config_id"]]
                if (cfg["checkpoint"] != checkpoint or cfg["target"] != 1 or not cfg["reinsertion"] or cfg["stop"] != "LCC <= C"
                        or cfg["decoder"] != "fvs_decode_np_fast" or cfg["guidance"] != "mvc_rewrite_v1"
                        or cfg["graph_sha256"] != dec["graph_sha256"] or not 0 < dec["changed_steps"] <= 60):
                    raise ValueError((m, g, s, "wrong decycling configuration"))
                yield m, g, s, row["node_count"], dec, cfg["infer_param"]


def load_mvc05():
    with gzip.open(ROOT/"ablation/AGNN/paired.json.gz", "rt") as src:
        ag = json.load(src)
    graphs = ag["graphs"]
    if (ag["target_percent"] != 1 or ag["seeds"] != list(SEEDS) or ag["profile"] != "figure3_inference"
            or ag["weight_sha256"] != "6b9d1f5b39a4266eb4ab1ca5bb3b3b0ec17e20fdf6bbec53ef56dd54bf1771b7"
            or set(graphs) != set(real.PAIRED_GRAPHS)):
        raise ValueError("Invalid AGNN batch")
    hashes = {g: r["graph_sha256"] for g, r in graphs.items()}
    if real._paired_digest(hashes) != real.KBS_GRAPH_MAP_SHA256:
        raise ValueError("Network set changed")
    runs = {}
    for g, row in graphs.items():
        runs["AGNN", g, 123] = row["decycle"]
    for m, g, s, n, dec, params in mvc05_records():
        key = (m, g, s)
        if (s not in SEEDS or graphs[g]["node_count"] != n or graphs[g]["graph_sha256"] != dec["graph_sha256"]
                or not params["rewrite"] or params["infer_direction"] != "MVC" or dec["guided_steps"] != 60
                or params["rewrite_ratio"] != .5 or params["inference_schedule"] != "cosine"
                or any(params[k] != v for k, v in real.PAIRED_REQUIRED_PARAM.items()
                       if k not in ("task_model", "diffusion_type", "rewrite_ratio", "use_tag"))
                or (m.startswith("DFM_") and not params["use_tag"])):
            raise ValueError((key, "wrong MVC result"))
        if key in runs and runs[key] != dec:
            raise ValueError((key, "conflicting results"))
        runs[key] = dec
    return graphs, runs


def mvc05_values(graphs, runs):
    values = {}
    for g, graph in graphs.items():
        n = graph["node_count"]
        for m in METHODS:
            samples = []
            for s in ([123] if m == "AGNN" else SEEDS):
                row = runs[m, g, s]
                fvs = real._paired_nodes(row["raw_fvs_nodes"], n, "FVS")
                final = real._paired_nodes(row["remove_nodes"], n, "deletions")
                if (row["threshold"] != (n+99)//100 or row["final_lcc"] > row["threshold"]
                        or row["cfn"] != len(final)/n or not set(final) <= set(fvs + row["treebreak_nodes"])):
                    raise ValueError((m, g, s, "invalid final deletion set"))
                samples.append((Fraction(len(fvs), n), Fraction(len(final), n)))
            values[m, g] = list(zip(*samples))
    return values


def signed_rank_p(deltas):
    """Exact two-sided signed-rank test, ignoring zeros and averaging tied ranks."""
    from collections import Counter
    from itertools import groupby
    dist, pos, rank = Counter({0: 1}), 0, 1
    for _, group in groupby(sorted((abs(d), d > 0) for d in deltas if d), key=lambda pair: pair[0]):
        signs = [positive for _, positive in group]
        weight = 2 * rank + len(signs) - 1  # twice the average rank
        pos += weight * sum(signs)
        rank += len(signs)
        for _ in signs:
            dist.update({k + weight: count for k, count in dist.items()})
    tail = min(pos, max(dist) - pos)
    return min(1., 2 * sum(v for k, v in dist.items() if k <= tail) / 2**(rank-1))


def task_times(graphs, runs):
    """Mean seconds per run, giving every network equal weight."""
    archive = ROOT / "ablation/mvc_05/task_seconds.csv"
    out = {"AGNN": mean(row["seconds"] for row in graphs.values())}
    fresh = [key for key in runs if key[0] != 'AGNN' and 'task_seconds' in runs[key]]
    if fresh and not archive.is_file():
        # A separate results tree without the paper's timing table needs a full timing run.
        if len(fresh) != len(graphs)*len(SEEDS)*len(METHODS[1:]):
            return None
        for m in METHODS[1:]:
            out[m] = mean(mean(runs[m,g,s]['task_seconds'] for s in SEEDS) for g in graphs)
        return out
    with archive.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["graph"] in graphs]
    if (len(rows) != len(graphs)*len(SEEDS) or
            {(r["graph"], int(r["seed"])) for r in rows} != {(g,s) for g in graphs for s in SEEDS}):
        raise ValueError("Unexpected timing coverage")
    for method in METHODS[1:]:
        times = {g: [] for g in graphs}
        for row in rows:
            if not row[method] and (method, row["graph"], row["seed"]) == ("DFM_AGNN", "arenas-meta", "123"):
                continue
            t = float(row[method])
            if not math.isfinite(t) or t <= 0:
                raise ValueError((method, row["graph"], row["seed"], "invalid task time"))
            times[row["graph"]].append(t)
        out[method] = mean(map(mean, times.values()))
    return out


def report_mvc05():
    graphs, runs = load_mvc05()
    values = mvc05_values(graphs, runs)
    timing = task_times(graphs, runs)
    print(f"{len(graphs)} networks | MVC 0.5 | 6 rewrites | 20 denoising steps | c=1%")
    if timing is not None:
        source = "original task_seconds.csv" if (ROOT / "ablation/mvc_05/task_seconds.csv").is_file() else "fresh task times"
        print(f"Mean time: CPU stage totals for AGNN; {source} for diffusion.")
    else:
        print("Timing omitted: only part of the diffusion results was recomputed.")
    header = "Method | FVS (%) | CFN (%) | Best count (CFN, incl. ties) | paired CFN p vs DFM_AGNN"
    print(header + (" | Mean time (s)" if timing is not None else ""))
    cfn = {m: [mean(values[m, g][1]) for g in graphs] for m in METHODS}
    best = list(map(min, zip(*cfn.values())))
    for m in METHODS:
        stats = []
        for j in (0, 1):
            per_graph = [values[m, g][j] for g in graphs]
            value = f"{100*float(mean(map(mean, per_graph))):.2f}"
            if m != "AGNN":
                rms = math.sqrt(mean(map(variance, per_graph)))
                value += f" ± {100*rms:.2f}"
            stats.append(value)
        first = sum(x == y for x, y in zip(cfn[m], best))
        p = signed_rank_p(x-y for x, y in zip(cfn[m], cfn["DFM_AGNN"]))
        p_text = "--" if m == "DFM_AGNN" else ("<0.001" if p < .001 else f"{p:.4f}")
        row = [m, *stats, first, p_text]
        if timing is not None:
            row.append(f"{timing[m]:.2f}")
        print(*row, sep=" | ")


if __name__ == "__main__":
    report_mvc05()
