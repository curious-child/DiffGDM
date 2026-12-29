"""Real-network comparison and Table 3. Each route predicts its own scores."""
import argparse
import os
import sys
from time import perf_counter

import networkx as nx
import numpy as np
import torch

import real_seed_variance as real
import result_cache as cache
from method.modelGym import models as mm

# First complete member of each architecture in the training grid.
MODELS = {
    "DDPM_AGNN": ("gaussian", "AGNNConv", "1a8c42e565566862bf7282f66810f22c14a0ca54bc600539ad411ff7ba432880"),
    "D3PM_AGNN": ("categorical", "AGNNConv", "a10b5ccfe03f649f5b2066962231ae343914028294d91e485a5f0646932c500e"),
    "DFM_GAT": ("discretFlow", "GATConv", "ddfa93e5d640380481fa4389f145ed213ee537ad8838e855454d7fd15d3a5af8"),
    "DFM_ResGatedGNN": ("discretFlow", "ResGatedGraphConv", "ded7e37ab2c71d639a69fbdb1d149f330ff620246d76737b87e2943f553aee49"),
}
SEEDS = range(123, 128)
ROUTES = ("decycle", "direct")
PARAM = dict(rewrite=False, parallel_sampling=4, sequential_sampling=2,
             inference_diffusion_steps=20, inference_schedule="cosine")
MVC = dict(PARAM, rewrite=True, rewrite_steps=6, rewrite_ratio=.5,
           infer_direction="MVC", MVC_P=1000, target_weight=1, norm=True,
           gradient_estimator_type="cost_estimator")
DFM_REF = "DiffGDM_MVC"
RESGATED = "DFM_ResGatedGNN"
DFM_SPEC = ("discretFlow", "AGNNConv", real.PAIRED_CHECKPOINT_SHA256)
EXTRA10_SHA256 = "69f423469b5c08c802125a25d9ebcd8c00e158a86b0e33955e7c6969f09a372b"


def parameters(kind, mvc, ratio=.5):
    if not mvc:
        return PARAM
    params = dict(MVC, rewrite_ratio=ratio)
    if kind == "gaussian":
        return dict(params, predictor_type="diffusion_sampling", corrector_type="no_corrector")
    return dict(params, use_tag=True) if kind == "discretFlow" else params


def guide_params(guide, ratio):
    if guide not in cache.GUIDES:
        raise ValueError(guide)
    return dict(parameters(DFM_SPEC[0], True, ratio), infer_direction=guide, guided_model_path=cache.GUIDE_DIR)


def infer(weights, name, g, graph, seed, route, *, mvc=False, ratio=.5, guide=None):
    """Reset RNG before model construction, as in both original evaluators."""
    if guide and (mvc or name != "DiffGDM_" + guide):
        raise ValueError("Ambiguous structural guide")
    guided = mvc or guide is not None
    kind, conv, digest = DFM_SPEC if name in (DFM_REF, "DiffGDM_base") or guide else MODELS[name]
    if real._paired_sha(weights) != digest:
        raise ValueError(f"Unexpected checkpoint: {name}")
    mm.seed_torch(seed)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    params = guide_params(guide, ratio) if guide else parameters(kind, mvc, ratio)
    hp = dict(state["net_param"], **params, device=torch.device("cuda"))
    if (hp["diffusion_type"], hp["GNNEncoder_param"]["gconv"]) != (kind, conv):
        raise ValueError(f"Unexpected network type: {name}")
    model = mm.diffusion_models(hp["task_model"], hp)
    if mvc and (not model.rewrite or model.infer_direction != "MVC"
                or model.rewrite_ratio != ratio or model.rewrite_steps != 6
                or model.inference_diffusion_steps != 20
                or model.infer_direction_params["MVC_P"] != 1000):
        raise ValueError(f"Incorrect MVC settings: {name}")
    weights_dict = state["state_dict"]
    if guide:
        # The predictor has a separate checkpoint; require an exact match for both modules.
        predictor = cache.MODEL / cache.GUIDE_DIR / (guide + "_metrics_model_trained")
        if real._paired_sha(predictor) != real.PAIRED_GUIDE_SHA256[guide] or model.infer_direction != guide:
            raise ValueError("Unexpected guide: " + guide)
        extra = torch.load(predictor, map_location="cpu", weights_only=True)["state_dict"]
        weights_dict = {**weights_dict, **{"guided_model." + k: v for k, v in extra.items()}}
    model.load_state_dict(weights_dict, strict=True)
    model.cuda().eval()
    if guided:
        model.requires_grad_(False)
        model.mvc_checks = [0, 0]
        model.model.mvc_checkpoint = 2 * g.number_of_edges() * hp["parallel_sampling"] >= 400000
    if kind == "gaussian" and model.inference_trick != "ddim":
        raise ValueError("Expected the 20-step DDIM sampler")
    data = mm.to_gnngraph(g, graph, "None").cuda()
    # CUDA neighbour sums can otherwise change the sampled states even with a fixed seed.
    previous = torch.get_deterministic_debug_mode()
    if name == RESGATED:
        torch.use_deterministic_algorithms(True)
    try:
        if route == "decycle":
            samples = model.decode_step(data, hp["device"], ablation_candidates=True)
        else:
            samples, _ = model.heatmap_pred_step(data, hp["device"], ablation_mvc=mvc)
    finally:
        if name == RESGATED:
            torch.set_deterministic_debug_mode(previous)
    scores = np.asarray(samples)
    valid_counts = (range(1, 8) if route == "decycle" else (30,)) if guided else (8,)
    if scores.ndim != 2 or len(scores) not in valid_counts or scores.shape[1] != len(g) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid candidate scores: {scores.shape}")
    if guided and (model.mvc_checks[0] != hp["rewrite_steps"] * int(hp["inference_diffusion_steps"] * ratio)
                or not 0 < model.mvc_checks[1] <= model.mvc_checks[0]):
        raise ValueError(f"Missing or ineffective {guide or 'MVC'} updates: {model.mvc_checks}")
    if guided:
        return scores, data.cpu(), model.mvc_checks
    return scores, data.cpu()


def trial(weights, name, g, graph, seed, route, *, mvc=False, ratio=.5, guide=None):
    n = len(g)
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 4*n+1000))
    row = dict(node_count=n, threshold=(n+99)//100)
    scores, data, *details = infer(weights, name, g, graph, seed, route, mvc=mvc, ratio=ratio, guide=guide)
    if mvc or guide is not None:
        checks, = details
        row.update(guided_steps=checks[0], changed_steps=checks[1], candidate_count=len(scores))
    if route == "decycle":
        solutions = [mm.fvs_decode_np_fast(x, data) for x in scores]
        fvs = np.flatnonzero(min(solutions, key=np.sum)).tolist()
        mm.seed_torch(seed)
        final, cuts = mm.break_rein(g.copy(), fvs.copy(), row["threshold"], True)
        cuts = list(map(int, cuts))
        row.update(raw_fvs_nodes=fvs, treebreak_nodes=cuts, before_reinsertion=fvs+cuts)
    else:
        final = mm.direct_from_scores(g, scores.mean(axis=0), 1, True, row)
        ranking = real._paired_nodes(row["ranking"], n, "ranking")
        if len(ranking) != n or row["before_reinsertion"] != ranking[:len(row["before_reinsertion"])]:
            raise ValueError("Direct removal does not follow the predicted ranking")
    final = real._paired_nodes(list(map(int, final)), n, "final")
    pre = real._paired_nodes(row["before_reinsertion"], n, "before reinsertion")
    if not set(final).issubset(pre):
        raise ValueError("Unexpected node after reinsertion")
    if route == "decycle":
        row.update(real._paired_metrics(g, fvs, final))
    else:
        residual = g.copy()
        residual.remove_nodes_from(final)
        row.update(final_lcc=max(map(len, nx.connected_components(residual)), default=0))
        if row["final_lcc"] > row["threshold"]:
            raise ValueError("Direct result exceeds the dismantling threshold")
    row.update(remove_nodes=final, cfn=len(final)/n)
    return row



def configuration(method, digest, route):
    label = method.removeprefix('DiffGDM_')
    guide = label if label in cache.GUIDES else None
    kind, _, ckpt = MODELS[method] if method in MODELS else DFM_SPEC
    sampler = 'ddim' if kind == 'gaussian' else method.split('_')[0] if method in MODELS else 'DFM'
    direct = route == 'direct'
    cfg = dict(graph_sha256=digest, target=1, reinsertion=True,
               checkpoint=ckpt, sampler=sampler, init='normal',
               infer_param=parameters(kind, label != 'base'),
               decoder='direct_mean' if direct else 'fvs_decode_np_fast',
               guidance='none' if label == 'base' else 'mvc_rewrite_v1',
               stop='LCC < C' if direct else 'LCC <= C')
    if guide:
        cfg.update(infer_param=guide_params(guide, .5), guidance=guide,
                   predictor=real.PAIRED_GUIDE_SHA256[guide])
    return cfg


def evaluate(method, path, seed, route, root, extra=False):
    started = perf_counter()
    cfg = configuration(method, real._paired_sha(path), route)
    key = ('real_extra10' if extra else 'real_all', method, seed, path.stem, route, cfg)
    if method in MODELS:
        root = root/'ablation/mvc_05'
    row = cache.read_result(*key, root=root)
    if row is not None:
        return row
    # cuBLAS reads this at the first CUDA call, possibly for an earlier ablation.
    if method == RESGATED:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expose one CUDA device for inference')
    model = method if method in MODELS else 'DiffGDM'
    weights = cache.MODEL/'method/modelGym/trained_models'/model/model
    g = real.read_real_network(str(path))
    guide = cfg['guidance'] if 'predictor' in cfg else None
    row = trial(weights, method, g, path.stem, seed, route, mvc=cfg['guidance']=='mvc_rewrite_v1',
                ratio=.5, guide=guide)
    if method == RESGATED:
        row['deterministic'] = True
    if route == 'direct':
        row['stop_rule'] = 'LCC<C'
    torch.cuda.synchronize()
    row["task_seconds"] = perf_counter()-started
    cache.save_result(*key, row, root=root)
    if cache.read_result(*key, root=root)['remove_nodes'] != row['remove_nodes']:
        raise ValueError(f'Failed to save {key[:5]}')
    torch.cuda.empty_cache()
    return row

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=cache.result_path, default=cache.ROOT)
    parser.add_argument('--graphs', nargs='+')
    parser.add_argument('--seeds', type=int, nargs='+', choices=SEEDS, default=SEEDS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--guides', nargs='+', choices=('base','MVC',*cache.GUIDES))
    group.add_argument('--mvc-05', action='store_true', help='Table 3: four alternative checkpoints')
    parser.add_argument('--ablation', choices=MODELS, help='Run only this checkpoint with --mvc-05')
    parser.add_argument('--extra10', action='store_true')
    parser.add_argument('--decycle-only', action='store_true')
    args = parser.parse_args()
    if args.ablation and not args.mvc_05:
        parser.error('--ablation requires --mvc-05')
    if args.extra10 and args.mvc_05:
        parser.error('Table 3 uses the original 27 networks.')
    folder = 'dataset_real_extra10' if args.extra10 else 'dataset_real_all'
    paths = {p.stem:p for p in sorted((cache.MODEL/'dataset'/folder).glob('*.graphml'))}
    if not paths or set(args.graphs or []) - paths.keys():
        parser.error('Unknown network or missing dataset')
    routes = ['decycle'] if args.decycle_only or args.mvc_05 or args.extra10 else ROUTES
    methods = MODELS if args.mvc_05 else ['DiffGDM_'+h for h in (args.guides or ('base','MVC',*cache.GUIDES))]
    if args.ablation:
        methods = [args.ablation]
    if RESGATED in methods:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for graph in args.graphs or paths:
        for seed in args.seeds:
            for method in methods:
                for route in (('decycle',) if method == 'DiffGDM_base' else routes):
                    result = evaluate(method, paths[graph], seed, route, args.output, args.extra10)
                    print(graph, seed, method, route, len(result['remove_nodes']), flush=True)


if __name__ == '__main__':
    main()
