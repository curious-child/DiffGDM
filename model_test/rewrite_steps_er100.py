"""Figures S2–S3: direct removal and reinsertion on the fixed 100 ER graphs."""
import argparse
import json
import sys
import tempfile

import networkx as nx
import numpy as np
import torch

from method.modelGym import models as mm
from real_seed_variance import read_real_network
from result_cache import MODEL, ROOT, result_path

SEEDS = tuple(range(123,128))
POINTS = [f'{k}_{i}' for k,values in {
    'rounds':range(1,18,2), 'rewrite':range(1,9), 'steps':(5,10,15,25,30,35),
    'gdim':range(16,129,16), 'nlayers':range(2,17,2)
}.items() for i in values]  # steps_20 and rewrite_7 are the same setting.


def predict(point, name, g, seed):
    key, value = point.split('_')
    value = int(value)
    training = key in ('gdim','nlayers')
    if training:
        if str(MODEL.parent/'model_train') not in sys.path:
            sys.path.append(str(MODEL.parent/'model_train'))
        from models.Diffusion_model.diffusion_model import FVSModel
        from models.Diffusion_model.diffusion_gnn_encoder import T2TGNNEncoder
        arch = 'dim%03d'%value if key=='gdim' else 'layers%02d'%value
        label = 'DiffGDM_S3_'+arch
        weights = MODEL/'S3_architecture_grid_search'/label/label
    else:
        weights = MODEL/'method/modelGym/trained_models/DiffGDM/DiffGDM'
    device = torch.device('cuda')
    data = mm.to_gnngraph(g.copy(),name,'None').to(device)
    mm.seed_torch(seed)
    state = torch.load(weights,map_location='cpu',weights_only=True)
    hp = dict(state['net_param'], device=device)
    if training:
        hp["GNNEncoder_param"]["norm_groups"] = 16
        model = FVSModel(net_param=hp,GNNEncoder=T2TGNNEncoder)
    else:
        param = dict(rounds='rewrite_steps',rewrite='rewrite_ratio',steps='inference_diffusion_steps')[key]
        hp[param] = value/10 if key=='rewrite' else value
        model = mm.diffusion_models(hp['task_model'],hp)
    model.to(device)
    model.load_state_dict(state['state_dict'],strict=True)
    model.eval()
    groups = {m.num_groups for m in model.model.modules() if isinstance(m,torch.nn.GroupNorm)}
    if groups!={16 if training else 32} or hp['infer_direction']!='MVC' or not hp['rewrite']:
        raise ValueError(f'Unexpected model for {point}')
    pool,_ = model.heatmap_pred_step(batch=data,device=device)
    scores = np.concatenate([np.asarray(p).reshape(-1) for p in pool]).reshape(-1,len(g))
    if len(scores)!=hp['rewrite_steps']*(hp['parallel_sampling']+1) or not np.isfinite(scores).all():
        raise ValueError('Invalid score matrix')
    before = mm.direct_from_scores(g,scores.mean(axis=0),1,False)
    cap = (len(g)+99)//100
    with tempfile.TemporaryDirectory() as work:
        final = mm.NodeRein(g,before,target=cap,work_dir=work)
    if len(set(final))!=len(final) or not set(final)<=set(before):
        raise ValueError('Invalid reinsertion')
    rest = g.copy()
    rest.remove_nodes_from(final)
    if max(map(len,nx.connected_components(rest)),default=0)>cap:
        raise ValueError('Invalid final LCC')
    return len(final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--points',nargs='+',choices=POINTS,default=POINTS)
    parser.add_argument('--graphs',nargs='+')
    parser.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    parser.add_argument('--output',type=result_path,default=ROOT)
    args = parser.parse_args()
    path = args.output/'sensitivity/er100.json'
    inputs = {p.stem:p for p in (MODEL/'dataset/dataset_synth_large').glob('erdos_renyi_*.graphml')}
    if len(inputs)!=100 or set(args.graphs or [])-inputs.keys():
        parser.error('Unexpected ER graph set.')
    path.parent.mkdir(exist_ok=True,parents=True)
    doc = json.loads(path.read_bytes()) if path.exists() else dict(N={},seeds=list(SEEDS),deleted={})
    if list(SEEDS)!=doc['seeds']:
        raise ValueError('Seed order changed')
    for name in args.graphs or sorted(inputs):
        g = read_real_network(str(inputs[name]))
        if doc['N'].setdefault(name,len(g))!=len(g):
            raise ValueError(name)
        for point in args.points:
            runs = doc['deleted'].setdefault(point,{}).setdefault(name,[None]*len(SEEDS))
            for seed in args.seeds:
                i = SEEDS.index(seed)
                if runs[i] is None:
                    runs[i] = predict(point,name,g,seed)
                    tmp = path.with_suffix('.tmp')
                    tmp.write_text(json.dumps(doc,separators=(',',':')),encoding='utf8')
                    tmp.replace(path)
                print(name,point,seed,runs[i],flush=True)


if __name__=='__main__':
    main()
