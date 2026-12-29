"""Generate the original synthetic-graph predictions and reuse recorded random draws."""
import argparse
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter
import networkx as nx
import numpy as np

from real_seed_variance import read_real_network, _paired_sha
from paper_results import ROOT, MODEL, read
from result_cache import GUIDE_DIR, result_path
from scale_postprocessing import GUIDES, measure

PARAM = dict(parallel_sampling=1,sequential_sampling=2,rewrite=True,rewrite_steps=6,
             rewrite_ratio=.7,inference_diffusion_steps=20,use_tag=True,
             gradient_estimator_type='cost_estimator',target_weight=1,MVC_P=1000,
             guided_model_path=GUIDE_DIR, diffusion_type='discretFlow')


def random_decycle(g, saved):
    from method.modelGym import models
    if saved is not None:
        np.random.set_state((saved['algorithm'],np.asarray(saved['keys'],dtype=np.uint32),
                             saved['position'],saved['has_gauss'],saved['cached_gaussian']))
    algo, keys, pos, gauss, cached = np.random.get_state()
    row = dict(rng_before=dict(algorithm=algo,keys=keys.tolist(),position=pos,
                               has_gauss=gauss,cached_gaussian=cached))
    final,_ = models.Random_decycle_dismantle(g,1,'Random-Decycle',result_record=row)
    row['remove_nodes'] = list(map(int,final))
    return row


def decode(g, name, scale):
    from method.modelGym import models
    record = {}
    params = dict(PARAM,infer_direction='MVC') if scale else dict(rewrite=False,parallel_sampling=4)
    final,_ = models.modelGym_decycle2dismantle_evaluation(g,1,'DiffGDM',name,
                                                          infer_param=params,result_record=record)
    return dict(raw_fvs_nodes=record['raw_fvs_nodes'],remove_nodes=list(map(int,final)))


def ensemble(g, name):
    from method.modelGym import models
    audit = {}
    final,_ = models.DiffGDM_ensemble_evaluation(
        g,1,graph_name=name,models_REIN=True,infer_param=PARAM.copy(),postprocess='decycle',
        ensemble_workers=2,ensemble_directions=list(GUIDES),ensemble_audit=audit,
        ensemble_fixed_waves=[['MVC'],['LCC','GCC'],['ACC','Density']])
    fields = ('raw_fvs_nodes','final_nodes','postprocess_seconds','inference_started',
              'inference_finished','external_decode_seconds')
    branches = {b['direction']:{k:b[k] for k in fields} for b in audit['branches']}
    win = min(GUIDES,key=lambda h:len(branches[h]['final_nodes']))
    if set(branches[win]['final_nodes'])!=set(final):
        raise ValueError('Ensemble selection')
    return {h:branches[h] for h in GUIDES}


def validate(g, row):
    for key in ('raw_fvs_nodes','remove_nodes'):
        v = row[key]
        if len(set(v))!=len(v) or not set(v)<=set(g):
            raise ValueError(key)
        rem = g.copy()
        rem.remove_nodes_from(v)
        if key=='raw_fvs_nodes' and rem and not nx.is_forest(rem):
            raise ValueError('Invalid FVS')
        if key=='remove_nodes' and max(map(len,nx.connected_components(rem)),default=0)>max(2,(len(g)+99)//100):
            raise ValueError('Invalid final LCC')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graphs',nargs='+')
    parser.add_argument('--scale',action='store_true')
    parser.add_argument('--output',type=result_path,default=ROOT)
    parser.add_argument('--methods',nargs='+',choices=['DiffGDM','DiffGDM_ens','Random-Decycle','MinSum','BPD','CoreHD'])
    parser.add_argument('--native-input',type=Path,help='FVS export from extra10_fvs.py')
    args = parser.parse_args()
    scale = args.scale
    directory = 'dataset_synth_size' if scale else 'dataset_synth'
    rel = 'scalability/records.json.gz' if scale else 'synthetic/comparison.json.gz'
    dest = args.output/rel
    current = read(dest) if dest.exists() else {}
    ref = current
    if dest.resolve() != (ROOT/rel).resolve() and (ROOT/rel).exists():
        ref = read(ROOT/rel)
    output = current if scale else current.setdefault('graphs',{})
    methods = args.methods or (['DiffGDM','Random-Decycle']+(['DiffGDM_ens'] if scale else []))
    native = read(args.native_input) if args.native_input else {}
    if not scale and 'DiffGDM_ens' in methods:
        parser.error('The synthetic comparison has no ensemble.')
    graphs = {p.stem:p for p in (MODEL/'dataset'/directory).glob('*.graphml')}
    if not graphs or set(args.graphs or [])-graphs.keys():
        parser.error('Missing dataset or network')
    if not scale:
        current['family_graphs'] = {h:sorted(g for g in graphs if g.startswith(prefix))
                                    for h,prefix in [('BA','barabasi'),('ER','gnp'),('WS','ws_'),('PL','static')]}
        if sum(map(len,current['family_graphs'].values()))!=len(graphs):
            raise ValueError('Unknown synthetic family')
        ref = ref.get('graphs',{})
    dest.parent.mkdir(exist_ok=True,parents=True)
    keys = {'DiffGDM':'DiffGDM_deleted','Random-Decycle':'random','DiffGDM_ens':'branches'} if scale else {}
    for name in args.graphs or sorted(graphs):
        row = output.setdefault(name,{})
        missing = [m for m in dict.fromkeys(methods) if keys.get(m,m) not in row]
        if not missing:
            print(name,'cached',flush=True)
            continue
        path = graphs[name]
        g = read_real_network(str(path))
        sys.setrecursionlimit(max(4*len(g)+1000,sys.getrecursionlimit()))
        identity = (dict(n=len(g),sha256=_paired_sha(path),scale=int(name.split('size_')[1].split('-')[0]))
                    if scale else dict(node_count=len(g)))
        if row and any(row.get(k)!=v for k,v in identity.items()):
            raise ValueError(f'{name}: graph changed')
        row.update(identity)
        for m in missing:
            if m in ('MinSum','BPD','CoreHD'):
                from extra10_baselines import run_fvs,postprocess
                started = perf_counter()
                if m=='CoreHD':
                    record = run_fvs(g,m,123)
                else:
                    export = native.get(name,{}).get(m,{}).get('None')
                    if export is None:
                        if scale or not ref.get(name,{}).get(m,{}).get('raw_fvs_nodes'):
                            raise ValueError(f'{name} {m}: missing FVS; supply --native-input')
                        export = ref[name][m]
                    record = postprocess(g,export['raw_fvs_nodes'],m,(len(g)+99)//100)
                elapsed = perf_counter()-started
                validate(g,record)
                if scale:
                    row[m] = dict(deleted=len(record['remove_nodes']),seconds=elapsed+(
                        0 if m=='CoreHD' else export['solve_seconds']))
                else:
                    row[m] = {k:record[k] for k in ('raw_fvs_nodes','remove_nodes')}
                print(name,m,row[m]['deleted'] if scale else len(row[m]['remove_nodes']))
            elif m=='Random-Decycle':
                key = keys.get(m,m)
                row[key] = random_decycle(g,ref.get(name,{}).get(key,{}).get('rng_before'))
                validate(g,row[key])
                print(name,m,len(row[key]['remove_nodes']))
            elif m=='DiffGDM':
                key = keys.get(m,m)
                result = decode(g,name,scale)
                validate(g,result)
                row[key] = len(result['remove_nodes']) if scale else result
                print(name,m,row[key] if scale else len(row[key]['remove_nodes']))
            else:
                branches = ensemble(g,name)
                duration = measure([(name,path,len(g),branches)])
                row.update(branches=branches,postprocess_seconds=duration[name])
                print(name,m,[len(v['final_nodes']) for v in branches.values()])
        tmp = dest.with_suffix('.tmp')
        with gzip.open(tmp,'wt') as stream:
            json.dump(current,stream,separators=(',',':'),allow_nan=False)
        tmp.replace(dest)


if __name__=='__main__':
    main()
