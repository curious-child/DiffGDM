"""Paper cohorts: raw branch records are shared by all real-network panels."""
from functools import lru_cache
import gzip
import json
from pathlib import Path
from statistics import mean, variance
import warnings
from ablation_table import SEEDS, GUIDES05
import real_seed_variance as real
from result_cache import MODEL, ROOT, _validate


def read(path):
    if path.suffix == '.gz':
        with gzip.open(path) as f:
            return json.load(f)
    return json.loads(path.read_bytes())


def original_lists(name, synthetic=False):
    tag = 'synth_' if synthetic else ''
    return read(MODEL/'method'/name/(tag+'findernd_step0.01_t1_graph_dismantle.json'))


def winner(branches, route):
    return min(GUIDES05, key=lambda h: branches[h][route])


@lru_cache(maxsize=2)
def paired05(extra=False):
    folder = 'real_world_extra10' if extra else 'real_world'
    graphs = MODEL/'dataset'/('dataset_real_extra10' if extra else 'dataset_real_all')
    inputs = sorted(graphs.glob('*.graphml')) if extra else real._paired_graph_files(MODEL)
    records = {p.stem: dict(sha256=real._paired_sha(p), runs={}) for p in inputs}
    if len(inputs) != (10 if extra else 27):
        raise ValueError('Incorrect number of networks')
    for s in SEEDS:
        for h in (*GUIDES05, 'base'):
            m = 'DiffGDM_' + h
            doc = read(ROOT/folder/m/f'seed_{s}.json')
            if doc['method'] != m or doc['seed'] != s or doc['results'].keys() != records.keys():
                raise ValueError((folder, m, s))
            for g, net in records.items():
                sample = doc['results'][g]
                n = net.setdefault('n', sample['node_count'])
                run = net['runs'].setdefault(str(s), {})
                val = run[h] = {}
                for route in (('decycle',) if extra or h == 'base' else ('decycle', 'direct')):
                    row = sample[route]
                    cfg = doc['config']['records'][row['config_id']]
                    _validate(row, route, cfg)
                    par = cfg['infer_param']
                    if (cfg['graph_sha256'] != net['sha256'] or row['graph_sha256'] != net['sha256']
                            or cfg['checkpoint'] != real.PAIRED_CHECKPOINT_SHA256 or row['node_count'] != n
                            or cfg['target'] != 1 or not cfg['reinsertion'] or par['inference_diffusion_steps'] != 20
                            or par['rewrite'] != (h != 'base') or h != 'base' and
                            (par['infer_direction'],par['rewrite_ratio'],par['rewrite_steps']) != (h,.5,6)):
                        raise ValueError((g, s, h, route))
                    val[route] = len(row['remove_nodes'])
                    if route == 'decycle':
                        val['fvs'] = len(row['raw_fvs_nodes'])
    for net in records.values():
        for run in net['runs'].values():
            run['ens'] = dict(run[winner(run, 'decycle')])
            if not extra:
                run['ens']['direct'] = run[winner(run, 'direct')]['direct']
    return dict(networks=records, seeds=list(SEEDS), threshold_percent=1)


main = {'a':['MinSum','BPD','CoreHD','GFD','T2T-FVS','DiffGDM'],
        'b':['MinSum','BPD','CoreHD','GFD','T2T_decycle','DiffGDM','DiffGDM_ens'],
        'c':['HB+R','DomiRank','GND','DCRS+R','SPR+R','GDM','T2T_direct','DiffGDM']}
extra = {'a':['CoreGQN','Random-Decycle','DiffGDM'],
         'b':['CoreGQN','Random-Decycle','DiffGDM'],
         'c':['HD+R','HDA','CI','FINDER','NIRM','Random_direct','DiffGDM']}
columns = {'a':'fvs','b':'decycle','c':'direct'}
order = ('MVC','NC','LCC','Density','GE','ACC','GCC','base')


def _check_deletions(dataset, name, method, n, removed, fvs=None):
    """Check the archived sets on the processed graph without running a solver."""
    import igraph as ig
    label = f'{method} on {name}'
    path = MODEL/'dataset'/dataset/(name+'.graphml')
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Could not add vertex ids', category=RuntimeWarning)
        graph = ig.Graph.Read_GraphML(str(path))
    if graph.is_directed():
        graph.to_undirected(mode='collapse')
    graph.simplify()
    graph.delete_vertices([v for v, degree in enumerate(graph.degree()) if not degree])
    if graph.vcount() != n:
        raise ValueError(f'{label}: node count mismatch')
    if dataset == 'dataset_synth':
        forest = graph.copy()
        forest.delete_vertices(real._paired_nodes(fvs, n, label+' FVS'))
        if forest.ecount() != forest.vcount() - len(forest.connected_components()):
            raise ValueError(f'{label}: invalid FVS')
    graph.delete_vertices(real._paired_nodes(removed, n, label+' deletion set'))
    cap = (n+99)//100
    if dataset == 'dataset_synth':
        cap = max(2, cap)
    if max(graph.connected_components().sizes(), default=0) > cap:
        raise ValueError(f'{label}: final LCC exceeds {cap}')


def fixed_controls():
    rows = read(ROOT/'real_world/baselines.json.gz')
    multi = read(ROOT/'multi_threshold/baselines.json.gz')
    finder, core = map(original_lists, ('FINDER', 'CoreGQN'))
    result = {}
    for g, entry in rows.items():
        n = entry['node_count']
        cv = core[g+'.graphml']
        values = result[g] = {'a': {}, 'b': {}, 'c': {}}
        for m in ('MinSum','BPD'):
            r = multi[g][m]['None']
            values['a'][m] = len(r['raw_fvs_nodes'])/n
            values['b'][m] = len(r['10']['remove_nodes'])/n
        for m in ('CoreHD','T2T_decycle'):
            r = entry[m]
            values['a'][m.replace('_decycle','-FVS')] = len(r['raw_fvs_nodes'])/n
            values['b'][m] = len(r['remove_nodes'])/n if 'remove_nodes' in r else r['deleted']/n
        for k, field in (('a','fvs'), ('b','deleted')):
            values[k]['GFD'] = entry['GFD'][field]/entry['GFD']['node_count']
        values['a']['CoreGQN'] = len(cv['decycle_list'])/n
        values['b']['CoreGQN'] = len(cv['nodelist'])/n
        values['c']['FINDER'] = len(finder[g+'.graphml']['nodelist'])/n
        for m in ('HD+R','GND','HDA','DCRS+R','SPR+R','NIRM','CI','T2T_direct','DomiRank'):
            r = entry[m.removesuffix('+R')]
            if m == 'DomiRank':
                # Older archives may store repeated occurrences of the same vertex.
                nodes = r['remove_nodes'] if 'remove_nodes' in r else list(dict.fromkeys(r['deletion_sequence']))
                _check_deletions('dataset_real_all', g, m, n, nodes)
                k = len(nodes)
            else:
                k = len(r['remove_nodes']) if 'remove_nodes' in r else r['deleted']
            values['c'][m] = k/n
        for m in ('HB','GDM'):
            values['c'][m+'+R' if m=='HB' else m] = len(multi[g][m]['None']['10']['remove_nodes'])/n
        for s, run in paired05()['networks'][g]['runs'].items():
            a = multi[g]['Random-Decycle'][s]
            run['Random-Decycle'] = dict(fvs=len(a['raw_fvs_nodes']), decycle=len(a['10']['remove_nodes']))
            run['Random_direct'] = dict(direct=len(multi[g]['Random_direct'][s]['10']['remove_nodes']))
    return result


def real_comparison(guidance=False):
    records = paired05()['networks']
    panels = {}
    controls = {} if guidance else fixed_controls()
    for key in ('ab' if guidance else 'abc'):
        methods = ['DiffGDM_'+h for h in order] if guidance else list(dict.fromkeys(main[key]+extra[key]))
        graph_values = {}
        for g, net in records.items():
            row = graph_values[g] = {}
            for method in methods:
                if method in controls.get(g, {}).get(key, {}):
                    row[method] = dict(mean=controls[g][key][method], seed_num=1)
                else:
                    h = 'MVC' if method == 'DiffGDM' else method.removeprefix('DiffGDM_')
                    v = [r[h][columns[key]]/net['n'] for r in net['runs'].values()]
                    row[method] = dict(mean=mean(v),sd=variance(v)**.5,seed_num=len(v))
        avg = {}
        for m in methods:
            vals = [r[m] for r in graph_values.values()]
            sd = mean(v['sd']**2 for v in vals)**.5 if 'sd' in vals[0] else None
            avg[m] = dict(mean=mean(v['mean'] for v in vals),rms_within_network_sd=sd)
        panels[key] = dict(methods=methods,graph_values=graph_values,average_statistics=avg)
    return dict(graphs=list(records), panels=panels, profile='revision-guidance' if guidance else 'comparison')


def synthetic_comparison():
    payload = read(ROOT/'synthetic/comparison.json.gz')
    core = original_lists('CoreGQN', True)
    methods = ['MinSum','BPD','CoreHD','CoreGQN','DiffGDM','Random-Decycle']
    panels = {}
    for g, data in payload['graphs'].items():
        row = data['MinSum']
        _check_deletions('dataset_synth', g, 'MinSum', data['node_count'],
                         row['remove_nodes'], row['raw_fvs_nodes'])
    for key, field, imported in [('fig2a','raw_fvs_nodes','decycle_list'),('fig2b','remove_nodes','nodelist')]:
        means = {}
        for m in methods:
            values = {}
            for g, data in payload['graphs'].items():
                nodes = core[g+'.graphml'][imported] if m=='CoreGQN' else data[m][field]
                values[g] = len(nodes)/data['node_count']
            means[m] = {f: mean(values[g] for g in names) for f,names in payload['family_graphs'].items()}
        panels[key] = dict(family_means=means)
    return dict(methods=methods, panels=panels, family_graphs=payload['family_graphs'])
