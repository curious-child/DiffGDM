"""Reconstruct Figure 9 and Table S3 from measurements of the original 50 graphs."""
from statistics import mean, pstdev
import math
from paper_results import read, ROOT

METHODS = ['CoreHD','BPD','DiffGDM','MinSum','DiffGDM_ens']
SCALES = [20,200,2000,20000,200000]
WAVES = [('MVC',), ('LCC','GCC'), ('ACC','Density')]


def scale_summary():
    data = read(ROOT/'scalability/records.json.gz')
    groups = [[g for g,r in data.items() if r['scale']==size] for size in SCALES]
    if len(data)!=50 or any(len(g)!=10 for g in groups):
        raise ValueError('Expected ten graphs per scale')
    runtime, cfn, ensemble, random = {}, {}, {'cfn':{},'inference_seconds':{}}, {}
    for g,r in data.items():
        branches = r['branches']
        n = r['n']
        def span(w):
            return (max(branches[h]['inference_finished'] for h in w)
                    - min(branches[h]['inference_started'] for h in w))
        dt = {k:r[k]['seconds'] for k in ('CoreHD','BPD','MinSum')}
        values = {k:r[k]['deleted']/n for k in dt}
        mvc = branches['MVC']
        dt['DiffGDM'] = math.fsum([span(WAVES[0]), mvc['external_decode_seconds'], mvc['postprocess_seconds']])
        # The original four-method experiment recorded its standalone CFNs separately.
        values['CoreDiffGDM'] = r['DiffGDM_deleted']/n
        runtime[g], cfn[g] = dt,values
        ensemble['cfn'][g] = min(len(t['final_nodes']) for t in branches.values())/n
        ensemble['inference_seconds'][g] = math.fsum([sum(map(span,WAVES)),r['postprocess_seconds'],
                                                      math.fsum(v['external_decode_seconds'] for v in branches.values())])
        random[g] = len(r['random']['remove_nodes'])/n

    def stats(values):
        return [(mean(values[g] for g in group),pstdev(values[g] for g in group)) for group in groups]
    table = {'Random-Decycle':(stats(random),None)}
    times, ratios = {},{}
    for m in METHODS:
        key = 'CoreDiffGDM' if m=='DiffGDM' else m
        cf = stats(ensemble['cfn'] if m=='DiffGDM_ens' else {g:r[key] for g,r in cfn.items()})
        tm = stats(ensemble['inference_seconds'] if m=='DiffGDM_ens' else {g:r[m] for g,r in runtime.items()})
        table[m] = cf,tm
        times[m] = [v/tm[0][0] for v,_ in tm]
        ratios[m] = [c/d for (c,_),(d,_) in zip(cf,table['Random-Decycle'][0])]
    return dict(statistics=dict(normalized_cfn=ratios,runtime_relative=times), methods=METHODS,
                scales=SCALES,runtime_records=runtime,cfn_records=cfn,ensemble=ensemble,marker_size_pt=3.8),table
