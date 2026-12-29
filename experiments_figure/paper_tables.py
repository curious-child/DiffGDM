"""Compute the numerical tables from the same inputs as the paper figures."""
from pathlib import Path
import argparse
import math
from statistics import mean, variance
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'model_test'))
from ablation_table import report_mvc05
from forest_statistics import summarize
from paper_results import real_comparison, extra
from real_seed_variance import PAIRED_GRAPHS
from scalability_results import scale_summary
from topology_gain import additional, properties


def stat(value, sd=None, factor=100):
    return f'{factor*value:.2f}' + (f'±{factor*sd:.2f}' if sd is not None else '')


def tabulate(label, columns, rows):
    print(label, *columns, sep='\t')
    for k, v in rows.items():
        print(k, *v, sep='\t')


def topology():
    topo, med = properties()
    rows = {}
    for g,(cl,cy,n,e,raw_n,raw_e) in topo.items():
        # S1 rounds only original-cohort network sizes. Report the file, not external metadata.
        def size(value):
            return f'{value/1000:.1f}K' if value >= 1000 and g in PAIRED_GRAPHS else str(value)
        group = '/'.join('H' if v>=m else 'L' for v,m in zip((cl,cy),med))
        rows[g] = [size(raw_n),size(raw_e),n,e,stat(cl),stat(cy),group]
    rows['Median (first 27)'] = ['','','','',*map(stat,med),'']
    return rows


def s4():
    for key, panel in real_comparison()['panels'].items():
        rows = {}
        for g,data in list(panel['graph_values'].items())+[('Average',panel['average_statistics'])]:
            rows[g] = [stat(data[h]['mean'],data[h].get('sd',data[h].get('rms_within_network_sd')))
                       for h in extra[key]]
        yield key, extra[key], rows


def s5():
    values = additional()
    headers = ['Random-Decycle','CoreHD','GFD','MinSum','BPD','DiffGDM_base','DiffGDM','DiffGDM_ens']
    for i in range(2):
        rows = {g:[] for g in [*values,'Average']}
        for h in headers:
            col = [v[h][i] for v in values.values()]
            for g,x in zip(values,col):
                rows[g].append(stat(float(mean(x)),math.sqrt(variance(x)) if len(x)>1 else None))
            rms = math.sqrt(mean(map(variance,col))) if len(col[0])>1 else None
            rows['Average'].append(stat(float(mean(map(mean,col))),rms))
        yield ('a','b')[i], headers, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tables',nargs='*',default=['2','3','S1','S3','S4','S5','S6'])
    wanted = parser.parse_args().tables
    if set(wanted)-{'2','3','S1','S3','S4','S5','S6'}:
        parser.error('Unknown experimental table.')
    if 'S1' in wanted:
        tabulate('S1',['N (file)','E (file)','N (processed)','E (processed)','Clustering (%)','Dispersion (%)','Group'],topology())
    if 'S3' in wanted:
        _,table = scale_summary()
        for k,(cf,tm) in table.items():
            print('S3',k,'CFN',*[stat(*v) for v in cf],sep='\t')
            if tm:
                print('S3',k,'Seconds',*[stat(*v,1) for v in tm],sep='\t')
    for name,build in [('S4',s4),('S5',s5)]:
        if name in wanted:
            for panel, headers, rows in build():
                tabulate(name+panel,headers,rows)
    if '3' in wanted:
        report_mvc05()
    if '2' in wanted or 'S6' in wanted:
        table, counts = summarize()
        if '2' in wanted:
            tabulate('2',list(table),{k:[stat(*v[i],1) for v in table.values()]
                                      for i,k in enumerate(['FVS','Small trees','Nodes in small trees','LCC',
                                                            'Additional removals','Reinserted nodes','CFN'])})
        if 'S6' in wanted:
            tabulate('S6',['Decreased','Lower','Unchanged','Higher'],counts)


if __name__=='__main__':
    main()
