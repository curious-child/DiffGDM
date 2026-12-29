"""Figure 8. Compute each seed's best deletion count separately at each threshold."""
import csv
import math
import statistics as st
from collections import defaultdict
from itertools import accumulate
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from paper_results import paired05, read, ROOT, GUIDES05

DATA = ROOT/'multi_threshold'
LEVELS = (.5, 1, 2, 5)
COLUMNS = [('decycle', m) for m in ('DiffGDM','DiffGDM_ens','BPD','MinSum','Random-Decycle')] + [
    ('direct', m) for m in ('DiffGDM','DiffGDM_ens','GDM','HB','Random_direct')]


def counts05(route):
    """Final deletion counts: original 27 graphs, rewrite 0.5, six rewrites, 20 steps."""
    counts = {}
    with (DATA/f'ratio05/{route}.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            key = float(row['c_percent']), row['network'], row['seed']
            runs = [int(row[g]) for g in GUIDES05]
            if key in counts or min(runs)<0 or max(runs)>int(row['N']):
                raise ValueError(key)
            counts[key] = dict(N=int(row['N']), DiffGDM=runs[0], DiffGDM_ens=min(runs))
    if len(counts)!=27*5*len(LEVELS):
        raise ValueError(f'Incomplete {route} counts')
    return counts


def read_data():
    samples = defaultdict(dict)
    nets = paired05()['networks']
    controls = read(DATA/'baselines.json.gz')
    for route in ('direct','decycle'):
        for (x,g,s),row in counts05(route).items():
            n = nets[g]['n']
            if n != row['N']:
                raise ValueError(g)
            for m,h in [('DiffGDM','MVC'),('DiffGDM_ens','ens')]:
                if x==1 and row[m]!=nets[g]['runs'][s][h][route]:
                    raise ValueError((g,s,route,h))
                samples[x,route,m,g][s] = 100*(row[m]/n)
    for g,methods in controls.items():
        for m,rows in methods.items():
            for seed,r in rows.items():
                route = 'direct' if 'ranking' in r else 'decycle'
                for x in LEVELS:
                    k = len(r[str(round(x*10))]['remove_nodes'])
                    samples[x,route,m,g]['' if seed=='None' else seed] = 100*(k/nets[g]['n'])
    sizes = set(nets)
    if len(samples)!=1080:
        raise ValueError('Expected 27 networks × 4 thresholds × 10 methods')
    matrix = []
    for x in LEVELS:
        row = []
        for route,m in COLUMNS:
            values = [samples[x,route,m,g] for g in sorted(sizes)]
            fixed = m in ('BPD','MinSum','GDM','HB')
            seeds = {''} if fixed else {'123','124','125','126','127'}
            if any(v.keys()!=seeds for v in values):
                raise ValueError((x,route,m))
            mean = st.mean(st.mean(v.values()) for v in values)
            sd = None if fixed else math.sqrt(st.mean(st.variance(v.values()) for v in values))
            row.append((mean,sd))
        matrix.append(row)
    return matrix


def draw(matrix):
    height = 44
    fig = plt.figure(figsize=(182/25.4,height/25.4),dpi=170)
    ax = fig.add_axes([.004,.624/height,.992,(height-1.248)/height])
    edge = list(accumulate([0,46,50,64,31,39,66,50,64,32,27,62]))
    mid = [(a+b)/2 for a,b in zip(edge,edge[1:])]
    # Retain the original data-row pitch and remove 4 mm from the two header rows only.
    header = 2 - 4/(46.752/6)
    ax.set(xlim=(0,edge[-1]),ylim=(header+4,0))
    ax.set_axis_off()
    ink = '#16334A'
    labels = []

    def cell(j,y,label,size=8,bold=False,color=ink):
        t = ax.text(mid[j],y,label,ha='center',va='center',fontsize=size,color=color,
                    weight='bold' if bold else 'normal')
        labels.append((j,t))

    def fill(left,right,y,h,fc):
        ax.add_patch(Rectangle((left,y),right-left,h,fc=fc,ec='none',zorder=0))

    fill(0,edge[-1],0,header,'#EDF3F7')
    cell(0,header/2,'Threshold',7.5,True)
    for start,end,title in [(1,6,'Decycling-based removal'),(6,11,'Direct removal')]:
        ax.text((edge[start]+edge[end])/2,.49*header/2,title,weight='bold',fontsize=8.7,ha='center',va='center',color=ink)
        ax.hlines(header/2,edge[start]+2,edge[end]-2,color='#A8C0CF',lw=.55)
    for j,(_,m) in enumerate(COLUMNS,1):
        cell(j,.75*header,m,7.45)
    for i,(x,row) in enumerate(zip(LEVELS,matrix)):
        y = header+i
        if i%2:
            fill(0,edge[-1],y,1,'#F6F9FB')
        cell(0,y+.5,f'{x:g}%',8.2,True)
        for j,(value,sd) in enumerate(row,1):
            rank = 1+sum(v<value for v,_ in row)
            if rank<=2:
                fill(edge[j]+.45,edge[j+1]-.45,y+.024,.952,'#176990' if rank==1 else '#CBE6F2')
                print(f'{x:g}%  {rank}: {COLUMNS[j-1]} {value:.2f}')
            color = 'white' if rank==1 else ink
            cell(j,y+(.50 if sd is None else .30),f'{value:.2f}',8.3,rank<=2,color)
            if sd is not None:
                cell(j,y+.72,f'± {sd:.2f}',7.25,False,color)
    ax.hlines([0,header,header+4],0,edge[-1],color='#799BAF',lw=.72,clip_on=False)
    ax.vlines([edge[1],edge[6]],0,header+4,color='#A7BFCF',lw=.55)
    fig.canvas.draw()
    for j,t in labels:
        box = t.get_window_extent().transformed(ax.transData.inverted())
        if box.x0<edge[j] or box.x1>edge[j+1]:
            raise ValueError('Label too wide: '+t.get_text())
    return fig
