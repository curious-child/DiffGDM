"""Draw the numbered figures from the submitted per-graph observations."""
import argparse
from pathlib import Path
import sys
import shutil
from statistics import mean
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'model_test'))
from paper_results import ROOT as DATA, read, real_comparison, synthetic_comparison
from result_cache import result_path
from analysis_visi import LCC_size_removed_nodes as vis
from scalability_results import scale_summary

NAMES = dict(zip([str(j) for j in range(1,10)]+['S1','S2','S3','S4'],[
    'exact_fvs','model_framework','synth_dismantling','real_dismantle_decycling',
    'toy_model','DiFFGDM_direction_dismantling','topology_gain','ThresholdCFN',
    'runtime_memory_record','training_loss_performance','Rewrite_steps_convergence',
    'dismantle_model_sensitivity','AUC_direction_dismantling']))


def er_points():
    archive = read(DATA/'sensitivity/er100.json')
    n, deleted = archive['N'], archive['deleted']
    points = []
    panels = dict(r='rounds',a='rewrite',b='steps',c='gdim',d='nlayers')
    deleted['steps_20'] = deleted['rewrite_7']
    for k,prefix in panels.items():
        values = sorted(int(key.split('_')[1]) for key in deleted if key.startswith(prefix+'_'))
        for x in values:
            runs = deleted[f'{prefix}_{x}']
            if set(n)!=set(runs) or any(len(v)!=5 for v in runs.values()):
                raise ValueError((prefix,x))
            y = [mean(runs[g][s]/n[g] for g in n) for s in range(5)]
            points.append(dict(panel=k,value=x/10 if k=='a' else x,seed_means=y))
    return dict(graphs_per_seed=len(n),seeds=archive['seeds'],points=points)


def er_sensitivity(number, data):
    """S2/S3: one observation per inference seed, averaged over the same ER graphs."""
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator
    import numpy as np
    if data['graphs_per_seed'] != 100 or data['seeds'] != list(range(123, 128)):
        raise ValueError('Expected 100 ER graphs for each of seeds 123-127')
    labels = dict(r='Rewrite iterations', a='Rewrite ratio', b='Denoising steps',
                  c='Hidden dimension', d='GNN layers')
    if number == 'S2':
        fig, ax = plt.subplots(figsize=(5.5, 2.89))
        axes = [('r', ax)]
        fig.subplots_adjust(left=.142, right=.974, top=.945, bottom=.18)
    else:
        fig, grid = plt.subplots(2, 2, figsize=(7.2, 5.05))
        axes = zip('abcd', grid.flat)
        fig.subplots_adjust(left=.115, right=.982, top=.955, bottom=.108, hspace=.46, wspace=.37)
    for key, ax in axes:
        points = [p for p in data['points'] if p['panel'] == key]
        x = [p['value'] for p in points]
        y = 100 * np.asarray([p['seed_means'] for p in points])
        if y.shape != (dict(r=9, a=8, b=7, c=8, d=8)[key], 5) or not np.isfinite(y).all():
            raise ValueError('Incomplete ER sensitivity panel: ' + key)
        mean, sd = y.mean(axis=1), y.std(axis=1, ddof=1)
        ax.plot(x, mean, 'o-', lw=1.45, color='#2878A3', ms=3.6, markeredgewidth=0, zorder=3)
        ax.fill_between(x, mean-sd, mean+sd, color='#2878A3', alpha=.18, lw=0)
        ax.set(xticks=x, xlabel=labels[key], ylabel='CFN (%)')
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 4, 5, 10]))
        ax.margins(x=.042, y=.09)
        if key != 'r':
            ax.text(-.215, 1.075, key, transform=ax.transAxes, fontsize=11,
                    fontweight='bold', va='top', ha='left')
    return fig

def training_curve(trace):
    # Axes in points, preserving the final manuscript's plot and label positions.
    w,h = 468.8,337.6
    fig = plt.figure(figsize=(w/72,h/72))
    ax = fig.add_axes([44.61/w,40.76/h,411.23/w,285.08/h])
    for key, label, color in [('train_scores','Training','red'),('val_scores','Validation','skyblue')]:
        ax.plot(trace['epoch'],trace[key],color=color,label=label)
    ax.legend(labelcolor='blue')
    fig.text(250.225/w,7/h,'Epoch',ha='center',color='blue',fontsize=13)
    fig.text(13/w,183.3/h,'Loss',rotation=90,va='center',ha='right',color='blue',fontsize=13)
    return fig


def draw(i):
    if i=='3':
        return vis.draw_verified_synthetic_comparison(synthetic_comparison())
    if i=='4':
        from real_comparison import draw_main
        return draw_main()
    if i=='6':
        return vis.draw_verified_guidance_comparison(real_comparison(True))
    if i=='7':
        from topology_gain import draw as topology
        return topology()
    if i=='8':
        from threshold_figure import draw as thresholds, read_data
        return thresholds(read_data())
    if i=='9':
        return vis.draw_relative_resource_comparison(scale_summary()[0])
    if i=='S1':
        trace = read(DATA/'training/figure_s1_record_scores.json')
        if len(trace['epoch'])!=400:
            raise ValueError('Expected 400 epochs')
        return training_curve(trace)
    if i in ('S2','S3'):
        return er_sensitivity(i,er_points())
    if i=='S4':
        from decycling_dismantling_analysis import plt_graph_auc_analysis
        return plt_graph_auc_analysis()
    raise ValueError(i)


def render(i, directory, overwrite=False, png=False):
    dest = directory/(NAMES[i]+'.pdf')
    if dest.exists() and not overwrite:
        raise FileExistsError(dest)
    if i=='1':
        import exact_fvs
        exact_fvs.draw(exact_fvs.verify(),dest)
    elif i in ('2','5'):
        if i=='5':
            from toy_model_analysis import verify
            verify()
        shutil.copyfile(DATA/('training' if i=='2' else 'toy_network')/dest.name,dest)
    else:
        if i in ('S2','S3'):
            mpl.rcParams.update({'font.size':9.5,'xtick.labelsize':8.8,'ytick.labelsize':8.8,
                'axes.spines.right':False,'axes.spines.top':False,'xtick.major.size':3.1,'ytick.major.size':3.1})
        if i=='S1':
            mpl.rcParams.update({'font.size':12})
        fig = draw(i)
        if i=='3':
            w,h = 513.1116,457.471915
            fig.set_size_inches(w/72,h/72)
            for ax,y in zip(fig.axes,(251.91125,36.73125)):
                ax.set_position([44.1416/w,y/h,461.77/w,184.652/h])
        bbox = None
        fig.savefig(dest,bbox_inches=bbox,metadata={'CreationDate':None,'ModDate':None})
        if png:
            fig.savefig(dest.with_suffix('.png'),dpi=300,bbox_inches=bbox)
        plt.close(fig)
    print(i,dest.name,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    select = p.add_mutually_exclusive_group(required=True)
    select.add_argument('--paper-all',action='store_true')
    select.add_argument('--paper-figures',nargs='+',choices=NAMES)
    p.add_argument('--manuscript', action='store_true',help='The revised manuscript is now the default.')
    p.add_argument('--output-dir',type=result_path,default=DATA/'figures')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--png', action='store_true')
    args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for i in (args.paper_figures or NAMES):
        with mpl.rc_context({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
                             'pdf.fonttype':42,'text.usetex':False,'font.size':10}):
            render(i,args.output_dir,args.overwrite,args.png)


if __name__=='__main__':
    main()
