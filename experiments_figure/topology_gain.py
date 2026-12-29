"""Topology grouping and paired comparisons (Figure 7, Tables S1 and S5)."""
from statistics import median, mean, variance
from fractions import Fraction as F
from decimal import Decimal, ROUND_HALF_UP
import math
import itertools
import igraph as ig
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from ablation_table import signed_rank_p
from paper_results import read, ROOT, MODEL, fixed_controls, paired05

def additional():
    nets = paired05(True)['networks']
    fixed = read(ROOT/'real_world_extra10/baselines.json.gz')
    values = {}
    for g,net in nets.items():
        n = net['n']
        samples = {m: [(len(r['raw_fvs_nodes']),len(r['remove_nodes'])) for r in rows.values()]
                   for m,rows in fixed[g].items()}
        for m,h in [('DiffGDM_base','base'),('DiffGDM','MVC'),('DiffGDM_ens','ens')]:
            samples[m] = [(r[h]['fvs'],r[h]['decycle']) for r in net['runs'].values()]
        values[g] = {m:[[F(row[i],n) for row in rows] for i in range(2)] for m,rows in samples.items()}
    return values


def properties():
    topo = {}
    nets = paired05()['networks']
    extra = paired05(True)['networks']
    for g,net in (nets | extra).items():
        folder = 'dataset_real_all' if g in nets else 'dataset_real_extra10'
        graph = ig.Graph.Read_GraphML(str(MODEL/'dataset'/folder/(g+'.graphml')))
        input_size = graph.vcount(), graph.ecount()
        graph.to_undirected(mode='collapse')
        graph.simplify()
        graph.delete_vertices([i for i,k in enumerate(graph.degree()) if not k])
        assert graph.vcount()==net['n']
        blocks=[block for block in graph.biconnected_components() if len(block)>=3]
        nodes=set(itertools.chain.from_iterable(blocks))
        dispersion=1-max(map(len,blocks))/len(nodes)
        topo[g]=(float(np.mean(graph.transitivity_local_undirected(mode='zero'))),dispersion,graph.vcount(),graph.ecount(),*input_size)
    return topo, [median(topo[n][j] for n in nets) for j in range(2)]


def draw():
    m = ['DiffGDM','DiffGDM_ens','MinSum','BPD']
    fixed = fixed_controls()
    D, E, scores, spreads = {}, {}, {}, []
    for g,net in paired05()['networks'].items():
        n = net['n']
        a = [F(sum(r[h]['decycle'] for r in net['runs'].values()),5*n) for h in ('MVC','ens')]
        scores[g] = {j:F(fixed[g]['b'][j]).limit_denominator(10**7) for j in ['MinSum','BPD','CoreHD','GFD']}
        scores[g].update(zip(m[:2],a))
        D[g] = [scores[g][j] for j in m]
    for g, samples in additional().items():
        E[g] = [mean(samples[k][1]) for k in m]
        spreads.append([100*math.sqrt(variance(samples[k][1])) for k in m[:2]])
    all_graphs = D | E
    methods = ['MinSum','BPD','CoreHD','GFD','DiffGDM','DiffGDM_ens']
    topo, limits = properties()
    def category(n):
        return (topo[n][0]>=limits[0],topo[n][1]>=limits[1])
    groups=[[n for n in D if category(n)==pair] for pair in [(True,True),(True,False),(False,True),(False,False)]]
    assert [len(t) for t in groups]==[8,6,6,7] and all(all(category(n)) for n in E)


    # Rank only the methods displayed in panel a, using unrounded fractions.
    best={n:min(scores[n][k] for k in methods) for n in D}
    cnt=np.array([[sum(scores[n][k]==best[n] for n in sub)
                   for sub in groups+[list(D)]] for k in methods])

    hh=groups[0]+list(E)
    other=[n for n in all_graphs if not all(category(n))]
    assert len(hh)==18 and len(other)==19 and set(hh).isdisjoint(other) and set(hh+other)==set(all_graphs)
    cohorts={'High / High':hh,'Other':other,'Original':list(D),'All':list(all_graphs)}
    pairs = [(i,j) for i in (0,1) for j in (2,3)]
    deltas=[[[all_graphs[n][j]-all_graphs[n][i] for n in sub] for i,j in pairs] for sub in cohorts.values()]
    ps=np.array([[signed_rank_p(v) for v in row] for row in deltas])
    effects=np.array([[float(100*sum(v)/len(v)) for v in row] for row in deltas])
    assert np.allclose(effects[3],(18*effects[0]+19*effects[1])/37)


    cn=np.array([[float(100*r[i]) for i in (2,3,0,1)] for r in E.values()])
    cn=np.vstack([cn,cn.mean(0)])
    cs=np.array(spreads)
    cs=np.vstack([cs,np.sqrt((cs**2).mean(0))])



    # Four columns in b and d: (method, comparator). Difference in percentage
    # points; use original counts until the final display, not rounded CFNs.
    partitions = groups + [list(D)]
    gain = np.array([[float(sum(100*(D[n][j]-D[n][i]) for n in row)/len(row))
                      for i,j in pairs] for row in partitions])
    ns = np.array([len(g) for g in partitions])
    assert np.allclose(gain[-1],np.average(gain[:-1],weights=ns[:-1],axis=0))
    assert np.allclose(effects[2],gain[-1])
    assert np.all(cnt[:, -1] == cnt[:, :-1].sum(axis=1))


    # The original paper uses Arial, blue cells, white rules and red best values.
    mpl.rcParams.update({'font.family':'sans-serif','pdf.fonttype':42, 'ps.fonttype':42,
                         'svg.fonttype':'none','svg.hashsalt':'diffgdm-r6-gain',
                         'text.parse_math':False})
    W,H=182,104.7
    fig=plt.figure(figsize=(W/25.4,H/25.4),dpi=200,facecolor='white')
    ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
    ax.set_axis_off()
    red='#cd0e17'
    ink='#101318'
    rule='#46677f'
    blue=mpl.colormaps['Blues']
    labels=[]

    def put(x,y,s,fs=7.25,weight=False,align='center',color=ink):
        z=ax.text(x,y,str(s),fontsize=fs,fontweight='bold' if weight else 'normal',
                  color=color,ha=align,va='center',linespacing=1.01)
        labels.append(z)
        return z

    def line(x,end,y,width=.5,color=rule):
        ax.plot([x,end],[y,y],lw=width,color=color,solid_capstyle='butt',zorder=2)

    def panel(x,end,y,key,title):
        put(x,y,key,10.4,True,'left')
        put(x+5,y+.14,title,8.0,False,'left')
        line(x,end,y+3.17,.8,ink)

    def fill(x,y,w,h,val):
        ax.add_patch(Rectangle((x,y),w,h,facecolor=blue(val),ec='white',lw=.45,zorder=0))

    def center(edges,j):
        return (edges[j]+edges[j+1])/2

    def value(x,y,txt,best=False,size=7.4):
        put(x,y,txt,size,best,color=red if best else ink)

    def num(v):
        return f'{v:.2f}'

    def signed(v):
        return f'{v:+.2f}'.replace('-', '−') if abs(v)>=.005 else '0.00'


    # a/b: shared rows and number of networks. The two topology columns refer
    # to average local clustering and the fraction of cyclic vertices outside
    # the largest biconnected block. Both thresholds are the original medians.
    left,split,start,right=1.4,98.2,101.1,W-1.4
    panel(left,split,3.25,'a','First-place counts by network topology')
    panel(start,right,3.25,'b','Improvement in mean CFN (pp)')
    top=16.8
    end=44.5
    ha=(end-top)/5
    xa=np.array([32.55,43.42,50.5,61.7,69.15,81.8,split])
    for x,name in [(7.3,'Clustering'),(20.42,'Cycle\ndispersion'),(29.57,'n')]:
        put(x,11.53,name,7.0)
    for j,name in enumerate(methods):
        put(center(xa,j),11.53,name,7.06)
    line(left,split,top)
    for i in range(5):
        y0=top+i*ha
        yc=y0+ha/2
        if i<4:
            put(7.3,yc,'High' if i<2 else 'Low',7.45)
            put(20.42,yc,'High' if i%2==0 else 'Low',7.45)
        else:
            put(13.86,yc,'All networks',7.35,True)
        put(29.57,yc,ns[i],7.4,i==4)
        for j in range(len(methods)):
            fill(xa[j],y0,xa[j+1]-xa[j],ha,.025+.45*cnt[j,i]/ns[i])
            value(center(xa,j),yc,cnt[j,i],cnt[j,i]==cnt[:,i].max(),7.95)

    # b: common length scale across all 20 bars. Positive = fewer removals.
    xb=np.linspace(start,right,5)
    for j,tag in enumerate(m[:2]):
        put(xb[j*2+1],9.03,tag,7.5,True)
        line(xb[j*2]+.35,xb[j*2+2]-.35,11.36,.4)
    for j,tag in enumerate(m[2:]*2):
        put(center(xb,j),14.04,'vs '+tag,7.16)
        zero=xb[j]+4.64
        scale=11.35
        if j:
            ax.plot([xb[j]]*2,[top,end],color='#acbfca' if j==2 else '#d3dfe7',
                    lw=.52 if j==2 else .35,zorder=1)
        ax.plot([zero,zero],[top,end],color='#556675',lw=.48,zorder=2)
        for i,u in enumerate(gain[:,j]):
            yc=top+(i+.5)*ha
            length=u*scale
            ax.add_patch(Rectangle((min(zero,zero+length),yc-1.42),abs(length),2.84,
                                   facecolor='#357eb4' if u>0 else '#d68743',
                                   linewidth=0,zorder=1))
            put(xb[j+1]-.95,yc,signed(u),7.22,i==4,'right')

    line(start,right,top)
    for i in range(1,5):
        yy=top+i*ha
        line(left,xa[0] if i<4 else split,yy,.3 if i<4 else .62,'#cfdae0' if i<4 else ink)
        line(start,right,yy,.3 if i<4 else .62,'#cfdae0' if i<4 else ink)
    line(left,split,end)
    line(start,right,end)

    panel(left,split,49.85,'c','CFN (%) on 10 additional networks (High / High)')
    panel(start,right,49.85,'d','Improvement in mean CFN (pp) and Wilcoxon p-values')
    # c: per-network sample SDs. In the Average row, report the RMS of the
    # ten within-network sample SDs, as in the manuscript's real-network figure.
    xc=np.array([26.7,38.3,48.3,71.8,split])
    put(left,55.95,'Network',7.25,align='left')
    for j,title in enumerate(['MinSum','BPD','DiffGDM','DiffGDM_ens']):
        put(center(xc,j),55.95,title,7.15)
    top=58.9
    end=H-1.4
    line(left,split,top)
    hc=(end-top)/len(cn)
    for i,name in enumerate([*E,'Average']):
        yy=top+hc*i
        isavg=i==len(E)
        if isavg:
            line(left,split,yy,.7,ink)
        put(left,yy+hc/2,name,7.2,isavg,'left')
        for j,u in enumerate(cn[i]):
            fill(xc[j],yy,xc[j+1]-xc[j],hc,.01+.82*u/100)
            txt=num(u)
            if j>=2:
                txt+=' ± '+num(cs[i,j-2])
            value(center(xc,j),yy+hc/2,txt,u==min(cn[i]),7.28)
    line(left,split,end)

    # d: nonindependent subsets, no multiplicity adjustment or significance stars.
    xd=np.linspace(124.7,right,5)
    for j,method in enumerate(m[:2]):
        put(xd[j*2+1],55.95,method,7.5,True)
        line(xd[j*2]+.35,xd[j*2+2]-.35,58.45,.45)
    for j,k in enumerate(m[2:]*2):
        put(center(xd,j),61.25,'vs '+k,7.05)
    put(start,58.65,'Networks (n)',7.28,align='left')
    top=64.1
    line(start,right,top)
    hd=(end-top)/len(cohorts)
    for i,(name,sub) in enumerate(cohorts.items()):
        yy=top+i*hd
        put(start,yy+hd/2,f'{name} ({len(sub)})',7.1,align='left')
        if i==2:
            line(start,right,yy,.65,ink)
        elif i:
            line(start,xd[0],yy,.3,'#cfdae0')
        for j,u in enumerate(ps[i]):
            fill(xd[j],yy,xd[j+1]-xd[j],hd,.03+min(-np.log10(u),3)*.098)
            shown=Decimal(str(u)).quantize(Decimal('.0001'),rounding=ROUND_HALF_UP)
            put(center(xd,j),yy+hd/2-1.74,signed(effects[i,j]),7.55)
            txt='p<0.001' if u<.001 else f'p={shown}'
            put(center(xd,j),yy+hd/2+1.77,txt,7.02,weight=u<.05)
    line(start,right,end)
    fig.canvas.draw()
    boxes=[txt.get_window_extent(fig.canvas.get_renderer()) for txt in labels]
    for k,lb in enumerate(boxes):
        assert 0<lb.x0 and lb.x1<fig.bbox.width and 0<lb.y0 and lb.y1<fig.bbox.height
        for l,rb in enumerate(boxes[:k]):
            if lb.overlaps(rb):
                raise ValueError(('Check spacing', labels[k].get_text(),labels[l].get_text()))
    fig.statistics = dict(groups=groups, first=cnt, gain=gain, extra=cn, sd=cs, effects=effects, p=ps)
    return fig
