"""Fig. 4: use the same protocols and graph order as Supplementary Table S4."""
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np
import matplotlib.pyplot as plt
from paper_results import main, real_comparison
from analysis_visi.LCC_size_removed_nodes import draw_dismantle_methods_graphs_real as draw


def condensed(size):
    available = {font.name for font in fontManager.ttflist}
    for family in ('Arial Narrow','Liberation Sans Narrow'):
        if family in available:
            return FontProperties(family=family, size=size)
    return FontProperties(family='DejaVu Sans',stretch='condensed',size=size)


def display(s):
    return 'T2T' if s.startswith('T2T') else s.replace('+R','')

def label(g):
    if g=='munmun_digg_reply_LCC': return 'munmun_digg\n_reply_LCC'
    if g=='moreno_crime_projected': return 'moreno_crime\n_projected'
    if g=='subelj_jung-j_jung-j': return 'subelj_jung-j\n_jung-j'
    if len(g) <= 18: return g
    j=min([i+1 for i,ch in enumerate(g) if ch in '-_'],key=lambda x:abs(x-len(g)/2))
    return g[:j]+'\n'+g[j:]

def draw_main():
    data = real_comparison()
    graphs,panels = data['graphs'],data['panels']
    wide,netfont = condensed(7),condensed(6.55)
    W,H=183,149
    fig=plt.figure(figsize=(W/25.4,H/25.4),dpi=220)
    x=18.25
    widths={'MinSum':7.78,'CoreHD':7.62,'DiffGDM':8.38,'DiffGDM_ens':12.96,'DomiRank':10.22,'DCRS+R':6.6}
    for i,(key,methods) in enumerate(main.items()):
        panel=panels[key]
        edges=np.cumsum([0]+[widths.get(m,6.07) for m in methods])
        width=edges[-1]
        ax=fig.add_axes([x/W,2/H,width/W,137/H])
        values=panel['graph_values']
        mesh=draw(ax,values,method_list=methods,yticklabels=not i,cbar=False,
                  verified_cells=values,average=True,graph_order=graphs,
                  average_statistics={m:panel['average_statistics'][m] for m in methods})
        # Give longer method names more room, keeping each label and value centred.
        cols=np.arange(len(edges))
        ax.set_xscale('function',functions=(lambda t,e=edges,c=cols: np.interp(t,c,e),
                                            lambda t,e=edges,c=cols: np.interp(t,e,c)))
        ax.set_xticks(cols[:-1]+.5,[display(m) for m in methods],
                      fontproperties=wide,ha='center',rotation=0)
        ax.tick_params(axis='x',pad=3.5)
        ax.tick_params(axis='y',pad=2.2)
        ax.set_yticklabels([label(g) for g in graphs]+['Average'],fontproperties=netfont,linespacing=.96)
        if not i: ax.get_yticklabels()[-1].set_fontproperties(FontProperties(weight='bold',size=6.1))
        for item in mesh._verified_numeric_artists:
            a=item['artist']
            a.set_fontsize(6.1)
            a.set_linespacing(.94)
        fig.text(x/W,1-1.55/H,key,ha='left',va='top',fontsize=9,weight='bold')
        fig.text((x+3.5)/W,1-1.85/H,['FVS fraction','Decycling-based CFN','Direct-removal CFN'][i],
                 ha='left',va='top',fontsize=7.8)
        ax.plot([0,1],[1.034,1.034],transform=ax.transAxes,color='#526b80',lw=.55,clip_on=False)
        x+=width+1.5
    cax=fig.add_axes([x/W,2.6/H,1.6/W,135.9/H])
    bar=fig.colorbar(mesh,cax=cax,ticks=[0,20,40,60,80,100])
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=6.1,length=1.4,pad=1.3)
    bar.ax.set_title('%',fontsize=6.5,pad=2.5)
    return fig
