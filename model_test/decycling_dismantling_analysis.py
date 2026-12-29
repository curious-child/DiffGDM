import matplotlib.pyplot as plt
from analysis_visi.LCC_size_removed_nodes import draw_dismantle_statistics_real
from structural_auc import auc


def plt_graph_auc_analysis(*,show=False):
    scores = auc()
    plt.rc('font', family='sans-serif', size=8)
    fig, axes = plt.subplots(2, 2, figsize=(180 / 25.4, 135 / 25.4))
    fig.subplots_adjust(left=.045, right=.985, bottom=.13, top=.865,
                        hspace=.52, wspace=.12)
    label = ["a", "b", "c", "d"]
    for n,graph_property in enumerate(scores):
        graphs_properties_AUC = scores[graph_property]
        draw_dismantle_statistics_real(ax=axes[n//2][n%2],
                                       graphs_dismantle_size=graphs_properties_AUC,
                                       label_fontsize=7, apply_tight_layout=False)
        ax = axes[n // 2][n % 2]
        ax.set_title("AUC of {}".format(graph_property), fontsize=9, pad=7)
        ax.text(-.035, 1.045, label[n], transform=ax.transAxes,
                fontsize=10, fontweight='bold', va='bottom', ha='left')
        methods = list(next(iter(graphs_properties_AUC.values())))
        ax.set_xticks(range(len(methods)), methods, rotation=35, ha='right',
                      rotation_mode='anchor', fontsize=7)
        ax.tick_params(axis='x', labelsize=7, pad=4)
        ax.margins(y=.13)
        ax._auc_metric = graph_property
    handles, labels = axes[0][0].get_legend_handles_labels()
    labels = [label.replace('\\n', '').replace('\n', '').replace('\r', '') for label in labels]
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .995),
               frameon=False, fontsize=7, ncol=6, columnspacing=.85,
               handlelength=1.05, handletextpad=.35)
    fig._verified_data_axes = tuple(axes.flat)
    fig._exact_export_size = True
    from analysis_visi.LCC_size_removed_nodes import _publication_font_floor
    _publication_font_floor(fig, 7.4, 173.8)
    if show:
        plt.show()
    return fig
