"""Plotting functions shared by the paper figures."""
import math
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

def draw_dismantle_methods_graphs_real(ax,graphs_dismantle_size,method_list=None,yticklabels=True,cbar=True,
                                     *, verified_cells=None, average=False, graph_order=None,
                                     average_statistics=None, missing_cells=()):
    if verified_cells is not None:
        methods = (list(next(iter(verified_cells.values())))
                   if method_list is None else list(method_list))
        graphs = list(verified_cells) if graph_order is None else list(graph_order)
        means = np.array([[np.nan if (graph, method) in missing_cells else
                           100 * verified_cells[graph][method]["mean"] for method in methods]
                          for graph in graphs], dtype=float)
        average_values = means.mean(axis=0) if average else None
        matrix = np.vstack((means, average_values)) if average else means
        mesh = ax.pcolormesh(matrix, cmap="Blues", vmin=0, vmax=100,
                             edgecolors="white", linewidth=.4, rasterized=False)
        ax.set_ylim(len(matrix), 0)
        ax.set_xticks(np.arange(len(methods)) + .5, methods, fontsize=7)
        ax.set_yticks(np.arange(len(matrix)) + .5,
                      [*graphs, "Average"] if average else graphs, fontsize=7)
        ax.tick_params(axis="x", top=True, labeltop=True, bottom=False,
                       labelbottom=False, length=0, pad=4)
        ax.tick_params(axis="y", length=0, pad=4, labelleft=yticklabels)
        for spine in ax.spines.values():
            spine.set_visible(False)
        numeric_artists = []
        for i, graph in enumerate(graphs):
            lowest = np.nanmin(means[i])
            for j, method in enumerate(methods):
                item = verified_cells[graph][method]
                if (graph, method) in missing_cells:
                    if item['mean'] is not None:
                        raise ValueError("A valid result cannot be marked missing")
                    artist = ax.text(j+.5, i+.5, "—", ha="center", va="center",
                                     fontsize=7, color="#596877")
                    numeric_artists.append({"graph": graph, "method": method, "artist": artist})
                    continue
                text = f"{means[i, j]:.2f}"
                if (item.get("seed_num") or 0) > 1:
                    text += f"\n±{100 * item['sd']:.2f}"
                is_lowest = np.isclose(means[i, j], lowest, rtol=0, atol=1e-10)
                artist = ax.text(j + .5, i + .5, text, ha="center", va="center",
                                 fontsize=7, linespacing=1.05,
                                 fontweight="bold" if is_lowest else "normal",
                                 color="red" if is_lowest else
                                 ("white" if means[i, j] > 62 else "black"))
                if is_lowest and means[i, j] > 62:
                    artist.set_bbox({"boxstyle": "square,pad=0.05",
                                     "facecolor": "white", "alpha": .8,
                                     "edgecolor": "none"})
                numeric_artists.append({"graph": graph, "method": method, "artist": artist})
        if average:
            ax.axhline(len(graphs), color="#555555", linewidth=.8)
            if average_statistics is not None and set(average_statistics) != set(methods):
                raise ValueError("Average statistics do not match the displayed methods")
            lowest = np.nanmin(average_values)
            for j, mean in enumerate(average_values):
                text = f"{mean:.2f}"
                if average_statistics is not None:
                    summary = average_statistics[methods[j]]
                    if np.isnan(mean) and summary["mean"] is None and missing_cells:
                        artist = ax.text(j+.5,len(graphs)+.5,"—",ha="center",va="center",
                                         fontsize=7,color="#596877")
                        numeric_artists.append({"graph": "Average", "method": methods[j],
                                                "artist": artist})
                        continue
                    if not np.isclose(mean, 100 * summary["mean"], rtol=0, atol=1e-10):
                        raise ValueError("Average mean differs from the unchanged network means")
                    if summary["rms_within_network_sd"] is not None:
                        text += f"\n±{100 * summary['rms_within_network_sd']:.2f}"
                is_lowest = np.isclose(mean, lowest, rtol=0, atol=1e-10)
                artist = ax.text(j + .5, len(graphs) + .5, text,
                                 ha="center", va="center", fontsize=7,
                                 linespacing=1.05,
                                 fontweight="bold" if is_lowest else "normal",
                                 color="red" if is_lowest else ("white" if mean > 62 else "black"))
                numeric_artists.append({"graph": "Average", "method": methods[j],
                                        "artist": artist})
        if cbar:
            plt.colorbar(mesh, ax=ax)
        mesh._verified_numeric_artists = numeric_artists
        return mesh

def draw_dismantle_statistics_real(ax,graphs_dismantle_size, *, label_fontsize=None,
                                  apply_tight_layout=True):

    colormap = ["#8ECFC9", "#FFBE7A", "#FA7F6F", "#82B0D2", "#BEB8DC", "#E7DAD2"]
    colors_num = len(colormap)

    graphs_name = list(graphs_dismantle_size.keys())
    methods=list(list(graphs_dismantle_size.values())[0].keys())
    new_methods = []
    for method in methods:
        new_methods.append(method.replace("_","\n_"))

    methods_all_dismantle_size = np.zeros(len(new_methods))
    bottom_setup = np.zeros(len(new_methods))
    bars_gap = 0.000 * np.ones(len(new_methods))

    draw_x = list(range(len(new_methods)))
    bar_artists, total_artists = [], []

    for i, graph_name in enumerate(graphs_name):

        height = list(1000 * value for value in graphs_dismantle_size[graph_name].values())
        bars = ax.bar(x=draw_x,
               height=height,
               align="center", bottom=bottom_setup, color=colormap[i % colors_num], alpha=1,
               tick_label=new_methods, label=graph_name
               )
        bar_artists.extend({"graph": graph_name, "method": method, "artist": bar}
                           for method, bar in zip(methods, bars))
        bottom_setup += np.array(height) + bars_gap

        methods_all_dismantle_size += 100*np.array(list(graphs_dismantle_size[graph_name].values()))

    for x, y,bottom, method in zip(draw_x, methods_all_dismantle_size,bottom_setup, methods):
        artist = ax.text(x, bottom, '%.3f' % y, ha='center', va='bottom',
                         fontsize=label_fontsize)
        total_artists.append({"method": method, "artist": artist})

    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)

    ax.set_axisbelow(True)
    ax.tick_params(axis='y', which='both', labelleft=False, left=False)
    ax.tick_params(axis='x', which='both', bottom=False)
    ax.grid(axis='y', linestyle="-", alpha=0.5)

    ax._auc_bar_artists = bar_artists
    ax._auc_total_artists = total_artists
    if apply_tight_layout:
        plt.tight_layout()

def draw_verified_synthetic_comparison(payload):
    """Return the accepted synthetic comparison, without its in-figure footer.

    The caller supplies validated values and owns all saving and source-data
    bookkeeping. No input values or existing plotting defaults are changed.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 7.0), sharex=True)
    colors = ("#8ECFC9", "#DAEDF1", "#FFBE7A", "#FA7F6F", "#82B0D2", "#BEB8DC")
    labels = list(payload["family_graphs"])
    methods = payload["methods"]
    width = .12
    x = np.arange(len(labels))
    for panel, ax in zip(("fig2a", "fig2b"), axes):
        for i, method in enumerate(methods):
            values = [payload["panels"][panel]["family_means"][method][f]
                      for f in labels]
            ax.bar(x + (i - (len(methods) - 1) / 2) * width, values, width,
                   label=method, color=colors[i], edgecolor="white", linewidth=.4)
        ax.text(-.08, 1.02, panel[-1], transform=ax.transAxes,
                fontsize=14, fontweight="bold")
        ax.set_ylabel("Relative FVS size" if panel == "fig2a" else "CFN")
        ax.grid(axis="y", linestyle=":", alpha=.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        highest = max(v for values in payload["panels"][panel]["family_means"].values()
                      for v in values.values())
        ax.set_ylim(0, min(1.1, max(.05, highest * 1.23)))
    axes[0].legend(ncol=3, fontsize=9, frameon=False, loc="upper left")
    axes[1].set_xticks(x, labels)
    axes[1].set_xlabel("Types of synthetic networks")
    fig.tight_layout(rect=(0, .075, 1, 1))
    fig._verified_data_axes = tuple(axes)
    return fig

def _publication_font_floor(fig, minimum_pt, embedded_width_mm):
    """Keep text readable after the declared CAS-column scaling."""
    from matplotlib.text import Text
    fig.canvas.draw()
    for text in fig.findobj(Text):
        if text.get_fontsize() < minimum_pt:
            text.set_fontsize(minimum_pt)
    fig._minimum_export_font = minimum_pt
    fig._embedded_width_mm = embedded_width_mm

def draw_verified_guidance_comparison(payload):
    """Keep the same column order in the two revised guidance panels."""
    names = list(payload["graphs"])
    panels = payload["panels"]
    paired = payload.get('profile') == 'revision-guidance'
    if paired:
        if (len(names) != 27 or len(panels["a"]["methods"]) != 8
                or panels["a"]["methods"] != panels["b"]["methods"]):
            raise ValueError("Expected matched guidance columns for 27 networks")
    elif (payload.get("profile") != "original-plus-controls" or len(names) != 27
            or tuple(len(panels[key]["methods"]) for key in "ab") != (6, 7)):
        raise ValueError("Historical guidance heatmaps require 27 networks and 6/7 methods")

    def wrapped(name):
        text = name.replace("\\n", "").replace("\n", "").replace("\r", "")
        if len(text) <= 18:
            return text
        cuts = [index + 1 for index, char in enumerate(text[:-1]) if char in "-_ "]
        candidates = [cut for cut in cuts if max(cut, len(text) - cut) <= 18] or cuts
        cut = min(candidates, key=lambda item: abs(item - len(text) / 2)) if candidates else len(text) // 2
        return text[:cut] + "\n" + text[cut:]

    with mpl.rc_context({"font.family": "sans-serif", "font.size": 7,
                         "pdf.fonttype": 42, "text.usetex": False}):
        height_mm, bottom_mm, grid_mm = (159.7, 3, 145) if paired else (180, 8, 157)
        title_y = 1.041 if paired else 1.055
        fig = plt.figure(figsize=(180 / 25.4, height_mm / 25.4))
        column_mm = 129 / 16 if paired else 123 / 13
        axes, artists = [], []
        left = 28.0 if paired else 33.0
        for index, key in enumerate("ab"):
            panel = panels[key]
            width = len(panel["methods"]) * column_mm
            axis = fig.add_axes((left / 180, bottom_mm / height_mm, width / 180, grid_mm / height_mm))
            axes.append(axis)
            mesh = draw_dismantle_methods_graphs_real(
                axis, panel["graph_values"], method_list=panel["methods"],
                yticklabels=index == 0, cbar=False, verified_cells=panel["graph_values"],
                average=True, graph_order=names, average_statistics=panel["average_statistics"])
            axis.set_xticks(np.arange(len(panel["methods"])) + .5,
                            [name.removeprefix("DiffGDM_") for name in panel["methods"]], fontsize=7)
            axis.set_yticks(np.arange(28) + .5, [*[wrapped(name) for name in names], "Average"],
                            fontsize=7)
            axis.tick_params(axis="y", labelleft=index == 0, pad=3)
            for label in axis.get_yticklabels():
                label.set_linespacing(1.0)
            if index == 0:
                axis.get_yticklabels()[-1].set_fontweight("bold")
            axis.text(0, title_y, key, transform=axis.transAxes, fontsize=9,
                      fontweight="bold", ha="left", va="bottom")
            axis.text(.1, title_y, "FVS (%)" if key == "a" else "Decycling-based CFN (%)" if paired else "CFN (%)",
                      transform=axis.transAxes, fontsize=8.5, ha="left", va="bottom")

            for item in mesh._verified_numeric_artists:
                values = (panel["average_statistics"] if item["graph"] == "Average"
                          else panel["graph_values"][item["graph"]])
                value = values[item["method"]]["mean"]
                is_lowest = value == min(cell["mean"] for cell in values.values())
                item["artist"].set_color("red" if is_lowest else "white" if 100 * value > 62 else "black")
                item["artist"].set_fontweight("bold" if is_lowest else "normal")
                item["artist"].set_bbox({"boxstyle": "square,pad=0.05", "facecolor": "white",
                                         "alpha": .8, "edgecolor": "none"}
                                        if is_lowest and 100 * value > 62 else None)
                artists.append({"panel": key, **item})
            left += width + 4
        color_axis = fig.add_axes((165 / 180, bottom_mm / height_mm, 2.5 / 180, grid_mm / height_mm))
        colorbar = fig.colorbar(mesh, cax=color_axis)
        colorbar.set_ticks((0, 20, 40, 60, 80, 100))
        colorbar.ax.tick_params(labelsize=7, length=2, pad=2)
        colorbar.set_label("Relative size (%)", fontsize=7, labelpad=3)
        fig._verified_data_axes = tuple(axes)
        fig._verified_numeric_artists = artists
        fig._exact_export_size = True
        if paired:
            for item in artists:
                item['artist'].set_fontsize(6.25)
            for axis in axes:
                axis.tick_params(labelsize=6.5)
        else:
            _publication_font_floor(fig, 7.4, 173.8)
        return fig

def draw_runtime_methods_synth_curve(ax, graphs_dismantle_size):

    colormap = ["#8ECFC9" ,"#FFBE7A", "#FA7F6F", "#82B0D2", "#BEB8DC", "#E7DAD2","r"]
    colors_num = len(colormap)
    node_sizes = [20, 200, 2000, 20000,
                  200000
                  ]

    graphs_name = list(graphs_dismantle_size.keys())
    methods = list(list(graphs_dismantle_size.values())[0].keys())
    methods_num = len(methods)
    graphs_dismantle_size_specific = {}
    for method in methods:
        graphs_dismantle_size_specific[method] = {}
        for node_size in node_sizes:
            graphs_dismantle_size_specific[method][node_size] = []

    for node_size in node_sizes:
        for i, graph_name in enumerate(graphs_name):

            if "_{}-".format(node_size) in graph_name:
                for method in methods:
                    graphs_dismantle_size_specific[method][node_size].append(
                        graphs_dismantle_size[graph_name][method])
    methods_mean_nodesize = {}
    methods_std_nodesize = {}

    for method in methods:
        methods_mean_nodesize[method] = []

        runtime_mean_min = np.mean(graphs_dismantle_size_specific[method][20])
        for node_size in node_sizes:
            methods_mean_nodesize[method].append(np.mean(graphs_dismantle_size_specific[method][node_size])/runtime_mean_min)

    for i, method in enumerate(methods):
        ax.errorbar(node_sizes, methods_mean_nodesize[method],
                    fmt=":o",
                    ms=5,  # 数据点大小
                    mfc=colormap[i % colors_num],  # 数据点颜色

                    color=colormap[i % colors_num],

                    label=method
                    )
    ax.set_ylabel("Relative increase of runtime")
    ax.set_xlabel("Network size")

    ax.set_xscale("symlog")
    x_ticks=["20-30","200-300","2k-3k","20k-30k","200k-300k"]
    ax.set_xticks(node_sizes,x_ticks)

    ax.grid(True, axis="y", ls=":", color="gray", alpha=0.2)
    ax.legend(prop={"size": 8}, loc="best", shadow=False, framealpha=0.5,ncol=2)  # 调整图例大小

def draw_dismantle_methods_synth_curve(ax, graphs_dismantle_size,graph_type="WS"):

    colormap = ["#8ECFC9" ,"#FFBE7A", "#FA7F6F", "#82B0D2", "#BEB8DC", "#E7DAD2","r"]
    colors_num = len(colormap)
    node_sizes = [20, 200, 2000, 20000,
                  200000
                  ]

    graphs_name = list(graphs_dismantle_size.keys())
    methods = list(list(graphs_dismantle_size.values())[0].keys())
    methods_num = len(methods)
    graphs_dismantle_size_specific = {}
    for method in methods:
        graphs_dismantle_size_specific[method] = {}
        for node_size in node_sizes:
            graphs_dismantle_size_specific[method][node_size] = []

    for node_size in node_sizes:
        for i, graph_name in enumerate(graphs_name):

            if "_{}-".format(node_size) in graph_name:
                for method in methods:
                    graphs_dismantle_size_specific[method][node_size].append(
                        graphs_dismantle_size[graph_name][method])
    methods_mean_nodesize = {}
    methods_std_nodesize = {}
    for method in methods:
        methods_mean_nodesize[method] = []
        methods_std_nodesize[method] = []
        for node_size in node_sizes:
            methods_mean_nodesize[method].append(100*np.mean(graphs_dismantle_size_specific[method][node_size]))
            methods_std_nodesize[method].append(np.std(graphs_dismantle_size_specific[method][node_size], ddof=1))

    for i, method in enumerate(methods):
        ax.errorbar(node_sizes, methods_mean_nodesize[method],
                     fmt=":.",
                     ms=5,#数据点大小
                    mfc=colormap[i % colors_num],#数据点颜色

                    color=colormap[i % colors_num],

                    label=method
                )
    ax.set_ylabel("Relative size of dismantling set (%)")
    ax.set_ylim(0,100)

def draw_paper_resource_comparison(runtime_records, dismantling_records,
                                  ensemble_overlay=None, cfn_limits=None):
    """Assemble the original runtime and CFN curves without changing records.

    Runtime retains each method's smallest-scale normalization. CFN is the
    mean across the ten graph instances at each scale. The stored CoreDiffGDM
    key is mapped only in this in-memory plotting input to the paper label.
    """
    methods = ("CoreHD", "BPD", "DiffGDM", "MinSum")
    runtime = {graph: {method: values[method] for method in methods}
               for graph, values in runtime_records.items()}
    dismantling = {graph: {method: values["CoreDiffGDM" if method == "DiffGDM" else method]
                           for method in methods}
                   for graph, values in dismantling_records.items()}
    if ensemble_overlay is not None:
        if (set(ensemble_overlay["cfn"]) != set(dismantling)
                or set(ensemble_overlay["inference_seconds"]) != set(runtime)):
            raise ValueError("Ensemble overlay must cover the same original graphs")
        methods += ("DiffGDM_ens",)
        for graph in runtime:
            runtime[graph]["DiffGDM_ens"] = ensemble_overlay["inference_seconds"][graph]
            dismantling[graph]["DiffGDM_ens"] = ensemble_overlay["cfn"][graph]
    markers = ("o", "s", "^", "D", "v")
    line_styles = (":", "--", "-", "-.", (0, (3, 1, 1, 1)))
    with plt.rc_context({'font.family': 'sans-serif', 'font.size': 10,
                         'pdf.fonttype': 42, 'text.usetex': False}):
        fig, axes = plt.subplots(2, 1, figsize=(4, 4.9))
        draw_runtime_methods_synth_curve(axes[0], runtime)
        axes[0].get_legend().remove()
        axes[0].set_xlabel("")
        draw_dismantle_methods_synth_curve(axes[1], dismantling)
        axes[1].set_ylabel("CFN (%)")
        if ensemble_overlay is None:
            axes[1].set_ylim(25, 80)
            axes[1].set_yticks(range(30, 81, 10))
        else:
            if cfn_limits is None:
                means = [value for line in axes[1].lines for value in line.get_ydata()]
                padding = max(1., .05 * (max(means) - min(means)))
                cfn_limits = (max(0., 5 * np.floor((min(means) - padding) / 5)),
                              min(100., 5 * np.ceil((max(means) + padding) / 5)))
            axes[1].set_ylim(*cfn_limits)
            step = 10 if cfn_limits[1] - cfn_limits[0] > 35 else 5
            axes[1].set_yticks(np.arange(step * np.ceil(cfn_limits[0] / step),
                                        cfn_limits[1] + .01, step))
        axes[1].set_xlabel("Network size")
        axes[1].set_xscale("symlog")
        axes[1].set_xlim(axes[0].get_xlim())
        node_sizes = (20, 200, 2000, 20000, 200000)
        tick_labels = ("20–30", "200–300", "2K–3K", "20K–30K", "200K–300K")
        for panel, axis in zip("ab", axes):
            axis.set_xticks(node_sizes, tick_labels)
            axis.tick_params(axis="both", labelsize=9.5, length=3, pad=3)
            axis.grid(True, axis="y", ls=":", color="gray", alpha=.2)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            for index, line in enumerate(axis.lines):
                line.set_marker(markers[index])
                line.set_linestyle(line_styles[index])
                line.set_markersize(6 if index != 2 else 5)
                line.set_markerfacecolor("none")
                line.set_markeredgewidth(1)
                line.set_linewidth(1.15)
                line.set_zorder(5 if index == 2 else 3)
            axis.text(0, 1.03, panel, transform=axis.transAxes,
                      fontsize=12, fontweight="bold", va="bottom", ha="left")
        fig.legend([container.lines[0] for container in axes[0].containers], methods,
                   loc="upper center", bbox_to_anchor=(.54, .997),
                   ncol=4 if ensemble_overlay is None else 3,
                   fontsize=9.5, frameon=False, handlelength=1.6,
                   handletextpad=.4, columnspacing=.8)
        fig.subplots_adjust(left=.20, right=.92, bottom=.105,
                            top=.87 if ensemble_overlay is None else .82, hspace=.42)
        fig._verified_data_axes = tuple(axes)
        fig._exact_export_size = True
        _publication_font_floor(fig, 9.5, 78.2)
    return fig

def draw_relative_resource_comparison(payload):
    """Redraw the accepted scale comparison, including the original inset.

    The recorded stage-time means supply the runtime series. All individual
    graph CFNs, the random baseline and the five-scale ratios remain available
    in the accompanying source data.
    """
    from matplotlib.patches import ConnectionPatch, Rectangle
    from matplotlib.ticker import FixedLocator, MultipleLocator, StrMethodFormatter
    import math
    statistics = payload["statistics"]
    methods, scales = payload["methods"], payload["scales"]
    normalized = statistics["normalized_cfn"]
    matrix = [normalized[m] for m in methods] if isinstance(normalized, dict) else normalized
    prior_log_manifest = {"marker_size_pt": payload["marker_size_pt"]}
    def _same(a, b):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    fig = draw_paper_resource_comparison(payload["runtime_records"],
        payload["cfn_records"], ensemble_overlay=payload["ensemble"])
    for line, method in zip(fig._verified_data_axes[0].lines, methods):
        line.set_ydata(statistics["runtime_relative"][method])
    a, b = fig._verified_data_axes
    a.set_yscale('log', base=10)
    a.set_ylim(.72, 1.45 * max(max(values) for values in statistics['runtime_relative'].values()))
    a.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, 10000]))
    a.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    a.tick_params(axis='y', which='minor', left=False)
    a.set_ylabel('Relative runtime (×)', fontsize=10)
    for line in a.lines:
        line.set_markersize(prior_log_manifest['marker_size_pt'])
    if (len(a.lines) != 5 or any(list(line.get_xdata(orig=False)) != scales
           or any(not _same(y, expected) or not a.get_ylim()[0] <= y <= a.get_ylim()[1]
                  for y, expected in zip(line.get_ydata(orig=False), statistics['runtime_relative'][m]))
           for line, m in zip(a.lines, methods))):
        raise ValueError('The log-axis preview must retain all 25 original runtime points')

    b.clear()
    b.set_position([a.get_position().x0, .131, a.get_position().width, .291])
    b.set_xscale(a.get_xscale())
    b.set_xlim(a.get_xlim())
    scale_labels = [label.get_text() for label in a.get_xticklabels()]
    scale_labels[-2:] = [label.replace('–', '–\n') for label in scale_labels[-2:]]
    b.set_xticks(scales, scale_labels)
    values = [v for row in matrix for v in row if v is not None]
    b.set_ylim(min(.86, min(values, default=1) - .008),
               max(1.02, max(values, default=1) + .008))
    b.yaxis.set_major_locator(MultipleLocator(.04))
    b.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))
    b.tick_params(axis='both', labelsize=9.5, length=3, pad=3)
    b.grid(True, axis='y', ls=':', color='gray', alpha=.22)
    b.spines[['top', 'right']].set_visible(False)
    b.set_xlabel('Network size', fontsize=10, labelpad=3)
    b.set_ylabel('Relative CFN', fontsize=10)
    b.text(0, 1.03, 'b', transform=b.transAxes, fontsize=12, fontweight='bold', va='bottom')
    b.axhline(1, color='#69737c', lw=.85, ls='--', zorder=2)
    b.annotate('Random-Decycle', (.98, 1), xycoords=b.get_yaxis_transform(),
               xytext=(0, 3), textcoords='offset points', ha='right', va='bottom',
               color='#4d5863', fontsize=9.5)

    line_styles = (':', '--', '-', '-.', (0, (3, 1, 1, 1)))
    points_checked = 0
    final_lines = {}
    for method, row, source, linestyle in zip(methods, matrix, a.lines, line_styles):

        present = np.flatnonzero([v is not None for v in row])
        actual = []
        for run in np.split(present, np.flatnonzero(np.diff(present) > 1) + 1):
            if not len(run):
                continue
            line, = b.plot([scales[j] for j in run], [row[j] for j in run],
                           color=source.get_color(), ls=linestyle, lw=1.12,
                           marker=source.get_marker(), ms=3.25, mfc='none', mew=.9,
                           label=method, zorder=source.get_zorder())
            actual.extend(zip(line.get_xdata(orig=False), line.get_ydata(orig=False)))
            if run[-1] == len(scales) - 1:
                final_lines[method] = (line, linestyle)
        if actual != [(scale, v) for scale, v in zip(scales, row) if v is not None]:
            raise ValueError('Figure 8b moved or altered an accepted ratio for ' + method)
        points_checked += len(actual)

    inset = None
    inset_data = None
    if len(final_lines) == len(methods):

        fig.set_size_inches(fig.get_figwidth(), 4.0)
        left, width = a.get_position().x0, a.get_position().width
        a.tick_params(axis='x', labelbottom=False)
        a.set_position([left, .56, width, .28])
        b.set_position([left, .154, width, .362])
        fig.align_ylabels([a, b])
        for ax, letter, top in ((a, 'a', 1.08), (b, 'b', .925)):
            tag = next(t for t in ax.texts if t.get_text() == letter)
            tag.set_position((-.21, top))
            tag.set_ha('center')

        inset = b.inset_axes([.439, .023, .30, .31], zorder=9)
        inset.set_xscale(b.get_xscale())
        last = scales[-1]
        x0, x1 = last * .82, last * 1.16
        endpoints = {method: row[-1] for method, row in zip(methods, matrix)}

        zoom_methods = ('BPD', 'DiffGDM', 'DiffGDM_ens')
        final_values = {method: endpoints[method] for method in zoom_methods}
        y0, y1 = min(final_values.values()) - .001, max(final_values.values()) + .0035
        if any(y0 <= value <= y1 for method, value in endpoints.items() if method not in zoom_methods):
            raise ValueError('The largest-scale zoom would omit a point inside the selected range')
        inset.set_xlim(x0, x1)
        inset.set_ylim(y0, y1)
        inset.set_xticks([])
        inset.xaxis.set_minor_locator(FixedLocator([]))
        inset.yaxis.set_major_locator(MultipleLocator(.002))
        inset.yaxis.set_major_formatter(StrMethodFormatter('{x:.3f}'))
        inset.yaxis.tick_right()
        inset.tick_params(axis='y', length=2, pad=3, labelsize=9.5, colors='#4d5863')
        inset.grid(True, axis='y', ls=':', color='#6c7880', alpha=.27)
        inset.text(.96, .97, '200K–300K', transform=inset.transAxes,
                   ha='right', va='top', fontsize=9.5, color='#29333b',
                   bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': .7})
        for spine in inset.spines.values():
            spine.set_linewidth(.7)
            spine.set_color('#77828a')
        for method in zoom_methods:
            source, linestyle = final_lines[method]
            line, = inset.plot(source.get_xdata(orig=False), source.get_ydata(orig=False),
                               color=source.get_color(), ls=linestyle, lw=.92,
                               marker=source.get_marker(), ms=2.6, mfc='none', mew=.82,
                               zorder=source.get_zorder())
            if (list(line.get_xdata(orig=False)) != list(source.get_xdata(orig=False))
                    or list(line.get_ydata(orig=False)) != list(source.get_ydata(orig=False))
                    or line.get_xdata(orig=False)[-1] != last
                    or line.get_ydata(orig=False)[-1] != final_values[method]):
                raise ValueError('The enlargement must clip the original lines without moving any point')
        b.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                              fill=False, lw=.7, ec='#77828a', ls='--', zorder=2.5))
        b.add_artist(ConnectionPatch((x0, y0), (1, 1), coordsA=b.transData,
                                     coordsB=inset.transAxes, color='#77828a', lw=.7,
                                     ls='--', zorder=2.5))
        inset_data = {'scale': last, 'methods': list(zoom_methods),
                      'x_limits': [x0, x1], 'y_limits': [y0, y1],
                      'final_values': final_values, 'source': 'clipped original curve segments'}
    return fig
