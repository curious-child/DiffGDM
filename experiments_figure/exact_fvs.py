"""Exhaustive check and illustration for an unweighted undirected example.

Run generate_figures.py --paper-figures 1 to render the example.
Minimize the number of additional tree cuts FIRST, then maximize reinsertion
over all ties. No exchanges or new removals are allowed during reinsertion.
"""
from itertools import combinations

import networkx as nx

C = 2
V = frozenset("12345678UV")
G = nx.path_graph(list("12345678"))
G.add_edges_from(("U", v) for v in "1257")
G.add_edges_from(("V", v) for v in "2567")


def powerset(nodes):
    for k in range(len(nodes) + 1):
        for values in combinations(sorted(nodes), k):
            yield frozenset(values)


def name(s):
    return "".join(sorted(s))


def smallest(sets):
    q = set(sets)
    m = min(map(len, q))
    return {s for s in q if len(s) == m}


def verify():
    assert set(G) == V and G.number_of_edges() == 15 and nx.is_connected(G)
    fvs, feasible, comps = set(), set(), {}
    for s in powerset(V):
        h = G.subgraph(V - s)
        groups = sorted(name(cc) for cc in nx.connected_components(h))
        comps[s] = groups
        if not h or nx.is_forest(h):
            fvs.add(s)
        if max(map(len, groups), default=0) <= C:
            feasible.add(s)
        # At C = 2 a component can only be a single node or a single edge.
        assert (s in feasible) == all(d <= 1 for _, d in h.degree())
    assert len(comps) == 1024
    best_fvs = smallest(fvs)
    best_final = smallest(feasible)
    assert best_fvs == {frozenset("UV")}
    assert best_final == {frozenset("257")}
    assert all(not any(t < s for t in fvs) for s in best_final)
    print("Deletion subsets:", len(comps), "FVS:", len(fvs), "feasible:", len(feasible))
    print("All minimum FVSs:", sorted(map(name, best_fvs)))
    print("All globally optimal dismantling sets:", sorted(map(name, best_final)))
    routes = []
    for f in sorted(best_fvs | best_final, key=len):
        # Every subset of the residual forest is eligible for tree breaking.
        choices = smallest(t for t in powerset(V - f) if f | t in feasible)
        print("FVS:", name(f), "forest:", comps[f], "all minimum cuts:", sorted(map(name, choices)))
        for t in choices:
            d = f | t
            # Test all subsets, including any combination of cuts and FVS nodes.
            possible = {r for r in powerset(d) if d - r in feasible}
            assert possible == {frozenset()}
            print("Final:", name(d), comps[d], "tested reinsertion subsets:", 2**len(d))
            print("LCC after restoring each node:",
                  {v: max(map(len, comps[d - {v}])) for v in sorted(d)})
            routes.append((f, t, d))
    assert [(name(f), name(t), name(d)) for f, t, d in routes] == [
        ("UV", "36", "36UV"), ("257", "", "257")]
    return routes


def draw(routes, output):
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    mpl.rcParams.update({"font.family": "sans-serif", "font.size": 7.5,
                         "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                         "svg.fonttype": "none", "pdf.fonttype": 42,
                         "svg.hashsalt": "exact-fvs", "figure.facecolor": "white"})
    # Like the manuscript's toy model, show both sets on the original graph.
    # Keep the path 1--8 visible and avoid edge crossings on this small graph.
    pos = {"1": (-41, 27), "2": (-48, 0), "3": (-32, 2), "4": (-16, 2),
           "5": (0, 0), "6": (16, 2), "7": (32, 2), "8": (49, -5),
           "U": (-5, 32), "V": (2, -31)}
    assert set(pos) == set(G)
    # A nonincident edge must not look like two edges joined by a node.
    for a, b in G.edges:
        x, y = pos[a]
        dx, dy = pos[b][0] - x, pos[b][1] - y
        for v in V - {a, b}:
            px, py = pos[v][0] - x, pos[v][1] - y
            t = max(0, min(1, (dx*px + dy*py) / (dx*dx + dy*dy)))
            assert (px-t*dx)**2 + (py-t*dy)**2 > 7**2, (a, b, v)
    # One panel per choice of FVS. Both removals are drawn on the same
    # original graph, not on two different residual forests.
    w, h = 252, 120
    fig = plt.figure(figsize=(w/72, h/72), dpi=300)
    labels = []
    cream, red = plt.get_cmap("OrRd")([0., 1.])
    blue = "#479DCE"
    titles = ("Minimum FVS + tree breaking", "Optimal dismantling set")
    assert len(routes) == len(titles) and routes[0][0].isdisjoint(routes[1][2])
    for i, (fvs, cuts, final) in enumerate(routes):
        assert fvs.isdisjoint(cuts) and fvs | cuts == final
        x = 4 + 126*i
        ax = fig.add_axes([x/w, 31/h, 118/w, 74/h])
        nx.draw_networkx_edges(G, pos, ax=ax, width=.7, alpha=.4,
                               edge_color="grey")
        colors = [red if v in fvs else blue if v in cuts else cream for v in G]
        nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=list(G),
                               node_color=colors, node_size=34,
                               edgecolors="k", linewidths=.4)
        ax.set(xlim=(-58.5, 59.5), ylim=(-36.5, 37.5), aspect="equal")
        ax.set_axis_off()
        labels.append(fig.text((x+59)/w, 1-3/h, titles[i], ha="center", va="top"))
        labels.append(fig.text(x/w, 1-7/h, "ab"[i], va="top", ha="left",
                               fontsize=9.5, fontweight="bold"))
        labels.append(fig.text((x+59)/w, 24/h, f"{len(final)} nodes removed",
                               ha="center", va="center"))
    handles = [Line2D([], [], ls="none", marker="o", markersize=34**.5,
                      markerfacecolor=color, markeredgecolor="k", markeredgewidth=.4,
                      label=label)
               for color, label in [(red, "Decycling nodes"), (blue, "Tree-breaking nodes")]]
    legend = fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
                        handlelength=1, handletextpad=.45, columnspacing=2,
                        borderpad=0, borderaxespad=0, bbox_to_anchor=(.5, 3/h))
    labels.append(legend)
    fig.canvas.draw()
    boxes = [s.get_window_extent(fig.canvas.get_renderer()) for s in labels]
    assert not any(a.overlaps(b) for a,b in combinations(boxes,2))
    assert all(fig.bbox.contains(*p) for box in boxes for p in box.get_points())
    fig.savefig(output, dpi=600, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    verify()
