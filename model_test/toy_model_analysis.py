"""Verify the six sets shown in the original vector illustration (Fig. 5)."""
import json
import math
import random
import networkx as nx
from result_cache import ROOT

GRAPH_SEED = 19
TARGET_PERCENT = 10
METHODS = (
    ("CoreDiffGDM_base", "DiffGDM_base"),
    ("CoreDiffGDM", "DiffGDM"),
    ("BPD", "BPD"),
)


def random_connected_caveman(l, k, seed=None):
    """Original generator: reconnect each clique to the preceding clique."""
    if seed is not None:
        random.seed(seed)

    graph = nx.caveman_graph(l, k)
    for start in range(0, l * k, k):
        this_clique = list(range(start, start + k))
        u = random.choice(this_clique)
        other_start = (start - k) % (l * k)
        other_clique = list(range(other_start, other_start + k))
        v = random.choice(other_clique)
        if u != v:
            this_clique.remove(u)
            graph.remove_edge(u, random.choice(this_clique))
            graph.add_edge(u, v)
    return graph


def build_toy_graph():
    """Return the original 20-clique, four-nodes-per-clique, seed-19 graph."""
    graph = random_connected_caveman(20, 4, seed=GRAPH_SEED)
    graph.remove_edges_from(nx.selfloop_edges(graph))
    graph.remove_nodes_from(list(nx.isolates(graph)))
    return nx.convert_node_labels_to_integers(graph)


def validate_method(graph, row):
    for key in ("decycle_nodes", "dismantle_nodes"):
        nodes = row[key]
        if len(nodes) != len(set(nodes)) or not set(nodes) <= set(graph):
            raise ValueError(f"Invalid {key}: {row['method']}")
    forest = graph.copy()
    forest.remove_nodes_from(row["decycle_nodes"])
    if forest.number_of_nodes() and not nx.is_forest(forest):
        raise ValueError(f"Invalid FVS: {row['method']}")
    remainder = graph.copy()
    remainder.remove_nodes_from(row["dismantle_nodes"])
    largest = max(map(len, nx.connected_components(remainder)), default=0)
    if largest > math.ceil(len(graph) * TARGET_PERCENT / 100):
        raise ValueError(f"Dismantling threshold not met: {row['method']}")

def verify():
    G = build_toy_graph()
    members = json.loads((ROOT/'toy_network/toy_markers.json').read_bytes())['members_in_panel_order']
    if len(G)!=80 or len(members)!=6:
        raise ValueError('Expected six panels on 80 nodes')
    for (_,m),a,b in zip(METHODS, members[::2], members[1::2]):
        validate_method(G,dict(method=m,decycle_nodes=a,dismantle_nodes=b))
        print(m,len(a),len(b))


if __name__=='__main__':
    verify()
