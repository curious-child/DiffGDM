"""NIRM inputs for a simple undirected graph, in the supplied node order."""
import igraph as ig
import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data


def to_gnngraph(g):
    g = nx.convert_node_labels_to_integers(g)
    edges = torch.tensor(list(g.to_directed().edges),dtype=torch.long).t().contiguous()
    graph = ig.Graph(len(g),list(g.edges()))

    def norm(values):
        x = np.asarray(values, dtype=np.float64)
        return x / x.max() if x.max() else x

    # Degree, distinct neighbours within two hops, mean neighbour degree,
    # local clustering and bias. Keep the feature columns contiguous.
    features = np.array([
        norm(graph.degree()),
        norm(np.array(graph.neighborhood_size(order=2))-1),
        norm(graph.knn()[0]),
        graph.transitivity_local_undirected(mode='zero'),
        np.ones(len(g))
    ]).T.astype(np.float32)
    return Data(x=torch.from_numpy(features), edge_index=edges)
