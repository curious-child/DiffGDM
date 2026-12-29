import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data


def to_gnngraph(g,graph_name,features):
    g=nx.convert_node_labels_to_integers(g)
    g = g.to_directed() if not nx.is_directed(g) else g
    if isinstance(g, (nx.MultiGraph, nx.MultiDiGraph)):
        edges = list(g.edges(keys=False))
    else:
        edges = list(g.edges)
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous().view(2, -1)

    if "None" in features:
        x = np.ones((g.number_of_nodes(), 1))

    elif "one-hot" in features:
        x=np.identity(g.number_of_nodes())
    else:
        x = np.column_stack(
            tuple(
                list(nx.get_node_attributes(g,feature).values()) for feature in features
            )
        )

    x = torch.from_numpy(x).to(torch.float)

    return Data(x=x,edge_index=edge_index,graph_name=graph_name)

def load_model(path: str,model,device) :
    """
    Loads a model checkpoint.

    :param path: Path where checkpoint is saved.
    :return: The loaded model,loaded network parameters.
    """

    # Load model and args
    state = torch.load(path, map_location="cpu", weights_only=True)

    loaded_net_param = state["net_param"]

    loaded_state_dict = state['state_dict']

    if torch.equal(loaded_state_dict["encoder_conv_layers.0.lin_src.weight"],loaded_state_dict["encoder_conv_layers.0.lin_dst.weight"]):
        loaded_state_dict["encoder_conv_layers.0.lin.weight"]=loaded_state_dict["encoder_conv_layers.0.lin_src.weight"]
    if torch.equal(loaded_state_dict["encoder_conv_layers.1.lin_src.weight"],loaded_state_dict["encoder_conv_layers.1.lin_dst.weight"]):
        loaded_state_dict["encoder_conv_layers.1.lin.weight"]=loaded_state_dict["encoder_conv_layers.1.lin_src.weight"]
    loaded_net_param["device"] = device
    model = model(gnn_name=loaded_net_param["gnn_name"], net_param=loaded_net_param).to(
        loaded_net_param["device"])
    model.load_state_dict(loaded_state_dict,strict=False)


    return model,loaded_net_param

def load_graph_model(path: str, device, infer_para=None) :
    """
    Loads a model checkpoint.

    :param path: Path where checkpoint is saved.
    :return: The loaded model,loaded network parameters.
    """

    # Load model and args
    from ..models import graph_models
    state = torch.load(path, map_location="cpu", weights_only=True)

    loaded_net_param = state["net_param"]
    loaded_state_dict = state['state_dict']
    if infer_para is not None:
        loaded_net_param.update(infer_para)


    model = graph_models(gnn_name=loaded_net_param["gnn_name"], net_param=loaded_net_param).to(
        device)
    model.load_state_dict(loaded_state_dict,strict=False)
    model = model.to(device)

    return model,loaded_net_param

def extract_list_del(l1,end,start=0,):
    l2=l1[start:end]
    del l1[start:end]
    return l2,l1
