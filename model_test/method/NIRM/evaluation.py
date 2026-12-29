from pathlib import Path
import torch
from .Model import NIRM
from .Utils import to_gnngraph


def ranking(graph):
    device = torch.device('cpu')
    path = Path(__file__).parent / 'checkpoints/NIRM_onepass.pkl'
    model = LoadModel(path, NIRM(), device).eval()
    data = to_gnngraph(graph.copy()).to(device)
    with torch.no_grad():
        scores = model(data.x, data.edge_index, data.num_nodes).flatten().tolist()
    return [int(v) for v, _ in sorted(zip(graph, scores), key=lambda item: -item[1])]


def LoadModel(path, model,device):

    checkpoint = torch.load(path, map_location=device, weights_only=True)
    state_dict = checkpoint["model_state_dict"]
    new_state_dict = {}
    for name, params in state_dict.items():
        if "att_l" in name:
            name = name.replace("att_l", "att_src")
        elif "att_r" in name:
            name = name.replace("att_r", "att_dst")
        elif "lin_l" in name:
            name = name.replace("lin_l", "lin")
        elif "lin_r" in name:
            name = name.replace("lin_r", "lin")
        new_state_dict[name] = params

    model.load_state_dict(new_state_dict)

    return model.to(device)
