import time
from pathlib import Path
import networkx as nx
import torch
from .env import Graph_Decycler
from .model import GNNmodel
from .GFlow_utils import seed_all, networkx_to_pyg

def load_Flow_model(device):
    flow_model = GNNmodel(2, 0, graph_level_output=1, num_layers=2,
                          hidden_dim=128, learn_eps=True, conv='Gin').to(device)
    save_dict = torch.load(Path(__file__).with_name('alg.pt'), map_location=device, weights_only=True)
    flow_model.load_state_dict(save_dict["model_flow"])
    return flow_model
@torch.no_grad()
def eval_graph(graph, seed=9, step_ratio=0.001, flow=False,
               device=torch.device("cuda" if torch.cuda.is_available() else 'cpu')):

    pf_model = GNNmodel(2, 1, graph_level_output=0,num_layers=2,
                              hidden_dim=128, learn_eps=True,conv='Gin').to(device)
    flow_model = GNNmodel(2, 0, graph_level_output=1, num_layers=2,
                                   hidden_dim=128,learn_eps=True,conv='Gin').to(device)

    save_dict = torch.load(Path(__file__).with_name('alg.pt'), map_location=device, weights_only=True)
    pf_model.load_state_dict(save_dict["model"])
    flow_model.load_state_dict(save_dict["model_flow"])
    seed_all(seed)
    pyg_graph = networkx_to_pyg(graph).to(device)
    env = Graph_Decycler(graph)
    state = env.get_graph_state()
    pyg_graph.x = torch.from_numpy(state).long().to(device)
    done = False
    action_list = []
    flow_list = []
    t1 = time.time()
    while not done:
        valid_action = env.valid_action()
        pf = pf_model(pyg_graph).reshape(-1).double()
        pf = pf[valid_action].softmax(dim=0)
        step = max(int(step_ratio * env.num_actions()), 1)
        action = valid_action[torch.multinomial(pf, num_samples=step).cpu()].tolist()
        if flow:
            f = flow_model(pyg_graph)[1].item()
            flow_list.append(f)
        state, _, done = env.step(action)
        if type(action) == int:
            action = [action]
        action_list.extend(action)
        pyg_graph.x = torch.from_numpy(state).long().to(device)
    t2 = time.time()
    result = {
        'decycle_list': action_list,
        'time': t2 - t1,
        'score': len(action_list) / nx.number_of_nodes(graph),
        'flow': flow_list
    }
    return result


if __name__ == '__main__':
    a = nx.barabasi_albert_graph(20, 2)
    print(eval_graph(graph=a, flow=True))
