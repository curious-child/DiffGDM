
import networkx as nx
import numpy
import numpy as np



class Graph_Decycler:
    def __init__(self, Graph):
        self.graph = Graph
        # self.reward = 0
        self.num_nodes = nx.number_of_nodes(self.graph)
        self.degree=np.array(self.graph.degree())[:,1]
        Nodes_original1 = self.graph.nodes()  # 记录原始节点
        self.g_nx_core = nx.k_core(self.graph, 2)  # 获取网络的2核
        Nodes_core1 = self.g_nx_core.nodes()  # 记录2核节点
        Nodes_removed1 = list(set(Nodes_original1) - set(Nodes_core1))  # 记录移除的节点
        self.graph_feat = np.full(self.num_nodes, fill_value=1, dtype=np.float16)
        if len(Nodes_removed1) != 0:  # 检测是否存在需要移除的节点
            self.graph_feat[Nodes_removed1] = 0  # 将其标记为0

    def step(self, action):  # [1]
        if type(action) == list:
            for i in action:
                assert i in self.valid_action()
            Nodes_original1 = self.g_nx_core.copy().nodes()
            self.g_nx_core.remove_nodes_from(action)  # [023456]
        elif type(action) ==int or type(action) ==numpy.int64:
            if action == -1:
                return self.graph_feat, self.get_reward(), self.is_terminal()
            assert action in self.valid_action()  # 保证动作节点依然存在(为1)
            Nodes_original1 = self.g_nx_core.copy().nodes()  # [0123456]
            self.g_nx_core.remove_node(action)  # [023456]
        else:
            print('type of action is not valid,type is {}'.format(type(action)))
            raise NotImplementedError
        self.g_nx_core = nx.k_core(self.g_nx_core, 2)  # 获取移除上述节点后网络的2核
        Nodes_core1 = self.g_nx_core.nodes()  # 记录2核节点 #[023456]
        Nodes_removed1 = list(set(Nodes_original1) - set(Nodes_core1))  # [1]记录移除的节点
        # self.action_seq.extend(Nodes_removed1)  # [71]
        self.graph_feat[Nodes_removed1] = 0
        # self.graph_feat[action] = 2
        # self.reward=self.reward-self.graph_feat.mean()
        return self.graph_feat, 0, self.is_terminal()

    def get_graph_state(self):
        return self.graph_feat

    def is_terminal(self):
        return (self.graph_feat != 1).all()

    def get_reward(self):
        pass
        # return nx.number_of_edges(nx.subgraph(self.graph,actions))
        # return np.array(nx.degree(self.graph, nbunch=actions))
        # return -(self.graph_feat == 2).sum()

    def valid_action(self):
        return np.where(self.graph_feat == 1)[0]

    def num_actions(self):
        return len(self.valid_action())

    def invalid_action(self):
        return np.where(self.graph_feat !=1)[0]

