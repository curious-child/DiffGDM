"""Direct FVS-membership prediction. Inputs are graph structure only."""

import torch
from torch import nn

from models.layer.AGNNConv import AGNNConv, ScalarEmbeddingSine1D
from models.Diffusion_model.diffusion_encoder_nn import GroupNorm32, zero_module


class DirectFVSAGNN(nn.Module):
    """The active gated AGNN layers and output head of T2TGNNEncoder, without time."""

    def __init__(self, config, *, profile):
        super().__init__()
        if config["gconv"] != "AGNNConv" or not config["gconv_param"]["sparse"]:
            raise ValueError("Expected the sparse AGNN backbone")
        h, layers = config["hidden_dim"], config["n_layers"]
        self.h = h
        self.pos = ScalarEmbeddingSine1D(h)
        self.node_embed = nn.Linear(h, h)
        self.layers = nn.ModuleList(AGNNConv(h, h, **config["gconv_param"]) for _ in range(layers))
        self.per_layer_out = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(h, elementwise_affine=config["learn_norm"]),
                          nn.SiLU(), zero_module(nn.Linear(h, h))) for _ in range(layers)
        )
        # The two frozen project trees differ in this non-parameterized setting.
        # Matching each stage explicitly avoids importing a platform-dependent default.
        groups = {"training": 16, "figure3_inference": 32}[profile]
        self.out = nn.Sequential(GroupNorm32(groups, h), nn.ReLU(), nn.Conv2d(h, 2, 1))

    def forward(self, edge_index, num_nodes):
        # Identical constant graph input for all nodes; labels never enter this method.
        x = self.node_embed(self.pos(self.node_embed.weight.new_ones(num_nodes)))
        e = x.new_zeros((edge_index.shape[1], self.h))
        for layer, out_layer in zip(self.layers, self.per_layer_out):
            dx, de = layer(x, edge_index, e)
            x, e = x + dx, e + out_layer(de)
        return self.out(x.T[None, :, :, None])[0, :, :, 0].T

    @torch.no_grad()
    def membership_scores(self, edge_index, num_nodes):
        return self(edge_index, num_nodes).softmax(dim=-1)[:, 1]
