"""MeshGraphNet (Pfaff et al., 2021) in plain PyTorch, plus a PhysicsNeMo wrapper.

Both models share one interface: forward(x, e, edge_index) -> (N, out), where
x (N, Fn) node inputs, e (E, Fe) edge inputs, edge_index (2, E) [sender, receiver].

One processor block (repeated `steps` times, each with its own weights):
    e_ij <- e_ij + MLP_e([e_ij, h_i, h_j])              edge update (i sender, j receiver)
    m_j   = sum_{i -> j} e_ij                           aggregate messages at the receiver
    h_j  <- h_j + MLP_n([h_j, m_j])                     node update
Residual updates keep 15 stacked blocks trainable; LayerNorm on encoder/processor
outputs keeps activations O(1). Aggregation runs in float32 even under fp16 autocast,
because a node may receive >100 messages (the rigid-body master has 108).
"""
from __future__ import annotations

import torch
from torch import nn


def mlp(n_in: int, hidden: int, n_out: int, layers: int = 2, layer_norm: bool = True) -> nn.Sequential:
    """`layers` = number of HIDDEN layers (paper and PhysicsNeMo: 2), then a linear output."""
    mods, d = [], n_in
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.ReLU()]
        d = hidden
    mods.append(nn.Linear(d, n_out))
    if layer_norm:
        mods.append(nn.LayerNorm(n_out))
    return nn.Sequential(*mods)


class ProcessorBlock(nn.Module):
    def __init__(self, hidden: int, layers: int, aggregation: str):
        super().__init__()
        if aggregation not in ("sum", "mean"):
            raise ValueError("aggregation must be 'sum' or 'mean'")
        self.aggregation = aggregation
        self.edge_mlp = mlp(3 * hidden, hidden, hidden, layers)
        self.node_mlp = mlp(2 * hidden, hidden, hidden, layers)

    def forward(self, h, g, edge_index):
        s, r = edge_index
        g = g + self.edge_mlp(torch.cat([g, h[s], h[r]], dim=-1))
        agg = torch.zeros(h.shape[0], g.shape[1], device=h.device, dtype=torch.float32)
        agg.index_add_(0, r, g.float())
        if self.aggregation == "mean":
            deg = torch.zeros(h.shape[0], device=h.device, dtype=torch.float32)
            deg.index_add_(0, r, torch.ones_like(r, dtype=torch.float32))
            agg = agg / deg.clamp(min=1).unsqueeze(-1)
        h = h + self.node_mlp(torch.cat([h, agg.to(h.dtype)], dim=-1))
        return h, g


class MeshGraphNet(nn.Module):
    def __init__(self, node_in: int, edge_in: int, out: int, hidden: int = 128, steps: int = 15,
                 layers: int = 2, aggregation: str = "sum"):
        super().__init__()
        self.node_encoder = mlp(node_in, hidden, hidden, layers)
        self.edge_encoder = mlp(edge_in, hidden, hidden, layers)
        self.blocks = nn.ModuleList(ProcessorBlock(hidden, layers, aggregation) for _ in range(steps))
        self.decoder = mlp(hidden, hidden, out, layers, layer_norm=False)

    def forward(self, x, e, edge_index):
        h, g = self.node_encoder(x), self.edge_encoder(e)
        for block in self.blocks:
            h, g = block(h, g, edge_index)
        return self.decoder(h)


class PhysicsNeMoMGN(nn.Module):
    """physicsnemo.models.meshgraphnet.MeshGraphNet behind the same (x, e, edge_index) interface."""

    def __init__(self, node_in: int, edge_in: int, out: int, hidden: int = 128, steps: int = 15,
                 layers: int = 2, aggregation: str = "sum"):
        super().__init__()
        from physicsnemo.models.meshgraphnet import MeshGraphNet as _MGN

        self.net = _MGN(input_dim_nodes=node_in, input_dim_edges=edge_in, output_dim=out,
                        processor_size=steps, hidden_dim_processor=hidden,
                        hidden_dim_node_encoder=hidden, hidden_dim_edge_encoder=hidden,
                        hidden_dim_node_decoder=hidden, num_layers_node_processor=layers,
                        num_layers_edge_processor=layers, num_layers_node_encoder=layers,
                        num_layers_edge_encoder=layers, num_layers_node_decoder=layers,
                        aggregation=aggregation)
        self._graph_key, self._graph = None, None

    def forward(self, x, e, edge_index):
        from torch_geometric.data import Data

        key = (edge_index.data_ptr(), edge_index.shape[1], x.shape[0])
        if key != self._graph_key:                       # static topology: build the PyG object once
            self._graph, self._graph_key = Data(edge_index=edge_index, num_nodes=x.shape[0]), key
        return self.net(x, e, self._graph)


MODELS = {"scipilot_mgn": MeshGraphNet, "physicsnemo_mgn": PhysicsNeMoMGN}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)