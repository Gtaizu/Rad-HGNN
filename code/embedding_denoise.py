import dgl
import torch
import torch.nn as nn

MAIN_TASK_ETYPES = {"circ_drug", "rev_circ_drug"}


class FullGraphDenoisingGate(nn.Module):
    """Use the circ-drug-only view as a reference to denoise full-graph embeddings.

    The wrapped encoder is shared between the full graph and the main-task-only
    graph. Attention and message passing are unchanged; denoising happens only
    after both embedding views are produced.
    """

    def __init__(
        self,
        encoder_cls,
        node_dict,
        edge_dict,
        n_inp,
        n_hid,
        n_layers,
        n_heads,
        dropout,
        num_nodes_dict=None,
        initial_node_embeddings=None,
        use_norm=True,
        use_input_gate=True,
        main_edge_weight=1.0,
        denoise_node_types="circ,drug",
        denoise_gate_hidden=128,
        denoise_gate_dropout=0.1,
        denoise_gate_mode="node",
        denoise_gate_bias_init=-2.0,
        denoise_gate_weight=0.001,
    ):
        super().__init__()
        self.node_dict = node_dict
        self.edge_dict = edge_dict
        self.num_nodes_dict = num_nodes_dict
        self.denoise_gate_mode = str(denoise_gate_mode).lower()
        self.denoise_gate_weight = float(denoise_gate_weight)
        self.denoise_node_types = [
            ntype.strip()
            for ntype in str(denoise_node_types).split(",")
            if ntype.strip()
        ]
        self._main_graph_cache = {}
        self._last_auxiliary_losses = None
        self._last_stats = {}

        if self.denoise_gate_mode not in {"node", "dim"}:
            raise ValueError(
                "denoise_gate_mode must be 'node' or 'dim', "
                f"got {denoise_gate_mode}"
            )

        unknown_ntypes = sorted(set(self.denoise_node_types) - set(node_dict))
        if unknown_ntypes:
            raise ValueError(
                "denoise_node_types contains unknown node types: "
                + ", ".join(unknown_ntypes)
            )

        self.encoder = encoder_cls(
            node_dict,
            edge_dict,
            n_inp=n_inp,
            n_hid=n_hid,
            n_layers=n_layers,
            n_heads=n_heads,
            dropout=dropout,
            num_nodes_dict=num_nodes_dict,
            initial_node_embeddings=initial_node_embeddings,
            use_norm=use_norm,
            use_input_gate=use_input_gate,
            main_edge_weight=main_edge_weight,
        )

        gate_out_dim = 1 if self.denoise_gate_mode == "node" else n_inp
        self.gates = nn.ModuleDict()
        for ntype in self.denoise_node_types:
            gate = nn.Sequential(
                nn.Linear(n_inp * 4, denoise_gate_hidden),
                nn.CELU(alpha=3.0),
                nn.Dropout(denoise_gate_dropout),
                nn.Linear(denoise_gate_hidden, gate_out_dim),
            )
            nn.init.constant_(gate[-1].bias, float(denoise_gate_bias_init))
            self.gates[ntype] = gate

    @property
    def gcs(self):
        return self.encoder.gcs

    def _graph_cache_key(self, G):
        edge_counts = tuple(
            G.num_edges(etype=canonical_etype)
            for canonical_etype in G.canonical_etypes
        )
        return (id(G), G.device, edge_counts)

    def _build_main_task_graph(self, G):
        key = self._graph_cache_key(G)
        cached_graph = self._main_graph_cache.get(key)
        if cached_graph is not None:
            return cached_graph

        num_nodes_dict = {
            ntype: G.num_nodes(ntype)
            for ntype in G.ntypes
        }
        data_dict = {}
        for canonical_etype in G.canonical_etypes:
            _, etype, _ = canonical_etype
            if etype in MAIN_TASK_ETYPES:
                src, dst = G.edges(etype=canonical_etype)
                data_dict[canonical_etype] = (src.clone(), dst.clone())
            else:
                empty = torch.empty(0, dtype=torch.long, device=G.device)
                data_dict[canonical_etype] = (empty, empty)

        main_graph = dgl.heterograph(
            data_dict,
            num_nodes_dict=num_nodes_dict,
            device=G.device,
        )
        for ntype in G.ntypes:
            for data_name, data_value in G.nodes[ntype].data.items():
                main_graph.nodes[ntype].data[data_name] = data_value

        self._main_graph_cache[key] = main_graph
        return main_graph

    def _gate_input(self, h_full, h_main):
        delta = h_full - h_main
        return torch.cat(
            [
                h_full,
                h_main,
                delta.abs(),
                h_full * h_main,
            ],
            dim=-1,
        )

    def _main_task_edge_weights(self, edge_weight_dict):
        if edge_weight_dict is None:
            return None

        main_edge_weight_dict = {}
        for canonical_etype, edge_weight in edge_weight_dict.items():
            if isinstance(canonical_etype, tuple):
                _, etype, _ = canonical_etype
            else:
                etype = canonical_etype
            if etype in MAIN_TASK_ETYPES:
                main_edge_weight_dict[canonical_etype] = edge_weight
        return main_edge_weight_dict

    def embedding_views(self, G, feat_dict=None, edge_weight_dict=None):
        """Return full-graph and circ-drug-only embeddings without gate fusion."""
        G_main = self._build_main_task_graph(G)
        h_full = self.encoder(
            G,
            feat_dict=feat_dict,
            edge_weight_dict=edge_weight_dict,
        )
        h_main = self.encoder(
            G_main,
            feat_dict=feat_dict,
            edge_weight_dict=self._main_task_edge_weights(edge_weight_dict),
        )
        return h_full, h_main

    def forward(self, G, return_all=False, feat_dict=None, edge_weight_dict=None):
        h_full, h_main = self.embedding_views(
            G,
            feat_dict=feat_dict,
            edge_weight_dict=edge_weight_dict,
        )

        h_denoised = dict(h_full)
        gate_losses = []
        stats = {}
        for ntype in self.denoise_node_types:
            gate = torch.sigmoid(self.gates[ntype](self._gate_input(
                h_full[ntype],
                h_main[ntype],
            )))
            delta = h_full[ntype] - h_main[ntype]
            h_denoised[ntype] = h_full[ntype] - gate * delta
            gate_losses.append(gate.mean())
            stats[f"{ntype}_gate_mean"] = gate.detach().mean().item()
            stats[f"{ntype}_gate_std"] = gate.detach().std(unbiased=False).item()

        if gate_losses:
            raw_gate_loss = torch.stack(gate_losses).mean()
        else:
            device = next(self.parameters()).device
            raw_gate_loss = torch.zeros((), device=device)

        total_gate_loss = self.denoise_gate_weight * raw_gate_loss
        self._last_auxiliary_losses = {
            "denoise_gate": raw_gate_loss,
            "denoise_total": total_gate_loss,
        }
        self._last_stats = stats

        if return_all:
            return h_denoised, h_full, h_main, self._last_auxiliary_losses
        return h_denoised

    def auxiliary_losses(self):
        if self._last_auxiliary_losses is None:
            return {}
        return self._last_auxiliary_losses

    def denoise_stats(self):
        return dict(self._last_stats)
