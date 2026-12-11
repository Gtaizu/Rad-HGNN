import math

import dgl
import dgl.function as fn
import torch
import torch.nn as nn
import torch.nn.functional as F
from dgl.nn.functional import edge_softmax


MAIN_TASK_ETYPES = {"circ_drug", "rev_circ_drug"}


class DyT(nn.Module):
    # https://jiachenzhu.github.io/DyT/
    # https://github.com/jiachenzhu/DyT/blob/main/dynamic_tanh.py
    # https://arxiv.org/pdf/2503.10622
    def __init__(self, num_features, alpha_init_value=0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1) * alpha_init_value)
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
    
    def forward(self, x):
        x = torch.tanh(self.alpha * x)
        return x * self.weight + self.bias

class GNNLayer(nn.Module):
    def __init__(
        self,
        in_dim,       
        out_dim,     
        node_dict,
        edge_dict,
        n_heads,
        dropout,
        use_norm=True,
        main_edge_weight=1.0,
    ):
        super(GNNLayer, self).__init__()


        self.in_dim = in_dim
        self.out_dim = out_dim
        self.bn = nn.BatchNorm1d(self.in_dim)
        self.node_dict = node_dict
        self.edge_dict = edge_dict
        self.num_types = len(node_dict)
        self.num_relations = len(edge_dict)
        self.total_rel = self.num_types * self.num_relations * self.num_types
        self.n_heads = n_heads
        self.d_k = out_dim // n_heads
        self.sqrt_dk = math.sqrt(self.d_k)
        self.att = None
        self.main_edge_weight = float(main_edge_weight)

        self.k_linears = nn.ModuleList()
        self.q_linears = nn.ModuleList()
        self.v_linears = nn.ModuleList()
        self.a_linears = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.use_norm = use_norm

        for t in range(self.num_types):
            self.k_linears.append(nn.Linear(in_dim, out_dim))
            self.q_linears.append(nn.Linear(in_dim, out_dim))
            self.v_linears.append(nn.Linear(in_dim, out_dim))
            
            self.a_linears.append(nn.Linear(out_dim, out_dim))
            if use_norm:
                self.norms.append(nn.Sequential(DyT(out_dim), nn.LayerNorm(out_dim)))

        self.relation_pri = nn.Parameter(
            torch.ones(self.num_relations, self.n_heads)
        )
        self.relation_att = nn.Parameter(
            torch.Tensor(self.num_relations, n_heads, self.d_k, self.d_k)
        )
        self.relation_msg = nn.Parameter(
            torch.Tensor(self.num_relations, n_heads, self.d_k, self.d_k)
        )
        self.skip = nn.Parameter(torch.ones(self.num_types))
        self.drop = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.relation_att)
        nn.init.xavier_uniform_(self.relation_msg)

    def _get_edge_weight(self, edge_weight_dict, canonical_etype, etype):
        if edge_weight_dict is None:
            return None
        if canonical_etype in edge_weight_dict:
            return edge_weight_dict[canonical_etype]
        if etype in edge_weight_dict:
            return edge_weight_dict[etype]
        return None

    def forward(self, G, h, edge_weight_dict=None):
        with G.local_scope():
            node_dict, edge_dict = self.node_dict, self.edge_dict
            for srctype, etype, dsttype in G.canonical_etypes:
                # print('node_dict[srctype]',node_dict[srctype])
                canonical_etype = (srctype, etype, dsttype)
                sub_graph = G[canonical_etype]
                k_linear = self.k_linears[node_dict[srctype]]
                v_linear = self.v_linears[node_dict[srctype]]
                q_linear = self.q_linears[node_dict[dsttype]]
             
                k = nn.CELU(alpha=3.0)(k_linear(h[srctype]).view(-1, self.n_heads, self.d_k))
                v = nn.CELU(alpha=3.0)(v_linear(h[srctype]).view(-1, self.n_heads, self.d_k))
                q = nn.CELU(alpha=3.0)(q_linear(h[dsttype]).view(-1, self.n_heads, self.d_k))
                # k = k_linear(h[srctype]).view(-1, self.n_heads, self.d_k)
                # v = v_linear(h[srctype]).view(-1, self.n_heads, self.d_k)
                # q = q_linear(h[dsttype]).view(-1, self.n_heads, self.d_k)     
                e_id = self.edge_dict[etype]

                relation_att = self.relation_att[e_id]
                relation_pri = self.relation_pri[e_id]
                relation_msg = self.relation_msg[e_id]

                k = nn.CELU(alpha=3.0)(torch.einsum("bij,ijk->bik", k, relation_att))
                v = nn.CELU(alpha=3.0)(torch.einsum("bij,ijk->bik", v, relation_msg))
                if self.main_edge_weight != 1.0 and etype in MAIN_TASK_ETYPES:
                    v = v * self.main_edge_weight
                sub_graph.srcdata["k"] = k
                sub_graph.dstdata["q"] = q
                sub_graph.srcdata["v_%d" % e_id] = v
                sub_graph.apply_edges(fn.v_dot_u("q", "k", "t"))
                attn_score = (
                    sub_graph.edata.pop("t").sum(-1)* relation_pri/ self.sqrt_dk)
                attn_score = edge_softmax(sub_graph, attn_score, norm_by="dst")
                edge_weight = self._get_edge_weight(
                    edge_weight_dict,
                    canonical_etype,
                    etype,
                )
                if edge_weight is not None:
                    edge_weight = edge_weight.to(attn_score.device).view(-1, 1)
                    if edge_weight.shape[0] != attn_score.shape[0]:
                        raise ValueError(
                            f"edge_weight for {canonical_etype} has "
                            f"{edge_weight.shape[0]} values, expected "
                            f"{attn_score.shape[0]}"
                        )
                    attn_score = attn_score * edge_weight
                sub_graph.edata["t"] = attn_score.unsqueeze(-1)

            G.multi_update_all(
                {
                    etype: (
                        fn.u_mul_e("v_%d" % e_id, "t", "m"),
                        fn.sum("m", "t"),
                    )
                    for etype, e_id in edge_dict.items()
                },
                cross_reducer="mean",
            )
            # G.edata["t"]

            new_h = {}
            for ntype in G.ntypes:
            
                n_id = node_dict[ntype]
                alpha = torch.sigmoid(self.skip[n_id])
                if "t" in G.nodes[ntype].data:
                    t = G.nodes[ntype].data["t"].view(-1, self.out_dim)
                else:
                    t = torch.zeros_like(h[ntype])
                trans_out = self.drop(nn.CELU(alpha=3.0)(self.a_linears[n_id](t)))
                trans_out = trans_out * alpha + h[ntype] * (1 - alpha)
                # print(trans_out.shape)
                if self.use_norm:
                    new_h[ntype] = self.norms[n_id](trans_out)
                else:
                    new_h[ntype] = trans_out
            return new_h


class circNet(nn.Module):
    def __init__(
        self,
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
    ):
        super(circNet, self).__init__()
        self.node_dict = node_dict
        self.edge_dict = edge_dict
        self.gcs = nn.ModuleList()
        self.drop = nn.Dropout(dropout)
        self.n_inp = n_inp
        self.n_hid = n_hid
        # self.n_out = n_out
        self.n_layers = n_layers
        self.use_input_gate = use_input_gate
        self.main_edge_weight = float(main_edge_weight)
        self.node_embeddings = nn.ParameterDict()
        if num_nodes_dict is not None:
            for ntype, num_nodes in num_nodes_dict.items():
                initial_emb = None
                if initial_node_embeddings is not None:
                    initial_emb = initial_node_embeddings.get(ntype)

                if initial_emb is not None:
                    initial_emb = torch.as_tensor(initial_emb, dtype=torch.float32)
                    expected_shape = (num_nodes, n_inp)
                    if tuple(initial_emb.shape) != expected_shape:
                        raise ValueError(
                            f"initial embedding for {ntype} must have shape "
                            f"{expected_shape}, got {tuple(initial_emb.shape)}"
                        )
                    emb = nn.Parameter(initial_emb.clone())
                else:
                    emb = nn.Parameter(torch.empty(num_nodes, n_inp))
                    nn.init.xavier_uniform_(emb)
                self.node_embeddings[ntype] = emb
        self.adapt_ws1a = nn.ModuleList()
        self.adapt_ws1b = nn.ModuleList()
        for t in range(len(node_dict)):
            self.adapt_ws1a.append(nn.Linear(n_inp, n_hid))
        self.adapt_ws = nn.ModuleList()
        for t in range(len(node_dict)):
            if self.use_input_gate:
                self.adapt_ws1b.append(nn.Linear(n_inp, n_hid))
        for _ in range(n_layers):
            self.gcs.append(
                GNNLayer(
                    n_hid,
                    n_hid,
                    node_dict,
                    edge_dict,
                    n_heads,
                    dropout,
                    use_norm=use_norm,
                    main_edge_weight=self.main_edge_weight,
                )
            )
        self.out = nn.Linear(n_hid, n_inp)

    def forward(self, G, feat_dict=None, edge_weight_dict=None):
        h = {}
        for ntype in G.ntypes:
            # print(ntype)
            n_id = self.node_dict[ntype]
            if feat_dict is not None and ntype in feat_dict:
                inp = feat_dict[ntype]
            elif ntype in self.node_embeddings:
                inp = self.node_embeddings[ntype]
            else:
                inp = G.nodes[ntype].data["inp"]

            h_candidate = nn.CELU(alpha=3.0)(self.adapt_ws1a[n_id](inp))
            if self.use_input_gate:
                h[ntype] = h_candidate * torch.sigmoid(self.adapt_ws1b[n_id](inp))
            else:
                h[ntype] = h_candidate
            h[ntype] = self.drop(h[ntype])
 
        for i in range(self.n_layers):
            h = self.gcs[i](G, h, edge_weight_dict=edge_weight_dict)

        for ntype in G.ntypes:
            h[ntype] = self.out(h[ntype])
            
        return h
