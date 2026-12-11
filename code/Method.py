import datetime
import logging
import os

import dgl

from embedding_denoise import FullGraphDenoisingGate
from model import circNet
from node_init import load_similarity_initial_embeddings
from utils import HeteroDotProductPredictor


MODEL_DROPOUT = 0.2
MAIN_EDGE_WEIGHT = 2.5
CIRC_SIM_PATH = "./data/gene_seq_sim.csv"
DRUG_SIM_PATH = "./data/drug_str_sim.csv"
DENOISE_NODE_TYPES = "circ,drug"
DENOISE_GATE_WEIGHT = 0
DENOISE_GATE_HIDDEN = 128
DENOISE_GATE_DROPOUT = 0.1
DENOISE_GATE_MODE = "node"
DENOISE_GATE_BIAS_INIT = -2.0
DENOISE_PRINT_STATS = True


def log_and_print(message):
    print(message)
    logging.info(message)


def configure_logging(args, optimizer_name="AdamW"):
    log_name = "log_" + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + ".log"
    if args.log_file:
        log_name = args.log_file + ".log"

    os.makedirs(args.log_path, exist_ok=True)
    log_file_path = os.path.join(args.log_path, log_name)
    logging.basicConfig(filename=log_file_path, level=logging.DEBUG, force=True)

    logging.info("===== Training Hyper Parameters =====")
    logging.info("n_epoch: %s", args.n_epoch)
    logging.info("n_inp: %s", args.n_inp)
    logging.info("n_hid: %s", args.n_hid)
    logging.info("n_layers: %s", args.n_layers)
    logging.info("n_heads: %s", args.n_heads)
    logging.info("main_edge_weight: %s", MAIN_EDGE_WEIGHT)
    logging.info("clip: %s", args.clip)
    logging.info("dropout: %s", MODEL_DROPOUT)
    logging.info("k_neg: %s", args.k_neg)
    logging.info("k_neg_test: %s", args.k_neg_test)
    logging.info("lr: %s", args.lr)
    logging.info("weight_decay: %s", args.weight_decay)
    logging.info("optimizer: %s", optimizer_name)
    logging.info("decoder: normalized dot product")
    logging.info("dot_scale: %s", args.dot_scale)
    logging.info("embedding_denoise: enabled")
    logging.info("denoise_node_types: %s", DENOISE_NODE_TYPES)
    logging.info("denoise_gate_weight: %s", DENOISE_GATE_WEIGHT)
    logging.info("denoise_gate_hidden: %s", DENOISE_GATE_HIDDEN)
    logging.info("denoise_gate_dropout: %s", DENOISE_GATE_DROPOUT)
    logging.info("denoise_gate_mode: %s", DENOISE_GATE_MODE)
    logging.info("denoise_gate_bias_init: %s", DENOISE_GATE_BIAS_INIT)
    logging.info("denoise_print_stats: %s", DENOISE_PRINT_STATS)
    logging.info("node_embedding: circ/drug similarity SVD init + learnable parameters")
    logging.info("circ_sim_path: %s", CIRC_SIM_PATH)
    logging.info("drug_sim_path: %s", DRUG_SIM_PATH)
    logging.info("comments: %s", args.comments)
    logging.info("log file path: %s", log_file_path)
    logging.info("graphs_path: %s", args.graphs_path)

    log_and_print(
        "Config | encoder=meta-relation heterogeneous graph transformer | "
        f"decoder=normalized dot(dot_scale={args.dot_scale}) | "
        f"epoch={args.n_epoch} | lr={args.lr} | "
        f"weight_decay={args.weight_decay} | "
        f"main_edge_weight={MAIN_EDGE_WEIGHT} | "
        "embedding_denoise=enabled"
    )
    log_and_print(
        "Loss | link=BCEWithLogits(pos circ-drug vs sampled negatives) | "
        "embedding_denoise=gate_pullback_penalty | total=link+auxiliary"
    )
    log_and_print(
        "Metrics | sigmoid applied once at eval | ACC/F1 use best-F1 THR | "
        "ACC_05/F1_05 use fixed 0.5"
    )
    logging.info("=====================================")
    logging.info(
        "\nTraining starts at : %s",
        datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )


def load_graph(graphs_path):
    graph_list, _ = dgl.load_graphs(graphs_path)
    if not graph_list:
        raise ValueError(f"No graphs were found in {graphs_path}")

    graph = graph_list[0]
    if len(graph_list) > 1:
        log_and_print(
            f"Loaded {len(graph_list)} graphs from {graphs_path}; "
            "using the first graph for 5-fold cross validation."
        )
    log_and_print(format_graph_summary("G", graph))
    return graph


def format_graph_summary(name, graph):
    node_text = ", ".join(
        f"{ntype}={graph.num_nodes(ntype)}"
        for ntype in graph.ntypes
    )
    total_edges = sum(graph.num_edges(etype=etype) for etype in graph.canonical_etypes)
    pred_edges = (
        graph.num_edges(etype=("circ", "circ_drug", "drug"))
        if ("circ", "circ_drug", "drug") in graph.canonical_etypes
        else 0
    )
    return (
        f"{name} | nodes: {node_text} | "
        f"edge_types={len(graph.canonical_etypes)} | edges={total_edges} | "
        f"circ_drug={pred_edges}"
    )


def build_graph_metadata(graph):
    node_dict = {ntype: idx for idx, ntype in enumerate(graph.ntypes)}
    edge_dict = {etype: idx for idx, etype in enumerate(graph.etypes)}
    num_nodes_dict = {ntype: graph.num_nodes(ntype) for ntype in graph.ntypes}
    return node_dict, edge_dict, num_nodes_dict


def build_predictor(args, device):
    return HeteroDotProductPredictor(
        normalize=True,
        scale=args.dot_scale,
    ).to(device)


def build_model(args, device, node_dict, edge_dict, num_nodes_dict):
    initial_node_embeddings = load_similarity_initial_embeddings(
        circ_sim_path=CIRC_SIM_PATH,
        drug_sim_path=DRUG_SIM_PATH,
        num_nodes_dict=num_nodes_dict,
        emb_dim=args.n_inp,
    )

    model = FullGraphDenoisingGate(
        circNet,
        node_dict,
        edge_dict,
        n_inp=args.n_inp,
        n_hid=args.n_hid,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        dropout=MODEL_DROPOUT,
        num_nodes_dict=num_nodes_dict,
        initial_node_embeddings=initial_node_embeddings,
        use_norm=True,
        use_input_gate=False,
        main_edge_weight=MAIN_EDGE_WEIGHT,
        denoise_node_types=DENOISE_NODE_TYPES,
        denoise_gate_hidden=DENOISE_GATE_HIDDEN,
        denoise_gate_dropout=DENOISE_GATE_DROPOUT,
        denoise_gate_mode=DENOISE_GATE_MODE,
        denoise_gate_bias_init=DENOISE_GATE_BIAS_INIT,
        denoise_gate_weight=DENOISE_GATE_WEIGHT,
    ).to(device)

    denoise_msg = (
        "Embedding denoise: full graph is the primary view; "
        "circ-drug-only view is used as a post-GNN denoising reference."
    )
    print(denoise_msg)
    logging.info(denoise_msg)
    return model


def build_mask_src(graph, edge_type):
    src_type, _, _ = edge_type
    src, dst = graph.edges(etype=edge_type)
    src = src.detach().cpu().numpy()
    dst = dst.detach().cpu().numpy()
    mask_src = [set() for _ in range(graph.num_nodes(src_type))]
    for src_id, dst_id in zip(src, dst):
        mask_src[int(src_id)].add(int(dst_id))
    return mask_src
