import datetime
import logging

import torch

from Method import (
    build_graph_metadata,
    build_mask_src,
    configure_logging,
    load_graph,
)
from train_config import parse_train_args
from trainer import fivefold_cv
from utils import setup_seed


EDGE_TYPE_TO_PREDICT = ("circ", "circ_drug", "drug")
OPTIMIZER_NAME = "AdamW"


def main():
    args = parse_train_args()

    configure_logging(args, OPTIMIZER_NAME)
    setup_seed(args.seed)
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")

    run_mode = "5-fold cross validation"
    print(f"Run mode: {run_mode}")
    logging.info("Run mode: %s", run_mode)

    graph = load_graph(args.graphs_path).to(device)
    node_dict, edge_dict, num_nodes_dict = build_graph_metadata(graph)
    full_mask_src = build_mask_src(graph, EDGE_TYPE_TO_PREDICT)

    fivefold_cv(
        args,
        device,
        node_dict,
        edge_dict,
        num_nodes_dict,
        graph,
        full_mask_src,
        EDGE_TYPE_TO_PREDICT,
    )

    logging.info(
        "\nTraining ends at : %s",
        datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )


if __name__ == "__main__":
    main()
