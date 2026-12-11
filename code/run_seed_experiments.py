import csv
import datetime
import logging
import os

import numpy as np
import torch

from Method import (
    ablate_graphs,
    build_graph_metadata,
    build_mask_src,
    load_graphs,
)
from train_config import build_arg_parser, str2bool
from trainer import fivefold_cv
from utils import setup_seed


BEST_F1_METRIC_MAP = {
    "AUC": "AUC",
    "AUPR": "AUPR",
    "F1": "F1",
    "ACC": "ACC",
    "RECALL": "RECALL",
    "SPE": "SPE",
    "PRE": "PRE",
    "MCC": "MCC",
    "BS": "BS",
}

FIXED_05_METRIC_MAP = {
    "AUC": "AUC",
    "AUPR": "AUPR",
    "F1": "F1_05",
    "ACC": "ACC_05",
    "RECALL": "RECALL_05",
    "SPE": "SPE_05",
    "PRE": "PRE_05",
    "MCC": "MCC_05",
    "BS": "BS",
}


def build_parser():
    parser = build_arg_parser()
    parser.add_argument(
        "--seed_start",
        type=int,
        default=1,
        help="first random seed, inclusive",
    )
    parser.add_argument(
        "--seed_end",
        type=int,
        default=100,
        help="last random seed, inclusive",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./seed_experiment_results",
        help="directory used to save the two seed-summary CSV files",
    )
    parser.add_argument(
        "--best_f1_csv",
        type=str,
        default="seed_1_100_best_f1_threshold.csv",
        help="CSV filename for metrics computed with each fold's best-F1 threshold",
    )
    parser.add_argument(
        "--fixed_05_csv",
        type=str,
        default="seed_1_100_fixed_05_threshold.csv",
        help="CSV filename for metrics computed with a fixed 0.5 threshold",
    )
    parser.add_argument(
        "--resume",
        type=str2bool,
        default=True,
        help="skip seeds already present in both output CSV files",
    )
    return parser


def configure_experiment_logging(args):
    os.makedirs(args.log_path, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(args.log_path, f"seed_experiment_{timestamp}.log")
    logging.basicConfig(filename=log_file, level=logging.DEBUG, force=True)
    logging.info("Seed experiment log: %s", log_file)
    print(f"Seed experiment log: {log_file}")


def metric_columns():
    metrics = ["AUC", "AUPR", "F1", "ACC", "RECALL", "SPE", "PRE", "MCC", "BS"]
    columns = ["seed"]
    columns.extend(f"best_{metric}" for metric in metrics)
    columns.extend(f"last_{metric}" for metric in metrics)
    return columns


def initialize_csv(path, resume):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if resume and os.path.exists(path):
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=metric_columns())
        writer.writeheader()


def completed_seeds(path):
    if not os.path.exists(path):
        return set()
    with open(path, "r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return {
            int(row["seed"])
            for row in reader
            if row.get("seed") not in {None, ""}
        }


def average_metric_lists(metric_lists):
    return {
        metric_name: float(np.mean(values))
        for metric_name, values in metric_lists.items()
    }


def format_value(value):
    return f"{float(value):.6f}"


def build_csv_row(seed, best_avg, last_avg, metric_map):
    row = {"seed": seed}
    for output_metric, source_metric in metric_map.items():
        row[f"best_{output_metric}"] = format_value(best_avg[source_metric])
        row[f"last_{output_metric}"] = format_value(last_avg[source_metric])
    return row


def append_row(path, row):
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=metric_columns())
        writer.writerow(row)


def run_seed(args, seed, device, node_dict, edge_dict, num_nodes_dict, graph, full_mask_src):
    args.seed = seed
    setup_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    edge_type = ("circ", "circ_drug", "drug")
    logging.info("===== Seed %d starts =====", seed)
    print(f"===== Seed {seed} starts =====")

    best_lists, last_lists = fivefold_cv(
        args,
        device,
        node_dict,
        edge_dict,
        num_nodes_dict,
        graph,
        full_mask_src,
        edge_type,
    )
    best_avg = average_metric_lists(best_lists)
    last_avg = average_metric_lists(last_lists)

    logging.info("===== Seed %d finished =====", seed)
    print(f"===== Seed {seed} finished =====")
    return best_avg, last_avg


def main():
    args = build_parser().parse_args()
    if args.seed_start > args.seed_end:
        raise ValueError("seed_start must be <= seed_end")

    args.fivefold = True
    configure_experiment_logging(args)
    setup_seed(args.seed_start)

    if torch.cuda.is_available():
        torch.cuda.set_device(args.cuda)
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    logging.info("Device: %s", device)

    best_f1_path = os.path.join(args.output_dir, args.best_f1_csv)
    fixed_05_path = os.path.join(args.output_dir, args.fixed_05_csv)
    initialize_csv(best_f1_path, args.resume)
    initialize_csv(fixed_05_path, args.resume)

    done_seeds = set()
    if args.resume:
        done_seeds = completed_seeds(best_f1_path) & completed_seeds(fixed_05_path)

    G_tot, G_train, G_test, neg_G_test = load_graphs(
        args.graphs_path,
        summary_names=["G_tot"],
    )
    G_tot, G_train, G_test, neg_G_test = ablate_graphs(
        G_tot,
        G_train,
        G_test,
        neg_G_test,
        args.ablate_node_types,
        summary_names=["G_tot"],
    )
    node_dict, edge_dict, num_nodes_dict = build_graph_metadata(G_tot)
    full_mask_src = build_mask_src(G_tot, ("circ", "circ_drug", "drug"))
    G_tot = G_tot.to(device)

    for seed in range(args.seed_start, args.seed_end + 1):
        if seed in done_seeds:
            msg = f"Seed {seed} already exists in both CSV files; skip."
            print(msg)
            logging.info(msg)
            continue

        best_avg, last_avg = run_seed(
            args,
            seed,
            device,
            node_dict,
            edge_dict,
            num_nodes_dict,
            G_tot,
            full_mask_src,
        )

        append_row(
            best_f1_path,
            build_csv_row(seed, best_avg, last_avg, BEST_F1_METRIC_MAP),
        )
        append_row(
            fixed_05_path,
            build_csv_row(seed, best_avg, last_avg, FIXED_05_METRIC_MAP),
        )
        print(f"Saved seed {seed} metrics.")
        logging.info("Saved seed %d metrics.", seed)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"Best-F1-threshold CSV: {best_f1_path}")
    print(f"Fixed-0.5-threshold CSV: {fixed_05_path}")
    logging.info("Best-F1-threshold CSV: %s", best_f1_path)
    logging.info("Fixed-0.5-threshold CSV: %s", fixed_05_path)


if __name__ == "__main__":
    main()
