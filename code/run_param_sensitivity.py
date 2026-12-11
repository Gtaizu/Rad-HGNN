import copy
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
from train_config import build_arg_parser
from trainer import fivefold_cv
from utils import setup_seed


SENSITIVITY_SPACE = {
    "n_epoch": [300, 400, 500],
    "lr": [0.001, 0.0005, 0.0001],
    "n_layers": [2, 3, 4],
    "n_hid": [128, 256, 512],
}

BEST_F1_METRICS = [
    "AUC",
    "AUPR",
    "F1",
    "ACC",
    "RECALL",
    "SPE",
    "PRE",
    "MCC",
    "BS",
]


def _parse_values(text, cast_func):
    values = []
    for item in str(text).split(","):
        item = item.strip()
        if item:
            values.append(cast_func(item))
    if not values:
        raise ValueError("Parameter value list cannot be empty.")
    return values


def build_parser():
    parser = build_arg_parser()
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./param_sensitivity_results",
        help="directory used to save the sensitivity CSV and log",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="param_sensitivity_best_f1_threshold.csv",
        help="CSV filename for parameter-sensitivity results",
    )
    parser.add_argument(
        "--resume",
        type=lambda value: str(value).lower() in ("yes", "true", "t", "1"),
        default=True,
        help="skip parameter points already present in the output CSV",
    )
    parser.add_argument(
        "--n_epoch_values",
        type=str,
        default=",".join(str(v) for v in SENSITIVITY_SPACE["n_epoch"]),
        help="comma-separated values for n_epoch sensitivity",
    )
    parser.add_argument(
        "--lr_values",
        type=str,
        default=",".join(str(v) for v in SENSITIVITY_SPACE["lr"]),
        help="comma-separated values for lr sensitivity",
    )
    parser.add_argument(
        "--n_layers_values",
        type=str,
        default=",".join(str(v) for v in SENSITIVITY_SPACE["n_layers"]),
        help="comma-separated values for n_layers sensitivity",
    )
    parser.add_argument(
        "--n_hid_values",
        type=str,
        default=",".join(str(v) for v in SENSITIVITY_SPACE["n_hid"]),
        help="comma-separated values for n_hid sensitivity",
    )
    return parser


def configure_experiment_logging(args):
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.log_path, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(args.log_path, f"param_sensitivity_{timestamp}.log")
    logging.basicConfig(filename=log_file, level=logging.DEBUG, force=True)
    logging.info("Parameter sensitivity log: %s", log_file)
    print(f"Parameter sensitivity log: {log_file}")


def build_sensitivity_space(args):
    return {
        "n_epoch": _parse_values(args.n_epoch_values, int),
        "lr": _parse_values(args.lr_values, float),
        "n_layers": _parse_values(args.n_layers_values, int),
        "n_hid": _parse_values(args.n_hid_values, int),
    }


def csv_columns():
    return [
        "parameter",
        "value",
        "seed",
        "n_epoch",
        "lr",
        "n_layers",
        "n_hid",
        *(f"best_{metric}" for metric in BEST_F1_METRICS),
        *(f"last_{metric}" for metric in BEST_F1_METRICS),
    ]


def initialize_csv(path, resume):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if resume and os.path.exists(path):
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_columns())
        writer.writeheader()


def completed_points(path):
    if not os.path.exists(path):
        return set()
    with open(path, "r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return {
            (row.get("parameter", ""), row.get("value", ""))
            for row in reader
            if row.get("parameter") and row.get("value")
        }


def average_metric_lists(metric_lists):
    return {
        metric_name: float(np.mean(values))
        for metric_name, values in metric_lists.items()
    }


def format_value(value):
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def build_csv_row(args, parameter_name, parameter_value, best_avg, last_avg):
    row = {
        "parameter": parameter_name,
        "value": format_value(parameter_value),
        "seed": args.seed,
        "n_epoch": args.n_epoch,
        "lr": format_value(args.lr),
        "n_layers": args.n_layers,
        "n_hid": args.n_hid,
    }
    for metric_name in BEST_F1_METRICS:
        row[f"best_{metric_name}"] = f"{best_avg[metric_name]:.6f}"
        row[f"last_{metric_name}"] = f"{last_avg[metric_name]:.6f}"
    return row


def append_row(path, row):
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_columns())
        writer.writerow(row)


def run_parameter_point(
    base_args,
    parameter_name,
    parameter_value,
    device,
    node_dict,
    edge_dict,
    num_nodes_dict,
    graph,
    full_mask_src,
):
    args = copy.deepcopy(base_args)
    setattr(args, parameter_name, parameter_value)
    args.fivefold = True

    setup_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    edge_type = ("circ", "circ_drug", "drug")
    msg = (
        f"===== Sensitivity point: {parameter_name}={parameter_value} | "
        f"seed={args.seed} starts ====="
    )
    print(msg)
    logging.info(msg)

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

    msg = f"===== Sensitivity point: {parameter_name}={parameter_value} finished ====="
    print(msg)
    logging.info(msg)
    return args, best_avg, last_avg


def main():
    args = build_parser().parse_args()
    args.fivefold = True
    configure_experiment_logging(args)
    setup_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.set_device(args.cuda)
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    logging.info("Device: %s", device)

    sensitivity_space = build_sensitivity_space(args)
    output_path = os.path.join(args.output_dir, args.output_csv)
    initialize_csv(output_path, args.resume)
    done_points = completed_points(output_path) if args.resume else set()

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

    for parameter_name, values in sensitivity_space.items():
        for parameter_value in values:
            point_key = (parameter_name, format_value(parameter_value))
            if point_key in done_points:
                msg = f"Skip existing sensitivity point: {parameter_name}={parameter_value}"
                print(msg)
                logging.info(msg)
                continue

            run_args, best_avg, last_avg = run_parameter_point(
                args,
                parameter_name,
                parameter_value,
                device,
                node_dict,
                edge_dict,
                num_nodes_dict,
                G_tot,
                full_mask_src,
            )
            append_row(
                output_path,
                build_csv_row(run_args, parameter_name, parameter_value, best_avg, last_avg),
            )
            print(f"Saved sensitivity point: {parameter_name}={parameter_value}")
            logging.info("Saved sensitivity point: %s=%s", parameter_name, parameter_value)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"Parameter sensitivity CSV: {output_path}")
    logging.info("Parameter sensitivity CSV: %s", output_path)


if __name__ == "__main__":
    main()
