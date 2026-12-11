import argparse
import copy
import csv
import datetime
import itertools
import json
import logging
import os
import time
import traceback
from pathlib import Path

import numpy as np

from train_config import TRAIN_CONFIG, build_arg_parser


METRIC_NAMES = [
    "AUC",
    "AUPR",
    "ACC",
    "F1",
    "RECALL",
    "SPE",
    "PRE",
    "MCC",
    "BS",
    "THR",
    "THR_LOGIT",
    "ACC_05",
    "F1_05",
    "RECALL_05",
    "SPE_05",
    "PRE_05",
    "MCC_05",
]


GRID_SPACE = {
    "n_epoch": [300, 400, 500],
    "lr": [0.0001, 0.0005, 0.001],
    "n_layers": [2, 3, 4],
    "n_hid": [128, 256, 512],
}

GRID_PARAM_NAMES = ["n_epoch", "lr", "n_layers", "n_hid"]
EDGE_TYPE = ("circ", "circ_drug", "drug")


def str2bool(value):
    if isinstance(value, bool):
        return value
    return str(value).lower() in ("yes", "true", "t", "1")


def parse_values(text, cast_func):
    values = []
    for item in str(text).split(","):
        item = item.strip()
        if item:
            values.append(cast_func(item))
    if not values:
        raise ValueError("Grid value list cannot be empty.")
    return values


def build_parser():
    parser = build_arg_parser()
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./gridsearch_results",
        help="directory used to save all grid-search results",
    )
    parser.add_argument(
        "--summary_csv",
        type=str,
        default="summary.csv",
        help="CSV filename for one-row-per-combination summary results",
    )
    parser.add_argument(
        "--fold_csv",
        type=str,
        default="fold_metrics.csv",
        help="CSV filename for per-fold best/last metrics",
    )
    parser.add_argument(
        "--error_csv",
        type=str,
        default="errors.csv",
        help="CSV filename for failed combinations",
    )
    parser.add_argument(
        "--best_json",
        type=str,
        default="best_params.json",
        help="JSON filename for the current best parameter records",
    )
    parser.add_argument(
        "--best_csv",
        type=str,
        default="best_params.csv",
        help="CSV filename for the current best parameter records",
    )
    parser.add_argument(
        "--primary_metric",
        type=str,
        default="AUPR",
        choices=METRIC_NAMES,
        help="primary metric used for the overall best parameter record",
    )
    parser.add_argument(
        "--resume",
        type=str2bool,
        default=True,
        help="skip combinations already marked success in the summary CSV",
    )
    parser.add_argument(
        "--continue_on_error",
        type=str2bool,
        default=True,
        help="record a failed combination and continue with the next one",
    )
    parser.add_argument(
        "--max_runs",
        type=int,
        default=0,
        help="optional limit for this invocation; 0 means run all pending combinations",
    )
    parser.add_argument(
        "--dry_run",
        type=str2bool,
        default=False,
        help="print the combinations without training",
    )
    parser.add_argument(
        "--n_epoch_values",
        type=str,
        default=",".join(str(value) for value in GRID_SPACE["n_epoch"]),
        help="comma-separated grid values for n_epoch",
    )
    parser.add_argument(
        "--lr_values",
        type=str,
        default=",".join(str(value) for value in GRID_SPACE["lr"]),
        help="comma-separated grid values for lr",
    )
    parser.add_argument(
        "--n_layers_values",
        type=str,
        default=",".join(str(value) for value in GRID_SPACE["n_layers"]),
        help="comma-separated grid values for n_layers",
    )
    parser.add_argument(
        "--n_hid_values",
        type=str,
        default=",".join(str(value) for value in GRID_SPACE["n_hid"]),
        help="comma-separated grid values for n_hid",
    )
    return parser


def now_text():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def format_value(value):
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def safe_value(value):
    return format_value(value).replace("-", "m").replace(".", "p")


def combo_key(combo):
    return tuple(format_value(combo[name]) for name in GRID_PARAM_NAMES)


def combo_to_name(combo_id, combo):
    parts = [f"{name}-{safe_value(combo[name])}" for name in GRID_PARAM_NAMES]
    return f"combo_{combo_id:03d}_" + "_".join(parts)


def build_grid(args):
    grid = {
        "n_epoch": parse_values(args.n_epoch_values, int),
        "lr": parse_values(args.lr_values, float),
        "n_layers": parse_values(args.n_layers_values, int),
        "n_hid": parse_values(args.n_hid_values, int),
    }
    combos = []
    for values in itertools.product(*(grid[name] for name in GRID_PARAM_NAMES)):
        combos.append(dict(zip(GRID_PARAM_NAMES, values)))
    return grid, combos


def ensure_output_paths(args):
    output_dir = Path(args.output_dir)
    logs_dir = output_dir / "logs"
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    if args.log_path == TRAIN_CONFIG["log_path"]:
        args.log_path = str(logs_dir) + os.sep
    if args.val_edges_output_dir == TRAIN_CONFIG["val_edges_output_dir"]:
        args.val_edges_output_dir = str(output_dir / "validation_edges")
    if args.case_study_output_dir == TRAIN_CONFIG["case_study_output_dir"]:
        args.case_study_output_dir = str(output_dir / "case_study_scores")

    return {
        "output_dir": output_dir,
        "logs_dir": logs_dir,
        "summary_path": output_dir / args.summary_csv,
        "fold_path": output_dir / args.fold_csv,
        "error_path": output_dir / args.error_csv,
        "best_json_path": output_dir / args.best_json,
        "best_csv_path": output_dir / args.best_csv,
        "config_path": output_dir / "grid_config.json",
        "runner_log_path": logs_dir / "gridsearch_runner.log",
        "setup_log_path": logs_dir / "gridsearch_setup.log",
    }


def setup_runner_logger(path):
    logger = logging.getLogger("gridsearch_runner")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False

    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    return logger


def configure_root_logging(path):
    logging.basicConfig(
        filename=str(path),
        level=logging.DEBUG,
        filemode="w",
        force=True,
        format="%(asctime)s %(levelname)s %(message)s",
    )


def summary_columns():
    columns = [
        "combo_id",
        "status",
        "started_at",
        "ended_at",
        "duration_sec",
        "seed",
        "fivefold",
        *GRID_PARAM_NAMES,
        "log_file",
        "error",
    ]
    columns.extend(f"best_{name}_mean" for name in METRIC_NAMES)
    columns.extend(f"best_{name}_std" for name in METRIC_NAMES)
    columns.extend(f"last_{name}_mean" for name in METRIC_NAMES)
    columns.extend(f"last_{name}_std" for name in METRIC_NAMES)
    return columns


def fold_columns():
    return [
        "combo_id",
        "phase",
        "fold",
        "seed",
        *GRID_PARAM_NAMES,
        *METRIC_NAMES,
    ]


def error_columns():
    return [
        "combo_id",
        "started_at",
        "ended_at",
        "duration_sec",
        "seed",
        *GRID_PARAM_NAMES,
        "log_file",
        "error_type",
        "error_message",
        "traceback",
    ]


def best_params_columns():
    return [
        "selection",
        "metric",
        "direction",
        "metric_value",
        "combo_id",
        "seed",
        *GRID_PARAM_NAMES,
        "started_at",
        "ended_at",
        "duration_sec",
        "log_file",
        *(f"best_{name}_mean" for name in METRIC_NAMES),
        *(f"best_{name}_std" for name in METRIC_NAMES),
        *(f"last_{name}_mean" for name in METRIC_NAMES),
        *(f"last_{name}_std" for name in METRIC_NAMES),
    ]


def initialize_csv(path, columns, resume):
    if resume and path.exists():
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=columns).writeheader()


def append_csv_row(path, columns, row):
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writerow(row)


def append_csv_rows(path, columns, rows):
    if not rows:
        return
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writerows(rows)


def read_success_rows(summary_path):
    if not summary_path.exists():
        return []
    with open(summary_path, "r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return [row for row in reader if row.get("status") == "success"]


def metric_direction(metric_name):
    return "min" if metric_name == "BS" else "max"


def metric_sort_value(row, metric_name):
    value = row.get(f"best_{metric_name}_mean", "")
    if value == "":
        return None
    return float(value)


def select_best_row(rows, metric_name):
    valid_rows = []
    for row in rows:
        value = metric_sort_value(row, metric_name)
        if value is not None:
            valid_rows.append((value, row))
    if not valid_rows:
        return None, None

    reverse = metric_direction(metric_name) == "max"
    value, row = sorted(valid_rows, key=lambda item: item[0], reverse=reverse)[0]
    return value, row


def best_record_from_row(selection, metric_name, value, row):
    record = {
        "selection": selection,
        "metric": metric_name,
        "direction": metric_direction(metric_name),
        "metric_value": f"{value:.6f}",
        "combo_id": row.get("combo_id", ""),
        "seed": row.get("seed", ""),
        "started_at": row.get("started_at", ""),
        "ended_at": row.get("ended_at", ""),
        "duration_sec": row.get("duration_sec", ""),
        "log_file": row.get("log_file", ""),
    }
    for name in GRID_PARAM_NAMES:
        record[name] = row.get(name, "")
    for name in METRIC_NAMES:
        record[f"best_{name}_mean"] = row.get(f"best_{name}_mean", "")
    for name in METRIC_NAMES:
        record[f"best_{name}_std"] = row.get(f"best_{name}_std", "")
    for name in METRIC_NAMES:
        record[f"last_{name}_mean"] = row.get(f"last_{name}_mean", "")
    for name in METRIC_NAMES:
        record[f"last_{name}_std"] = row.get(f"last_{name}_std", "")
    return record


def update_best_params(summary_path, best_json_path, best_csv_path, primary_metric):
    rows = read_success_rows(summary_path)
    if not rows:
        return None

    metric_selections = [primary_metric]
    for metric_name in ["AUC", "AUPR", "F1", "ACC", "MCC", "BS"]:
        if metric_name not in metric_selections:
            metric_selections.append(metric_name)

    records = []
    for metric_name in metric_selections:
        value, row = select_best_row(rows, metric_name)
        if row is None:
            continue
        selection = "primary" if metric_name == primary_metric else f"best_by_{metric_name}"
        records.append(best_record_from_row(selection, metric_name, value, row))

    primary_record = records[0] if records else None
    payload = {
        "updated_at": now_text(),
        "primary_metric": primary_metric,
        "successful_combinations": len(rows),
        "primary_best": primary_record,
        "best_by_metric": {
            record["metric"]: record
            for record in records
            if record["selection"] != "primary"
        },
    }
    with open(best_json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    with open(best_csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=best_params_columns())
        writer.writeheader()
        writer.writerows(records)

    return primary_record


def completed_successes(summary_path):
    if not summary_path.exists():
        return set()
    with open(summary_path, "r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return {
            tuple(row.get(name, "") for name in GRID_PARAM_NAMES)
            for row in reader
            if row.get("status") == "success"
        }


def average_metric_lists(metric_lists):
    return {
        metric_name: float(np.mean(values))
        for metric_name, values in metric_lists.items()
    }


def std_metric_lists(metric_lists):
    return {
        metric_name: float(np.std(values))
        for metric_name, values in metric_lists.items()
    }


def format_metric(value):
    if value is None:
        return ""
    return f"{float(value):.6f}"


def build_summary_row(
    combo_id,
    combo,
    args,
    status,
    started_at,
    ended_at,
    duration_sec,
    log_file,
    best_lists=None,
    last_lists=None,
    error="",
):
    best_mean = average_metric_lists(best_lists) if best_lists else {}
    best_std = std_metric_lists(best_lists) if best_lists else {}
    last_mean = average_metric_lists(last_lists) if last_lists else {}
    last_std = std_metric_lists(last_lists) if last_lists else {}

    row = {
        "combo_id": combo_id,
        "status": status,
        "started_at": started_at,
        "ended_at": ended_at,
        "duration_sec": f"{duration_sec:.2f}",
        "seed": args.seed,
        "fivefold": args.fivefold,
        "log_file": str(log_file),
        "error": error,
    }
    for name in GRID_PARAM_NAMES:
        row[name] = format_value(combo[name])
    for name in METRIC_NAMES:
        row[f"best_{name}_mean"] = format_metric(best_mean.get(name))
    for name in METRIC_NAMES:
        row[f"best_{name}_std"] = format_metric(best_std.get(name))
    for name in METRIC_NAMES:
        row[f"last_{name}_mean"] = format_metric(last_mean.get(name))
    for name in METRIC_NAMES:
        row[f"last_{name}_std"] = format_metric(last_std.get(name))
    return row


def build_fold_rows(combo_id, combo, args, best_lists, last_lists):
    rows = []
    for phase, metric_lists in (("best", best_lists), ("last", last_lists)):
        if not metric_lists:
            continue
        fold_count = len(next(iter(metric_lists.values())))
        for fold_idx in range(fold_count):
            row = {
                "combo_id": combo_id,
                "phase": phase,
                "fold": fold_idx + 1,
                "seed": args.seed,
            }
            for name in GRID_PARAM_NAMES:
                row[name] = format_value(combo[name])
            for metric_name in METRIC_NAMES:
                row[metric_name] = format_metric(metric_lists[metric_name][fold_idx])
            rows.append(row)
    return rows


def build_error_row(
    combo_id,
    combo,
    args,
    started_at,
    ended_at,
    duration_sec,
    log_file,
    exc,
):
    row = {
        "combo_id": combo_id,
        "started_at": started_at,
        "ended_at": ended_at,
        "duration_sec": f"{duration_sec:.2f}",
        "seed": args.seed,
        "log_file": str(log_file),
        "error_type": type(exc).__name__,
        "error_message": str(exc),
        "traceback": traceback.format_exc(),
    }
    for name in GRID_PARAM_NAMES:
        row[name] = format_value(combo[name])
    return row


def save_grid_config(path, args, grid, total_combinations):
    payload = {
        "created_at": now_text(),
        "total_combinations": total_combinations,
        "grid": {name: [format_value(value) for value in values] for name, values in grid.items()},
        "args": {
            key: value
            for key, value in vars(args).items()
            if isinstance(value, (str, int, float, bool, type(None)))
        },
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def require_torch():
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "PyTorch is required to run training. Activate the project's conda "
            "environment before running grid search."
        ) from exc
    return torch


def load_training_resources(args, device):
    from Method import (
        ablate_graphs,
        build_graph_metadata,
        build_mask_src,
        load_graphs,
    )

    summary_names = ["G_tot"] if args.fivefold else None
    G_tot, G_train, G_test, neg_G_test = load_graphs(
        args.graphs_path,
        summary_names=summary_names,
    )
    G_tot, G_train, G_test, neg_G_test = ablate_graphs(
        G_tot,
        G_train,
        G_test,
        neg_G_test,
        args.ablate_node_types,
        summary_names=summary_names,
    )
    node_dict, edge_dict, num_nodes_dict = build_graph_metadata(G_tot)
    full_mask_src = build_mask_src(G_tot, EDGE_TYPE)

    resources = {
        "node_dict": node_dict,
        "edge_dict": edge_dict,
        "num_nodes_dict": num_nodes_dict,
        "full_mask_src": full_mask_src,
    }
    if args.fivefold:
        resources["G_tot"] = G_tot.to(device)
    else:
        resources["G_train"] = G_train.to(device)
        resources["G_test"] = G_test.to(device)
        resources["neg_G_test"] = neg_G_test.to(device)
    return resources


def prepare_run_args(base_args, combo):
    args = copy.deepcopy(base_args)
    for name, value in combo.items():
        setattr(args, name, value)
    args.comments = (
        f"grid_search n_epoch={args.n_epoch}, lr={args.lr}, "
        f"n_layers={args.n_layers}, n_hid={args.n_hid}"
    )
    return args


def log_combo_header(args, combo_id, total_combinations, combo):
    logging.info("===== Grid search combination %s/%s =====", combo_id, total_combinations)
    for name in GRID_PARAM_NAMES:
        logging.info("%s: %s", name, combo[name])
    logging.info("seed: %s", args.seed)
    logging.info("fivefold: %s", args.fivefold)
    logging.info("graphs_path: %s", args.graphs_path)
    logging.info("========================================")


def run_training(args, device, resources):
    torch = require_torch()
    from trainer import eval_test_set, fivefold_cv
    from utils import setup_seed

    setup_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.fivefold:
        return fivefold_cv(
            args,
            device,
            resources["node_dict"],
            resources["edge_dict"],
            resources["num_nodes_dict"],
            resources["G_tot"],
            resources["full_mask_src"],
            EDGE_TYPE,
        )

    _, _, metrics = eval_test_set(
        args,
        device,
        resources["node_dict"],
        resources["edge_dict"],
        resources["num_nodes_dict"],
        resources["G_train"],
        resources["G_test"],
        resources["neg_G_test"],
        resources["full_mask_src"],
        EDGE_TYPE,
    )
    metric_lists = {name: [metrics[name]] for name in METRIC_NAMES}
    return metric_lists, metric_lists


def main():
    parser = build_parser()
    args = parser.parse_args()
    paths = ensure_output_paths(args)
    runner_logger = setup_runner_logger(paths["runner_log_path"])

    grid, combos = build_grid(args)
    total_combinations = len(combos)
    save_grid_config(paths["config_path"], args, grid, total_combinations)

    initialize_csv(paths["summary_path"], summary_columns(), args.resume)
    initialize_csv(paths["fold_path"], fold_columns(), args.resume)
    initialize_csv(paths["error_path"], error_columns(), args.resume)

    done = completed_successes(paths["summary_path"]) if args.resume else set()
    pending = [
        (idx + 1, combo)
        for idx, combo in enumerate(combos)
        if combo_key(combo) not in done
    ]
    if args.max_runs > 0:
        pending = pending[: args.max_runs]

    print(f"Grid combinations: {total_combinations}")
    print(f"Already completed: {len(done)}")
    print(f"Pending this run: {len(pending)}")
    print(f"Output directory: {paths['output_dir']}")
    runner_logger.info("Grid combinations: %s", total_combinations)
    runner_logger.info("Already completed: %s", len(done))
    runner_logger.info("Pending this run: %s", len(pending))
    runner_logger.info("Output directory: %s", paths["output_dir"])
    current_best = update_best_params(
        paths["summary_path"],
        paths["best_json_path"],
        paths["best_csv_path"],
        args.primary_metric,
    )
    if current_best:
        runner_logger.info(
            "Current best by %s: combo %s value=%s",
            args.primary_metric,
            current_best["combo_id"],
            current_best["metric_value"],
        )

    if args.dry_run:
        for combo_id, combo in pending:
            values = ", ".join(f"{name}={combo[name]}" for name in GRID_PARAM_NAMES)
            print(f"{combo_id:03d}: {values}")
        return

    torch = require_torch()
    if torch.cuda.is_available():
        torch.cuda.set_device(args.cuda)
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    runner_logger.info("Device: %s", device)

    configure_root_logging(paths["setup_log_path"])
    resources = load_training_resources(args, device)

    for run_number, (combo_id, combo) in enumerate(pending, start=1):
        combo_name = combo_to_name(combo_id, combo)
        log_file = paths["logs_dir"] / f"{combo_name}.log"
        run_args = prepare_run_args(args, combo)
        configure_root_logging(log_file)
        log_combo_header(run_args, combo_id, total_combinations, combo)

        started_at = now_text()
        start_time = time.time()
        values = ", ".join(f"{name}={combo[name]}" for name in GRID_PARAM_NAMES)
        print(f"[{run_number}/{len(pending)}] Start combo {combo_id:03d}: {values}")
        runner_logger.info("Start combo %03d: %s", combo_id, values)

        try:
            best_lists, last_lists = run_training(run_args, device, resources)
            ended_at = now_text()
            duration_sec = time.time() - start_time

            append_csv_row(
                paths["summary_path"],
                summary_columns(),
                build_summary_row(
                    combo_id,
                    combo,
                    run_args,
                    "success",
                    started_at,
                    ended_at,
                    duration_sec,
                    log_file,
                    best_lists=best_lists,
                    last_lists=last_lists,
                ),
            )
            append_csv_rows(
                paths["fold_path"],
                fold_columns(),
                build_fold_rows(combo_id, combo, run_args, best_lists, last_lists),
            )
            current_best = update_best_params(
                paths["summary_path"],
                paths["best_json_path"],
                paths["best_csv_path"],
                args.primary_metric,
            )

            best_avg = average_metric_lists(best_lists)
            short_metrics = (
                f"AUC={best_avg['AUC']:.4f}, "
                f"AUPR={best_avg['AUPR']:.4f}, "
                f"F1={best_avg['F1']:.4f}, "
                f"ACC={best_avg['ACC']:.4f}, "
                f"MCC={best_avg['MCC']:.4f}, "
                f"BS={best_avg['BS']:.4f}"
            )
            print(f"[{run_number}/{len(pending)}] Done combo {combo_id:03d}: {short_metrics}")
            runner_logger.info("Done combo %03d: %s", combo_id, short_metrics)
            if current_best:
                best_params = ", ".join(
                    f"{name}={current_best[name]}" for name in GRID_PARAM_NAMES
                )
                best_msg = (
                    f"Current best by {args.primary_metric}: "
                    f"combo {current_best['combo_id']} | "
                    f"{args.primary_metric}={current_best['metric_value']} | "
                    f"{best_params}"
                )
                print(best_msg)
                runner_logger.info(best_msg)
        except Exception as exc:
            ended_at = now_text()
            duration_sec = time.time() - start_time
            error_text = f"{type(exc).__name__}: {exc}"
            logging.exception("Combination failed")
            append_csv_row(
                paths["summary_path"],
                summary_columns(),
                build_summary_row(
                    combo_id,
                    combo,
                    run_args,
                    "failed",
                    started_at,
                    ended_at,
                    duration_sec,
                    log_file,
                    error=error_text,
                ),
            )
            append_csv_row(
                paths["error_path"],
                error_columns(),
                build_error_row(
                    combo_id,
                    combo,
                    run_args,
                    started_at,
                    ended_at,
                    duration_sec,
                    log_file,
                    exc,
                ),
            )
            print(f"[{run_number}/{len(pending)}] Failed combo {combo_id:03d}: {error_text}")
            runner_logger.exception("Failed combo %03d: %s", combo_id, error_text)
            if not args.continue_on_error:
                raise
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"Grid search summary: {paths['summary_path']}")
    print(f"Per-fold metrics: {paths['fold_path']}")
    print(f"Error log CSV: {paths['error_path']}")
    current_best = update_best_params(
        paths["summary_path"],
        paths["best_json_path"],
        paths["best_csv_path"],
        args.primary_metric,
    )
    if current_best:
        best_params = ", ".join(f"{name}={current_best[name]}" for name in GRID_PARAM_NAMES)
        print(
            f"Best params by {args.primary_metric}: combo {current_best['combo_id']} | "
            f"{args.primary_metric}={current_best['metric_value']} | {best_params}"
        )
        print(f"Best params JSON: {paths['best_json_path']}")
        print(f"Best params CSV: {paths['best_csv_path']}")
    runner_logger.info("Grid search finished")


if __name__ == "__main__":
    main()
