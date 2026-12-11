import copy
import csv
import datetime
import logging
import os
from argparse import Namespace

import dgl
import numpy as np
import torch
from sklearn.model_selection import KFold

import embedding_denoise
import model as base_model
import model2 as shared_reverse_model
from Method import (
    ablate_graphs,
    build_graph_metadata,
    build_mask_src,
    load_graphs,
    log_and_print,
)
from train_config import TRAIN_CONFIG
from trainer import METRIC_NAMES, train_model
from utils import construct_neg_graph, setup_seed


# =============================================================================
# 边预测泛化实验超参数
# =============================================================================

# 这里只填写“正向边类型名”。反向边不用手动写，脚本会自动寻找
# (dst_type, "rev_<edge_type>", src_type) 作为对应反向边。
#
# 如果只想跑某几个边类型，直接删除或注释掉其它行即可。
#
# 当前完整异构图中可用的 10 个正向边类型：
# - circ_drug: circ -> drug，原始预测任务，可作为对照实验。
# - circ_miRNA: circ -> miRNA。
# - miRNA_gene: miRNA -> gene。
# - gene_drug: gene -> drug。
# - circ_disease: circ -> disease。
# - miRNA_disease: miRNA -> disease。
# - drug_disease: drug -> disease。
# - gene_pathway: gene -> pathway。
# - drug_pathway: drug -> pathway。
# - disease_pathway: disease -> pathway。
TARGET_EDGE_TYPES = [
    "circ_drug",
    "circ_miRNA",
    "miRNA_gene",
    "gene_drug",
    "circ_disease",
    "miRNA_disease",
    "drug_disease",
    "gene_pathway",
    "drug_pathway",
    "disease_pathway",
]

# 总结果目录。每个目标边类型会在该目录下生成一个同名子文件夹。
RESULTS_ROOT = "./edge_generalization_results"

# True 表示如果某个边类型已经有 fold_metrics.csv 和 mean_metrics.csv，
# 就跳过该边类型，适合中断后继续跑。
RESUME = False

# True 表示自动把 denoise_node_types 改成当前预测边两端节点类型。
# 例如 miRNA_gene 会自动设置为 "miRNA,gene"。
AUTO_SET_DENOISE_NODE_TYPES = True

# 仅当 AUTO_SET_DENOISE_NODE_TYPES = False 时生效。
MANUAL_DENOISE_NODE_TYPES = "circ,drug"

# 训练超参数默认复制 train_config.TRAIN_CONFIG。
# 如果本实验要固定某些不同设置，就在这里取消注释或新增覆盖项。
TRAINING_OVERRIDES = {
    # "n_epoch": 500,
    # "seed": 42,
    "cuda": 3,
    # "lr": 0.0005,
    # "k_neg": 1,
    # "k_neg_test": 1,
}


# =============================================================================
# Implementation
# =============================================================================

BEST_F1_METRICS = [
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
]


def build_args():
    args_dict = copy.deepcopy(TRAIN_CONFIG)
    args_dict.update(TRAINING_OVERRIDES)
    args_dict["fivefold"] = True
    args_dict["save_val_edges"] = False
    args_dict["save_case_study_scores"] = False
    return Namespace(**args_dict)


def safe_dir_name(name):
    return (
        str(name)
        .replace(os.sep, "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
    )


def configure_target_logging(target_dir, target_etype):
    os.makedirs(target_dir, exist_ok=True)
    log_path = os.path.join(target_dir, "train.log")
    logging.basicConfig(filename=log_path, level=logging.DEBUG, force=True)
    logging.info("===== Edge prediction generalization experiment =====")
    logging.info("target_edge_type: %s", target_etype)
    logging.info(
        "Training starts at: %s",
        datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
    print(f"Log file: {log_path}")
    return log_path


def resolve_target_edge_types(graph, target_etype):
    if target_etype.startswith("rev_"):
        raise ValueError(
            "TARGET_EDGE_TYPES should contain forward edge names only; "
            f"got reverse edge type: {target_etype}"
        )

    matches = [
        canonical_etype
        for canonical_etype in graph.canonical_etypes
        if canonical_etype[1] == target_etype
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one canonical edge type named {target_etype}, "
            f"found {len(matches)}: {matches}"
        )

    target_edge_type = matches[0]
    src_type, _, dst_type = target_edge_type
    reverse_edge_type = (dst_type, f"rev_{target_etype}", src_type)
    if reverse_edge_type not in graph.canonical_etypes:
        raise ValueError(
            "Missing reverse edge type for target edge. Expected: "
            f"{reverse_edge_type}"
        )
    return target_edge_type, reverse_edge_type


def set_runtime_main_task_edge_types(target_etype, reverse_etype):
    """运行时切换主任务边集合，不需要手动修改其它源码文件。"""
    desired = {target_etype, reverse_etype}
    main_task_sets = [
        base_model.MAIN_TASK_ETYPES,
        shared_reverse_model.MAIN_TASK_ETYPES,
        embedding_denoise.MAIN_TASK_ETYPES,
    ]

    updated_ids = set()
    for main_task_set in main_task_sets:
        if id(main_task_set) in updated_ids:
            continue
        main_task_set.clear()
        main_task_set.update(desired)
        updated_ids.add(id(main_task_set))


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


def csv_columns_for_fold():
    columns = [
        "target_edge_type",
        "reverse_edge_type",
        "source_type",
        "destination_type",
        "denoise_node_types",
        "seed",
        "fold",
        "num_positive_edges",
        "train_positive_edges",
        "val_positive_edges",
        "val_negative_edges",
    ]
    columns.extend(f"best_{metric}" for metric in METRIC_NAMES)
    columns.extend(f"last_{metric}" for metric in METRIC_NAMES)
    return columns


def csv_columns_for_mean():
    columns = [
        "target_edge_type",
        "reverse_edge_type",
        "source_type",
        "destination_type",
        "denoise_node_types",
        "seed",
        "num_positive_edges",
        "n_folds",
    ]
    columns.extend(f"best_{metric}_mean" for metric in METRIC_NAMES)
    columns.extend(f"best_{metric}_std" for metric in METRIC_NAMES)
    columns.extend(f"last_{metric}_mean" for metric in METRIC_NAMES)
    columns.extend(f"last_{metric}_std" for metric in METRIC_NAMES)
    return columns


def format_metric_value(value):
    return f"{float(value):.6f}"


def write_csv(path, columns, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def append_csv(path, columns, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    file_exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def build_fold_row(
    args,
    target_edge_type,
    reverse_edge_type,
    denoise_node_types,
    fold_idx,
    num_positive_edges,
    train_positive_edges,
    val_positive_edges,
    val_negative_edges,
    best_metrics,
    last_metrics,
):
    row = {
        "target_edge_type": target_edge_type[1],
        "reverse_edge_type": reverse_edge_type[1],
        "source_type": target_edge_type[0],
        "destination_type": target_edge_type[2],
        "denoise_node_types": denoise_node_types,
        "seed": args.seed,
        "fold": fold_idx,
        "num_positive_edges": num_positive_edges,
        "train_positive_edges": train_positive_edges,
        "val_positive_edges": val_positive_edges,
        "val_negative_edges": val_negative_edges,
    }
    for metric_name in METRIC_NAMES:
        row[f"best_{metric_name}"] = format_metric_value(best_metrics[metric_name])
        row[f"last_{metric_name}"] = format_metric_value(last_metrics[metric_name])
    return row


def build_mean_row(
    args,
    target_edge_type,
    reverse_edge_type,
    denoise_node_types,
    num_positive_edges,
    best_lists,
    last_lists,
):
    best_avg = average_metric_lists(best_lists)
    best_std = std_metric_lists(best_lists)
    last_avg = average_metric_lists(last_lists)
    last_std = std_metric_lists(last_lists)

    row = {
        "target_edge_type": target_edge_type[1],
        "reverse_edge_type": reverse_edge_type[1],
        "source_type": target_edge_type[0],
        "destination_type": target_edge_type[2],
        "denoise_node_types": denoise_node_types,
        "seed": args.seed,
        "num_positive_edges": num_positive_edges,
        "n_folds": 5,
    }
    for metric_name in METRIC_NAMES:
        row[f"best_{metric_name}_mean"] = format_metric_value(best_avg[metric_name])
    for metric_name in METRIC_NAMES:
        row[f"best_{metric_name}_std"] = format_metric_value(best_std[metric_name])
    for metric_name in METRIC_NAMES:
        row[f"last_{metric_name}_mean"] = format_metric_value(last_avg[metric_name])
    for metric_name in METRIC_NAMES:
        row[f"last_{metric_name}_std"] = format_metric_value(last_std[metric_name])
    return row


def write_config_file(
    path,
    args,
    target_edge_type,
    reverse_edge_type,
    denoise_node_types,
    log_path,
):
    lines = [
        "Edge prediction generalization experiment",
        "",
        f"target_edge_type = {target_edge_type}",
        f"reverse_edge_type = {reverse_edge_type}",
        f"denoise_node_types = {denoise_node_types}",
        f"runtime_main_task_etypes = {{{target_edge_type[1]}, {reverse_edge_type[1]}}}",
        f"log_path = {log_path}",
        "",
        "Training hyperparameters",
    ]
    for key in sorted(vars(args)):
        lines.append(f"{key} = {getattr(args, key)}")

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
        handle.write("\n")


def summarize_metrics(title, metric_lists):
    log_and_print("==========================")
    log_and_print(title)
    for metric_name in BEST_F1_METRICS:
        values = np.asarray(metric_lists[metric_name], dtype=float)
        values_str = [round(v, 4) for v in values.tolist()]
        log_and_print(
            f"{metric_name}: avg={values.mean():.4f} +/- {values.std():.4f} | "
            f"values={values_str}"
        )
    log_and_print("==========================")


def fivefold_cv_for_target_edge(
    args,
    device,
    node_dict,
    edge_dict,
    num_nodes_dict,
    graph,
    full_mask_src,
    target_edge_type,
    reverse_edge_type,
):
    u, v = graph.edges(etype=target_edge_type)
    num_edges = graph.num_edges(etype=target_edge_type)
    if num_edges < 5:
        raise ValueError(
            f"Target edge type {target_edge_type[1]} has only {num_edges} edges; "
            "5-fold cross validation requires at least 5 positives."
        )

    all_eids = np.arange(num_edges)
    kfold = KFold(n_splits=5, shuffle=True, random_state=args.seed)
    fold_splits = [
        (all_eids[train_idx], all_eids[val_idx])
        for train_idx, val_idx in kfold.split(all_eids)
    ]

    covered_eids = np.concatenate([val_eids for _, val_eids in fold_splits])
    if len(covered_eids) != num_edges or len(np.unique(covered_eids)) != num_edges:
        raise ValueError(
            "5-fold split failed: validation folds do not cover each positive "
            "edge exactly once."
        )

    best_metric_lists = {name: [] for name in METRIC_NAMES}
    last_metric_lists = {name: [] for name in METRIC_NAMES}
    fold_rows = []
    seen_val_edges = set()

    split_msg = (
        "5-fold split: sklearn.model_selection.KFold("
        f"n_splits=5, shuffle=True, random_state={args.seed}) over "
        f"{target_edge_type[1]} edge ids"
    )
    print(split_msg)
    logging.info(split_msg)

    for fold_idx, (train_eids_np, val_eids_np) in enumerate(fold_splits, start=1):
        logging.info("fold %d:", fold_idx)

        val_eids = torch.as_tensor(val_eids_np, dtype=torch.long, device=u.device)
        train_eids = torch.as_tensor(train_eids_np, dtype=torch.long, device=u.device)

        val_pos_u = u[val_eids]
        val_pos_v = v[val_eids]
        train_pos_u = u[train_eids]
        train_pos_v = v[train_eids]

        val_edges = set(zip(val_pos_u.detach().cpu().tolist(), val_pos_v.detach().cpu().tolist()))
        train_edges = set(zip(train_pos_u.detach().cpu().tolist(), train_pos_v.detach().cpu().tolist()))
        overlap_size = len(val_edges & train_edges)
        repeated_val_edges = len(seen_val_edges & val_edges)
        if overlap_size != 0:
            raise ValueError(
                f"Fold {fold_idx} leakage: validation and training positives overlap."
            )
        if repeated_val_edges != 0:
            raise ValueError(
                f"Fold {fold_idx} split error: validation positives repeated across folds."
            )
        seen_val_edges.update(val_edges)

        rev_val_eids = graph.edge_ids(val_pos_v, val_pos_u, etype=reverse_edge_type)
        rev_train_eids = graph.edge_ids(train_pos_v, train_pos_u, etype=reverse_edge_type)

        graph_train_cv = dgl.remove_edges(graph, val_eids, etype=target_edge_type)
        graph_train_cv = dgl.remove_edges(graph_train_cv, rev_val_eids, etype=reverse_edge_type)
        graph_val = dgl.remove_edges(graph, train_eids, etype=target_edge_type)
        graph_val = dgl.remove_edges(graph_val, rev_train_eids, etype=reverse_edge_type)

        val_reverse_remaining = graph_train_cv.num_edges(etype=reverse_edge_type)
        expected_reverse_remaining = len(train_eids_np)
        if val_reverse_remaining != expected_reverse_remaining:
            raise ValueError(
                f"Fold {fold_idx} leakage check failed: expected "
                f"{expected_reverse_remaining} reverse target edges in training graph, "
                f"found {val_reverse_remaining}."
            )

        neg_graph_val = construct_neg_graph(
            graph_val,
            args.k_neg_test,
            target_edge_type,
            full_mask_src,
        )
        val_negative_edges = neg_graph_val.num_edges(etype=target_edge_type)
        if val_negative_edges <= 0:
            raise ValueError(
                f"Fold {fold_idx}: no negative validation edges were sampled for "
                f"{target_edge_type[1]}."
            )

        fold_msg = (
            f"Fold {fold_idx}: train_pos={len(train_eids_np)} | "
            f"val_pos={len(val_eids_np)} | overlap={overlap_size} | "
            f"G_train_pos={graph_train_cv.num_edges(etype=target_edge_type)} | "
            f"G_val_pos={graph_val.num_edges(etype=target_edge_type)} | "
            f"val_neg={val_negative_edges}"
        )
        print(fold_msg)
        logging.info(fold_msg)

        fold_args = copy.deepcopy(args)
        _, _, best_metrics, last_metrics = train_model(
            fold_args,
            device,
            target_edge_type,
            build_model_for_fold(fold_args, device, node_dict, edge_dict, num_nodes_dict),
            graph_train_cv,
            graph_train_cv,
            graph_val,
            neg_graph_val,
            full_mask_src,
            return_last_metrics=True,
            fold_idx=None,
        )

        for metric_name in METRIC_NAMES:
            best_metric_lists[metric_name].append(best_metrics[metric_name])
            last_metric_lists[metric_name].append(last_metrics[metric_name])

        fold_rows.append(
            build_fold_row(
                args,
                target_edge_type,
                reverse_edge_type,
                args.denoise_node_types,
                fold_idx,
                num_edges,
                len(train_eids_np),
                len(val_eids_np),
                val_negative_edges,
                best_metrics,
                last_metrics,
            )
        )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if len(seen_val_edges) != num_edges:
        raise ValueError(
            "5-fold split failed: unique validation edge count does not match "
            f"positive edge count ({len(seen_val_edges)} != {num_edges})."
        )

    summarize_metrics(
        f"5-fold cross validation best-epoch metrics for {target_edge_type[1]}",
        best_metric_lists,
    )
    summarize_metrics(
        f"5-fold cross validation last-epoch metrics for {target_edge_type[1]}",
        last_metric_lists,
    )
    return best_metric_lists, last_metric_lists, fold_rows


def build_model_for_fold(args, device, node_dict, edge_dict, num_nodes_dict):
    from Method import build_model

    return build_model(
        args,
        device,
        node_dict,
        edge_dict,
        num_nodes_dict,
    )


def run_target_edge(base_args, graph_cpu, target_etype, all_summary_path):
    target_dir = os.path.join(RESULTS_ROOT, safe_dir_name(target_etype))
    fold_csv = os.path.join(target_dir, "fold_metrics.csv")
    mean_csv = os.path.join(target_dir, "mean_metrics.csv")
    if RESUME and os.path.exists(fold_csv) and os.path.exists(mean_csv):
        print(f"Skip existing target edge: {target_etype}")
        return

    log_path = configure_target_logging(target_dir, target_etype)
    args = copy.deepcopy(base_args)

    target_edge_type, reverse_edge_type = resolve_target_edge_types(graph_cpu, target_etype)
    set_runtime_main_task_edge_types(target_edge_type[1], reverse_edge_type[1])

    if AUTO_SET_DENOISE_NODE_TYPES:
        args.denoise_node_types = f"{target_edge_type[0]},{target_edge_type[2]}"
    else:
        args.denoise_node_types = MANUAL_DENOISE_NODE_TYPES

    setup_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.set_device(args.cuda)
        torch.cuda.empty_cache()
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")

    header_msg = (
        f"===== Target edge: {target_edge_type} | reverse: {reverse_edge_type} | "
        f"denoise_node_types={args.denoise_node_types} | device={device} ====="
    )
    print(header_msg)
    logging.info(header_msg)

    write_config_file(
        os.path.join(target_dir, "config.txt"),
        args,
        target_edge_type,
        reverse_edge_type,
        args.denoise_node_types,
        log_path,
    )

    node_dict, edge_dict, num_nodes_dict = build_graph_metadata(graph_cpu)
    full_mask_src = build_mask_src(graph_cpu, target_edge_type)
    graph = graph_cpu.to(device)

    best_lists, last_lists, fold_rows = fivefold_cv_for_target_edge(
        args,
        device,
        node_dict,
        edge_dict,
        num_nodes_dict,
        graph,
        full_mask_src,
        target_edge_type,
        reverse_edge_type,
    )

    write_csv(fold_csv, csv_columns_for_fold(), fold_rows)
    mean_row = build_mean_row(
        args,
        target_edge_type,
        reverse_edge_type,
        args.denoise_node_types,
        graph_cpu.num_edges(etype=target_edge_type),
        best_lists,
        last_lists,
    )
    write_csv(mean_csv, csv_columns_for_mean(), [mean_row])
    append_csv(all_summary_path, csv_columns_for_mean(), mean_row)

    done_msg = (
        f"Saved target edge results: fold_csv={fold_csv} | mean_csv={mean_csv}"
    )
    print(done_msg)
    logging.info(done_msg)
    logging.info(
        "Training ends at: %s",
        datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )


def main():
    os.makedirs(RESULTS_ROOT, exist_ok=True)
    args = build_args()
    args.fivefold = True

    print("Loading graphs...")
    graph_tot, graph_train, graph_test, neg_graph_test = load_graphs(
        args.graphs_path,
        summary_names=["G_tot"],
    )
    graph_tot, _, _, _ = ablate_graphs(
        graph_tot,
        graph_train,
        graph_test,
        neg_graph_test,
        args.ablate_node_types,
        summary_names=["G_tot"],
    )

    all_summary_path = os.path.join(RESULTS_ROOT, "all_edge_summary.csv")
    if not RESUME and os.path.exists(all_summary_path):
        os.remove(all_summary_path)

    for target_etype in TARGET_EDGE_TYPES:
        run_target_edge(args, graph_tot, target_etype, all_summary_path)

    print(f"All-edge summary CSV: {all_summary_path}")


if __name__ == "__main__":
    main()
