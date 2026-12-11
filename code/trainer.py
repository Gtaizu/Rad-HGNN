import logging

import dgl
import numpy as np
import torch
from sklearn.model_selection import KFold

from Method import (
    DENOISE_PRINT_STATS,
    build_model,
    build_predictor,
    log_and_print,
)
from utils import (
    compute_all_metrics_detail,
    compute_loss,
    construct_neg_graph,
)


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


def compute_metric_dict(pos_score, neg_score):
    return compute_all_metrics_detail(pos_score, neg_score)


def format_metric_line(prefix, metrics):
    metric_text = " | ".join(f"{name}: {metrics[name]:.4f}" for name in METRIC_NAMES)
    return f"{prefix} | {metric_text}"


def _format_tensor_stats(name, values):
    values = values.detach().view(-1).float().cpu()
    if values.numel() == 0:
        return f"{name}: n=0"

    quantiles = torch.quantile(
        values,
        torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95]),
    )
    return (
        f"{name}: n={values.numel()} "
        f"mean={values.mean().item():.4f} "
        f"std={values.std(unbiased=False).item():.4f} "
        f"min={values.min().item():.4f} "
        f"p05={quantiles[0].item():.4f} "
        f"p25={quantiles[1].item():.4f} "
        f"p50={quantiles[2].item():.4f} "
        f"p75={quantiles[3].item():.4f} "
        f"p95={quantiles[4].item():.4f} "
        f"max={values.max().item():.4f}"
    )


def format_score_stats(prefix, pos_score, neg_score):
    return (
        f"{prefix} | "
        f"{_format_tensor_stats('pos_logit', pos_score)} | "
        f"{_format_tensor_stats('neg_logit', neg_score)}"
    )


def format_progress(
    epoch,
    total_epoch,
    link_loss,
    total_loss,
    best_aupr,
    extra_losses=None,
):
    bar_width = 30
    progress = epoch / total_epoch
    filled = int(bar_width * progress)
    bar = "=" * filled + "." * (bar_width - filled)
    best_text = "N/A" if best_aupr < 0 else f"{best_aupr:.4f}"
    loss_parts = [
        f"Link/BCE: {link_loss:.4f}",
    ]
    if extra_losses:
        loss_parts.extend(
            f"{name}: {value:.4f}"
            for name, value in extra_losses.items()
        )
    loss_parts.append(f"Total: {total_loss:.4f}")
    loss_text = " | ".join(loss_parts)
    return (
        f"[{bar}] {epoch:03d}/{total_epoch} "
        f"{loss_text} | Best AUPR: {best_text}"
    )


def get_model_auxiliary_losses(model):
    if hasattr(model, "auxiliary_losses"):
        return model.auxiliary_losses()
    return {}


def format_auxiliary_losses(auxiliary_losses):
    if not auxiliary_losses:
        return {}, None

    display = {}
    totals = []
    for name, value in auxiliary_losses.items():
        if name == "denoise_total":
            totals.append(value)
            display["Denoise"] = value.detach().item()
        elif name == "denoise_gate":
            display["Denoise/gate"] = value.detach().item()
        else:
            display[name] = value.detach().item()
    total = torch.stack(totals).sum() if totals else None
    return display, total


def format_denoise_stats(model):
    if not hasattr(model, "denoise_stats"):
        return None
    stats = model.denoise_stats()
    if not stats:
        return None
    items = sorted(stats.items())
    return "Denoise stats | " + " | ".join(
        f"{name}: {value:.4f}"
        for name, value in items
    )


def clone_state_dict(module):
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def summarize_metrics(title, metric_lists):
    log_and_print("==========================")
    log_and_print(title)

    for metric_name, values in metric_lists.items():
        values = np.asarray(values, dtype=float)
        values_str = [round(v, 4) for v in values.tolist()]
        msg = (
            f"{metric_name}: avg={values.mean():.4f} +/- {values.std():.4f} | "
            f"values={values_str}"
        )
        log_and_print(msg)

    log_and_print("==========================")


def train_model(
    args,
    device,
    edge_type,
    model,
    graph_msg,
    graph_train,
    graph_eval_pos,
    graph_eval_neg,
    mask_src=None,
    return_last_metrics=False,
):
    best_epoch = 0
    best_metrics = None
    best_model_state = None
    best_predictor_state = None
    last_epoch_metrics = None

    predictor = build_predictor(args, device)
    trainable_params = list(model.parameters()) + list(predictor.parameters())
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    for epoch in range(1, args.n_epoch + 1):
        model.train()
        predictor.train()

        neg_graph = construct_neg_graph(graph_train, args.k_neg, edge_type, mask_src).to(device)
        embeddings = model(graph_msg)
        pos_score = predictor(graph_train, embeddings, edge_type)
        neg_score = predictor(neg_graph, embeddings, edge_type)

        link_loss = compute_loss(pos_score, neg_score)
        auxiliary_losses = get_model_auxiliary_losses(model)
        extra_loss_display, auxiliary_total = format_auxiliary_losses(auxiliary_losses)
        if auxiliary_total is None:
            auxiliary_total = link_loss.new_zeros(())
        total_loss = link_loss + auxiliary_total

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, args.clip)
        optimizer.step()

        progress_msg = format_progress(
            epoch,
            args.n_epoch,
            link_loss.item(),
            total_loss.item(),
            -1.0 if best_metrics is None else best_metrics["AUPR"],
            extra_losses=extra_loss_display,
        )
        print("\r" + progress_msg, end="", flush=True)

        if epoch % 10 == 0:
            model.eval()
            predictor.eval()
            with torch.no_grad():
                eval_embeddings = model(graph_msg)
                pos_score = predictor(graph_eval_pos, eval_embeddings, edge_type)
                neg_score = predictor(graph_eval_neg, eval_embeddings, edge_type)
                metrics = compute_metric_dict(pos_score, neg_score)
                last_epoch_metrics = metrics
                denoise_stats_msg = (
                    format_denoise_stats(model)
                    if DENOISE_PRINT_STATS
                    else None
                )
                if args.print_score_stats:
                    train_pos_score = predictor(graph_train, eval_embeddings, edge_type)
                    train_neg_score = predictor(neg_graph, eval_embeddings, edge_type)

            is_best = best_metrics is None or metrics["AUPR"] > best_metrics["AUPR"]
            if is_best:
                best_epoch = epoch
                best_metrics = metrics
                best_model_state = clone_state_dict(model)
                best_predictor_state = clone_state_dict(predictor)

            print("\r" + progress_msg)
            eval_msg = format_metric_line(
                f"[Eval {epoch:03d}/{args.n_epoch}]",
                metrics,
            )
            if is_best:
                eval_msg += " | Best: *"
            else:
                eval_msg += f" | Best epoch: {best_epoch:03d} | Best AUPR: {best_metrics['AUPR']:.4f}"
            print(eval_msg)
            logging.info(progress_msg)
            logging.info(eval_msg)
            if denoise_stats_msg is not None:
                print(denoise_stats_msg)
                logging.info(denoise_stats_msg)
            if args.print_score_stats:
                train_score_msg = format_score_stats(
                    f"[Score {epoch:03d}/{args.n_epoch} train logits]",
                    train_pos_score,
                    train_neg_score,
                )
                eval_score_msg = format_score_stats(
                    f"[Score {epoch:03d}/{args.n_epoch} eval logits]",
                    pos_score,
                    neg_score,
                )
                print(train_score_msg)
                print(eval_score_msg)
                logging.info(train_score_msg)
                logging.info(eval_score_msg)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if last_epoch_metrics is None or args.n_epoch % 10 != 0:
        model.eval()
        predictor.eval()
        with torch.no_grad():
            eval_embeddings = model(graph_msg)
            pos_score = predictor(graph_eval_pos, eval_embeddings, edge_type)
            neg_score = predictor(graph_eval_neg, eval_embeddings, edge_type)
            last_epoch_metrics = compute_metric_dict(pos_score, neg_score)
        last_msg = format_metric_line(f"[Last epoch {args.n_epoch:03d}]", last_epoch_metrics)
        print("\r" + last_msg)
        logging.info(last_msg)
    else:
        last_msg = format_metric_line(f"[Last epoch {args.n_epoch:03d}]", last_epoch_metrics)
        logging.info(last_msg)

    if best_metrics is None:
        best_metrics = last_epoch_metrics
        best_epoch = args.n_epoch
        best_model_state = clone_state_dict(model)
        best_predictor_state = clone_state_dict(predictor)

    if args.n_epoch % 10 != 0:
        print()
    model.load_state_dict(best_model_state)
    predictor.load_state_dict(best_predictor_state)

    best_msg = format_metric_line(f"[Best epoch {best_epoch:03d}]", best_metrics)
    print(best_msg)
    logging.info(best_msg)
    best_result = evaluate_model(
        args,
        model,
        predictor,
        graph_msg,
        graph_eval_pos,
        graph_eval_neg,
        edge_type,
        print_metrics=False,
    )
    if return_last_metrics:
        embeddings, predictor, best_eval_metrics = best_result
        return embeddings, predictor, best_eval_metrics, last_epoch_metrics
    return best_result


def evaluate_model(args, model, predictor, graph_msg, graph_eval_pos, graph_eval_neg, edge_type, print_metrics=True):
    model.eval()
    predictor.eval()
    with torch.no_grad():
        embeddings = model(graph_msg)
        pos_score = predictor(graph_eval_pos, embeddings, edge_type)
        neg_score = predictor(graph_eval_neg, embeddings, edge_type)

        metrics = compute_metric_dict(pos_score, neg_score)
        if print_metrics:
            pos_mean = pos_score.mean().item()
            neg_mean = neg_score.mean().item()
            print(format_metric_line(f"Pos: {pos_mean:.4f} | Neg: {neg_mean:.4f}", metrics))
            logging.info(format_metric_line("Evaluation", metrics))

    return embeddings, predictor, metrics


def fivefold_cv(args, device, node_dict, edge_dict, num_nodes_dict, graph, full_mask_src, edge_type):
    rev_edge_type = ("drug", "rev_circ_drug", "circ")
    src, dst = graph.edges(etype=edge_type)
    num_edges = graph.num_edges(etype=edge_type)
    all_eids = np.arange(num_edges)
    kfold = KFold(n_splits=5, shuffle=True, random_state=args.seed)
    fold_splits = [
        (all_eids[train_idx], all_eids[val_idx])
        for train_idx, val_idx in kfold.split(all_eids)
    ]

    covered_eids = np.concatenate([val_eids for _, val_eids in fold_splits])
    if len(covered_eids) != num_edges or len(np.unique(covered_eids)) != num_edges:
        raise ValueError("5-fold split failed: validation folds do not cover each positive edge exactly once.")

    cv_best_metrics = {name: [] for name in METRIC_NAMES}
    cv_last_metrics = {name: [] for name in METRIC_NAMES}
    seen_val_edges = set()

    split_msg = (
        "5-fold split: sklearn.model_selection.KFold("
        f"n_splits=5, shuffle=True, random_state={args.seed}) over circ-drug edge ids"
    )
    print(split_msg)
    logging.info(split_msg)

    for fold_idx, (train_eids_np, val_eids_np) in enumerate(fold_splits, start=1):
        logging.info("fold %s :", fold_idx)

        val_eids = torch.as_tensor(val_eids_np, dtype=torch.long, device=src.device)
        train_eids = torch.as_tensor(train_eids_np, dtype=torch.long, device=src.device)

        val_pos_src = src[val_eids]
        val_pos_dst = dst[val_eids]
        train_pos_src = src[train_eids]
        train_pos_dst = dst[train_eids]

        val_edges = set(zip(val_pos_src.detach().cpu().tolist(), val_pos_dst.detach().cpu().tolist()))
        train_edges = set(zip(train_pos_src.detach().cpu().tolist(), train_pos_dst.detach().cpu().tolist()))
        overlap_size = len(val_edges & train_edges)
        repeated_val_edges = len(seen_val_edges & val_edges)
        if overlap_size != 0:
            raise ValueError(f"Fold {fold_idx} leakage: validation and training positives overlap.")
        if repeated_val_edges != 0:
            raise ValueError(f"Fold {fold_idx} split error: validation positives repeated across folds.")
        seen_val_edges.update(val_edges)

        rev_val_eids = graph.edge_ids(val_pos_dst, val_pos_src, etype=rev_edge_type)
        rev_train_eids = graph.edge_ids(train_pos_dst, train_pos_src, etype=rev_edge_type)

        graph_train_cv = dgl.remove_edges(graph, val_eids, etype=edge_type)
        graph_train_cv = dgl.remove_edges(graph_train_cv, rev_val_eids, etype=rev_edge_type)
        graph_val = dgl.remove_edges(graph, train_eids, etype=edge_type)
        graph_val = dgl.remove_edges(graph_val, rev_train_eids, etype=rev_edge_type)

        model = build_model(
            args,
            device,
            node_dict,
            edge_dict,
            num_nodes_dict,
        )
        neg_graph_val = construct_neg_graph(graph_val, args.k_neg_test, edge_type, full_mask_src)

        fold_msg = (
            f"Fold {fold_idx}: train_pos={len(train_eids_np)} | "
            f"val_pos={len(val_eids_np)} | overlap={overlap_size} | "
            f"G_train_pos={graph_train_cv.num_edges(etype=edge_type)} | "
            f"G_val_pos={graph_val.num_edges(etype=edge_type)} | "
            f"val_neg={neg_graph_val.num_edges(etype=edge_type)}"
        )
        print(fold_msg)
        logging.info(fold_msg)
        _, _, best_metrics, last_metrics = train_model(
            args,
            device,
            edge_type,
            model,
            graph_train_cv,
            graph_train_cv,
            graph_val,
            neg_graph_val,
            full_mask_src,
            return_last_metrics=True,
        )
        for metric_name in cv_best_metrics:
            cv_best_metrics[metric_name].append(best_metrics[metric_name])
            cv_last_metrics[metric_name].append(last_metrics[metric_name])

    if len(seen_val_edges) != num_edges:
        raise ValueError(
            "5-fold split failed: unique validation edge count does not match "
            f"positive edge count ({len(seen_val_edges)} != {num_edges})."
        )

    summarize_metrics("5-fold cross validation best-epoch metrics", cv_best_metrics)
    summarize_metrics("5-fold cross validation last-epoch metrics", cv_last_metrics)
    return cv_best_metrics, cv_last_metrics
