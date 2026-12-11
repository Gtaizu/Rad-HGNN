import math
import random

import dgl
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    roc_auc_score,
)


def _prob_to_logit(prob):
    prob = float(np.clip(prob, 1e-7, 1.0 - 1e-7))
    return float(np.log(prob / (1.0 - prob)))


def _classification_metrics_at_threshold(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "ACC": accuracy_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "RECALL": recall,
        "SPE": specificity,
        "PRE": precision_score(y_true, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }


def compute_all_metrics_detail(pos_logit, neg_logit):
    pos_logit = pos_logit.view(-1)
    neg_logit = neg_logit.view(-1)

    y_true = np.concatenate([
        np.ones(pos_logit.numel(), dtype=np.int64),
        np.zeros(neg_logit.numel(), dtype=np.int64),
    ])

    y_logit = torch.cat([pos_logit, neg_logit]).detach().cpu()
    y_prob = torch.sigmoid(y_logit).numpy()

    roc_auc = roc_auc_score(y_true, y_prob)
    aupr = average_precision_score(y_true, y_prob)

    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if thresholds.size == 0:
        best_threshold = 0.5
    else:
        f1_scores = 2 * precision[:-1] * recall[:-1] / (
            precision[:-1] + recall[:-1] + 1e-8
        )
        best_threshold = float(thresholds[int(np.argmax(f1_scores))])

    best_f1_metrics = _classification_metrics_at_threshold(
        y_true,
        y_prob,
        best_threshold,
    )
    fixed_05_metrics = _classification_metrics_at_threshold(
        y_true,
        y_prob,
        0.5,
    )

    return {
        "AUC": roc_auc,
        "AUPR": aupr,
        "ACC": best_f1_metrics["ACC"],
        "F1": best_f1_metrics["F1"],
        "RECALL": best_f1_metrics["RECALL"],
        "SPE": best_f1_metrics["SPE"],
        "PRE": best_f1_metrics["PRE"],
        "MCC": best_f1_metrics["MCC"],
        "BS": brier_score_loss(y_true, y_prob),
        "THR": best_threshold,
        "THR_LOGIT": _prob_to_logit(best_threshold),
        "ACC_05": fixed_05_metrics["ACC"],
        "F1_05": fixed_05_metrics["F1"],
        "RECALL_05": fixed_05_metrics["RECALL"],
        "SPE_05": fixed_05_metrics["SPE"],
        "PRE_05": fixed_05_metrics["PRE"],
        "MCC_05": fixed_05_metrics["MCC"],
    }


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def compute_loss(pos_score, neg_score):
    pos_score = pos_score.view(-1)
    neg_score = neg_score.view(-1)
    scores = torch.cat([pos_score, neg_score])
    labels = torch.cat([
        torch.ones_like(pos_score),
        torch.zeros_like(neg_score),
    ])
    return F.binary_cross_entropy_with_logits(scores, labels)


class HeteroDotProductPredictor(nn.Module):
    def __init__(self, normalize=True, scale=10.0):
        super().__init__()
        self.normalize = normalize
        self.scale = float(scale)

    def forward(self, graph, embeddings, edge_type):
        with graph.local_scope():
            src_type, _, dst_type = edge_type
            src, dst = graph.edges(etype=edge_type)
            h_src = embeddings[src_type][src]
            h_dst = embeddings[dst_type][dst]

            if self.normalize:
                h_src = F.normalize(h_src, p=2, dim=-1, eps=1e-12)
                h_dst = F.normalize(h_dst, p=2, dim=-1, eps=1e-12)

            score = (h_src * h_dst).sum(dim=-1)
            if self.normalize:
                score = score * self.scale
            return score


def construct_neg_graph(graph, k, edge_type, mask_src=None):
    device = graph.device
    src_type, _, dst_type = edge_type
    n_src = graph.num_nodes(src_type)
    n_dst = graph.num_nodes(dst_type)
    src_graph, dst_graph = graph.edges(etype=edge_type)

    positive_dst = [set() for _ in range(n_src)]
    for src, dst in zip(src_graph.tolist(), dst_graph.tolist()):
        positive_dst[int(src)].add(int(dst))

    eids = torch.arange(graph.num_edges(etype=edge_type), dtype=torch.long, device=device)
    neg_graph = dgl.remove_edges(graph, eids, etype=edge_type)

    for src_id in range(n_src):
        if not positive_dst[src_id]:
            continue

        existing_dst = set() if mask_src is None else set(mask_src[src_id])
        blocked_dst = positive_dst[src_id] | existing_dst
        target_neg = min(int(math.ceil(k * len(positive_dst[src_id]))), n_dst - len(blocked_dst))
        if target_neg <= 0:
            continue

        neg_dst = set()
        while len(neg_dst) < target_neg:
            candidate = torch.randint(0, n_dst, (1,)).item()
            if candidate not in blocked_dst:
                neg_dst.add(candidate)

        neg_graph.add_edges(
            torch.full((len(neg_dst),), src_id, dtype=torch.long, device=device),
            torch.tensor(list(neg_dst), dtype=torch.long, device=device),
            etype=edge_type,
        )

    return neg_graph


__all__ = [
    "HeteroDotProductPredictor",
    "compute_all_metrics_detail",
    "compute_loss",
    "construct_neg_graph",
    "setup_seed",
]
