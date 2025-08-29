import math
from typing import Sequence

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from scipy.stats import pearsonr, spearmanr


def brier_score(probs: Sequence[float], targets: Sequence[float]) -> float:
    probs = np.asarray(probs)
    targets = np.asarray(targets)
    return float(np.mean((probs - targets) ** 2))


def pearson_corr(probs: Sequence[float], targets: Sequence[float]) -> float:
    try:
        r, _ = pearsonr(probs, targets)
        if math.isnan(r):
            return 0.0
        return float(r)
    except Exception:
        return 0.0


def spearman_corr(probs: Sequence[float], targets: Sequence[float]) -> float:
    try:
        r, _ = spearmanr(probs, targets)
        if math.isnan(r):
            return 0.0
        return float(r)
    except Exception:
        return 0.0


def auroc_binary(probs: Sequence[float], binary_targets: Sequence[int]) -> float:
    try:
        return float(roc_auc_score(binary_targets, probs))
    except Exception:
        return 0.0


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=-1).cpu().numpy()
    return float(accuracy_score(targets.cpu().numpy(), preds))


def f1_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=-1).cpu().numpy()
    return float(f1_score(targets.cpu().numpy(), preds, zero_division=0))


def summarize(probs, prob_targets, binary_logits, binary_targets):
    probs = np.asarray(probs)
    prob_targets = np.asarray(prob_targets)
    binary_targets = np.asarray(binary_targets)

    metrics = {
        'pearson': pearson_corr(probs, prob_targets),
        'spearman': spearman_corr(probs, prob_targets),
        'brier': brier_score(probs, prob_targets),
        'auroc': auroc_binary(probs, (binary_targets).astype(int)),
    }
    return metrics
