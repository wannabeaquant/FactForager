import numpy as np
import torch

from evaluation.metrics import pearson_corr, spearman_corr, brier_score, auroc_binary
from evaluation.metrics import accuracy_from_logits, f1_from_logits


def test_metrics_basic():
    # synthetic probabilities and targets
    probs = [0.1, 0.9, 0.8, 0.2]
    prob_targets = [0.0, 1.0, 1.0, 0.0]
    binary_targets = [0, 1, 1, 0]

    p = pearson_corr(probs, prob_targets)
    s = spearman_corr(probs, prob_targets)
    assert isinstance(p, float)
    assert isinstance(s, float)

    b = brier_score(probs, prob_targets)
    assert 0.0 <= b <= 1.0

    auroc_val = auroc_binary(probs, binary_targets)
    assert 0.0 <= auroc_val <= 1.0

    # prepare logits tensor for accuracy/f1
    # create logits so that argmax matches binary_targets
    logits = torch.tensor([[0.9, 0.1], [0.1, 0.9], [0.2, 0.8], [0.7, 0.3]])
    targets = torch.tensor(binary_targets)

    acc = accuracy_from_logits(logits, targets)
    f1 = f1_from_logits(logits, targets)
    assert acc == 1.0
    assert 0.0 <= f1 <= 1.0
