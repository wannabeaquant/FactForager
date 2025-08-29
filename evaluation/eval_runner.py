import torch
from torch.utils.data import DataLoader
from typing import Dict

from evaluation.metrics import summarize, accuracy_from_logits, f1_from_logits


def evaluate_model(model: torch.nn.Module, data_loader: DataLoader, device: str = 'cpu') -> Dict:
    model.eval()
    probs = []
    prob_targets = []
    binary_logits_list = []
    binary_targets = []
    predictions = []

    with torch.no_grad():
        for batch in data_loader:
            # defensive checks for required fields
            if 'input_ids' not in batch or 'attention_mask' not in batch:
                raise ValueError('Batch is missing required keys: input_ids or attention_mask')
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            prob_pred, binary_logits = model(input_ids, attention_mask)

            probs.extend(prob_pred.detach().cpu().tolist())

            # prob_target may be missing for unlabeled data (skip but warn)
            if 'prob_target' in batch:
                prob_targets.extend(batch['prob_target'].cpu().tolist())
            else:
                prob_targets.extend([None] * prob_pred.size(0))

            binary_logits_list.append(binary_logits.detach().cpu())
            if 'binary_target' in batch:
                binary_targets.extend(batch['binary_target'].cpu().tolist())
            else:
                binary_targets.extend([None] * binary_logits.size(0))

            # store per-sample predictions (id if present)
            ids = batch.get('id', [None] * prob_pred.size(0)) if isinstance(batch, dict) else [None] * prob_pred.size(0)
            # if ids is tensor convert
            if isinstance(ids, torch.Tensor):
                try:
                    ids = ids.cpu().numpy().tolist()
                except Exception:
                    ids = [None] * prob_pred.size(0)

            for i in range(prob_pred.size(0)):
                predictions.append({
                    'id': ids[i] if i < len(ids) else None,
                    'p(Hallucination)': float(prob_pred.detach().cpu()[i].item()),
                    'label': 'Hallucination' if torch.argmax(binary_logits.detach().cpu()[i]).item() == 1 else 'Not Hallucination'
                })

    binary_logits_cat = torch.cat(binary_logits_list, dim=0)

    # filter None entries when computing metrics
    valid_mask = [pt is not None for pt in prob_targets]
    if not any(valid_mask):
        # unlabeled dataset — cannot compute many metrics
        metrics = {
            'pearson': None,
            'spearman': None,
            'brier': None,
            'auroc': None,
        }
    else:
        filtered_probs = [p for p, v in zip(probs, valid_mask) if v]
        filtered_pt = [pt for pt, v in zip(prob_targets, valid_mask) if v]
        metrics = summarize(filtered_probs, filtered_pt, binary_logits_cat[0:len(filtered_probs)], [bt for bt in binary_targets if bt is not None])
    # compute accuracy/f1 only when binary targets exist
    if any(bt is not None for bt in binary_targets):
        cleaned_binary_targets = [bt for bt in binary_targets if bt is not None]
        logits_for_targets = binary_logits_cat[:len(cleaned_binary_targets)]
        metrics['accuracy'] = accuracy_from_logits(logits_for_targets, torch.tensor(cleaned_binary_targets))
        metrics['f1'] = f1_from_logits(logits_for_targets, torch.tensor(cleaned_binary_targets))
    else:
        metrics['accuracy'] = None
        metrics['f1'] = None

    return {'metrics': metrics, 'predictions': predictions}
