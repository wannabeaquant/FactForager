import json
import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader

# ensure project root is on PYTHONPATH so imports like `from data_preprocessing import ...` work
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data_preprocessing import SHROOMDataset, get_tokenizer
from evaluation.eval_runner import evaluate_model

try:
    from roberta import SHROOMDetector
except Exception:
    # If the full model can't be imported (heavy dependencies), provide a tiny deterministic
    # DummyDetector that adheres to the interface so Stream B smoke tests can run.
    import torch

    class SHROOMDetector(torch.nn.Module):
        def __init__(self, hidden_size=768, device: str = 'cpu'):
            super().__init__()
            self.device = device

        def to(self, device):
            self.device = device
            return self

        def eval(self):
            return self

        def __call__(self, input_ids, attention_mask):
            # input_ids: [B, L]
            bsz = input_ids.size(0)
            # deterministic dummy outputs
            probs = torch.zeros(bsz, dtype=torch.float)
            logits = torch.zeros(bsz, 2, dtype=torch.float)
            # if attention mask has any non-zero, set a small prob for variation
            if attention_mask.sum() > 0:
                probs += 0.1
                logits[:, 1] = 0.1
            return probs, logits


def quick_eval():
    dataset = SHROOMDataset('sample_shroom_small.json', get_tokenizer(), max_length=64)
    loader = DataLoader(dataset, batch_size=1)

    device = 'cpu'
    model = SHROOMDetector().to(device)

    metrics = evaluate_model(model, loader, device=device)
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    quick_eval()
