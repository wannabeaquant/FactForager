import torch
import torch.nn as nn
from typing import Optional
from transformers import DebertaV2Model


class HallucinationDetectionHead(nn.Module):
    def __init__(self, hidden_size: int = 768):
        super().__init__()
        self.probability_head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

        self.binary_head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 2),
        )

    def forward(self, features: torch.Tensor):
        prob_score = self.probability_head(features).squeeze(-1)
        binary_logits = self.binary_head(features)
        return prob_score, binary_logits


class SHROOMDetector(nn.Module):
    """Wrapper around DeBERTa feature extractor + two heads.

    Forward signature:
      forward(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> (prob_score, binary_logits)
    """

    def __init__(self, pretrained_model_name: str = "microsoft/deberta-v3-base", device: Optional[str] = None):
        super().__init__()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.deberta = DebertaV2Model.from_pretrained(pretrained_model_name)
        self.hallucination_head = HallucinationDetectionHead(hidden_size=self.deberta.config.hidden_size)
        self.to(self.device)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        outputs = self.deberta(input_ids=input_ids, attention_mask=attention_mask)
        features = outputs.last_hidden_state[:, 0, :]
        prob_score, binary_logits = self.hallucination_head(features)
        return prob_score, binary_logits


if __name__ == '__main__':
    # quick smoke test (constructing the model will download weights if needed)
    print('Running SHROOMDetector smoke test...')
    detector = SHROOMDetector()
    import torch
    input_ids = torch.zeros((1, 8), dtype=torch.long).to(detector.device)
    attention_mask = torch.ones((1, 8), dtype=torch.long).to(detector.device)
    detector.eval()
    with torch.no_grad():
        prob, logits = detector(input_ids, attention_mask)
    print('prob:', prob)
    print('logits:', logits)
