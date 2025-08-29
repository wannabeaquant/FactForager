import math
from typing import Optional

import torch
import torch.nn as nn


class TemperatureScaler(nn.Module):
    """Simple temperature scaling for binary logits (2-class logits expected).

    Usage:
      ts = TemperatureScaler()
      ts.fit(logits_tensor, targets_tensor)
      calibrated_probs = ts.predict_proba(logits_tensor)
    """

    def __init__(self, init_temp: float = 1.0):
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor(float(init_temp)))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        # logits shape [N, C]
        temp = torch.clamp(self.temperature, min=1e-3, max=1e3)
        return logits / temp

    def predict_proba(self, logits: torch.Tensor) -> torch.Tensor:
        scaled = self.forward(logits)
        probs = torch.softmax(scaled, dim=-1)
        # return probability of positive class (index 1)
        return probs[:, 1]

    def fit(self, logits: torch.Tensor, targets: torch.Tensor, lr: float = 0.01, max_iter: int = 200) -> float:
        """Fit temperature by minimizing NLL on validation logits/targets.

        logits: [N, 2], targets: [N] (0/1)
        Returns the learned temperature.
        """
        # defensive: ensure targets present and not all None
        if targets is None or len(targets) == 0:
            raise ValueError('No targets provided to TemperatureScaler.fit — cannot calibrate without labels')

        self.train()
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr)
        nll = nn.CrossEntropyLoss()

        logits = logits.detach()
        targets = targets.detach().long()

        def closure():
            optimizer.zero_grad()
            loss = nll(self.forward(logits), targets)
            loss.backward()
            return loss

        for _ in range(max_iter):
            optimizer.step(closure)

        self.eval()
        return float(self.temperature.detach().cpu().item())
