import torch
import torch.nn as nn
from transformers import DebertaV2Tokenizer, DebertaV2Model
tokenizer = DebertaV2Tokenizer.from_pretrained('microsoft/deberta-v3-base')
model = DebertaV2Model.from_pretrained('microsoft/deberta-v3-base')

print("Model loaded successfully!")
import torch
import torch.nn as nn
from typing import Optional
from transformers import DebertaV2Tokenizer, DebertaV2Model


class HallucinationDetectionHead(nn.Module):
	def __init__(self, hidden_size: int = 768):
		super().__init__()

		# Probability head (regression: 0.0 to 1.0)
		self.probability_head = nn.Sequential(
			nn.Linear(hidden_size, 256),
			nn.ReLU(),
			nn.Dropout(0.1),
			nn.Linear(256, 1),
			nn.Sigmoid(),
		)
import torch
import torch.nn as nn
from typing import Optional
from transformers import DebertaV2Tokenizer, DebertaV2Model


class HallucinationDetectionHead(nn.Module):
	def __init__(self, hidden_size: int = 768):
		super().__init__()

		# Probability head (regression: 0.0 to 1.0)
		self.probability_head = nn.Sequential(
			nn.Linear(hidden_size, 256),
			nn.ReLU(),
			nn.Dropout(0.1),
			nn.Linear(256, 1),
			nn.Sigmoid(),
		)

		# Binary classification head
		self.binary_head = nn.Sequential(
			nn.Linear(hidden_size, 256),
			nn.ReLU(),
			nn.Dropout(0.1),
			nn.Linear(256, 2),  # [Not Hallucination, Hallucination]
		)

	def forward(self, features: torch.Tensor):
		prob_score = self.probability_head(features).squeeze(-1)  # [batch]
		binary_logits = self.binary_head(features)  # [batch, 2]
		return prob_score, binary_logits


def prepare_input(src: str, tgt: str, hyp: str, ref_type: str) -> str:
	"""Combine texts based on the SHROOM `ref` field.

	ref_type: 'tgt', 'src', or 'either'
	"""
	if ref_type == "tgt":
		return f"[CLS] {tgt} [SEP] {hyp} [SEP]"
	if ref_type == "src":
		return f"[CLS] {src} [SEP] {hyp} [SEP]"
	# either or unknown
	return f"[CLS] {src} [SEP] {tgt} [SEP] {hyp} [SEP]"


class SHROOMDetector(nn.Module):
	def __init__(self, pretrained_model_name: str = "microsoft/deberta-v3-base", device: Optional[str] = None):
		super().__init__()
		self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

		# Base model (feature extractor)
		self.deberta = DebertaV2Model.from_pretrained(pretrained_model_name)

		# Custom heads
		self.hallucination_head = HallucinationDetectionHead(hidden_size=self.deberta.config.hidden_size)

		# Move to device
		self.to(self.device)

	def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
		outputs = self.deberta(input_ids=input_ids, attention_mask=attention_mask)
		# Use first token (CLS) representation
		features = outputs.last_hidden_state[:, 0, :]
		prob_score, binary_logits = self.hallucination_head(features)
		return prob_score, binary_logits


# module-level tokenizer for convenience
tokenizer = DebertaV2Tokenizer.from_pretrained("microsoft/deberta-v3-base")


if __name__ == "__main__":
	print("Running quick SHROOMDetector smoke test (may download weights)...")
	detector = SHROOMDetector()

	sample = prepare_input("source text", "target text", "hypothesis output", "either")
	enc = tokenizer(sample, return_tensors="pt", truncation=True, max_length=256)

	input_ids = enc["input_ids"].to(detector.device)
	attention_mask = enc["attention_mask"].to(detector.device)

	detector.eval()
	with torch.no_grad():
		prob, logits = detector(input_ids, attention_mask)

	print("prob:", prob)
	print("logits:", logits)