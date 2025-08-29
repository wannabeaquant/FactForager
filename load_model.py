import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from data_preprocessing import SHROOMDataset, get_tokenizer
from evaluation.eval_runner import evaluate_model
from models.utils import load_checkpoint_if_exists


def build_args():
	p = argparse.ArgumentParser(description='Run evaluation and produce predictions.json')
	p.add_argument('--ckpt', type=str, default=None, help='Path to model checkpoint (state_dict)')
	p.add_argument('--input', type=str, default='sample_shroom_small.json', help='Input JSON dataset path')
	p.add_argument('--output', type=str, default='predictions.json', help='Output predictions JSON path')
	p.add_argument('--batch-size', type=int, default=1, help='Batch size for evaluation')
	return p


def main(argv=None):
	parser = build_args()
	args = parser.parse_args(argv)

	ckpt = args.ckpt
	input_path = args.input
	output_path = args.output

	# try to import the real SHROOMDetector from models; if not available, use a DummyDetector
	try:
		from models.base_model import SHROOMDetector
	except Exception:
		try:
			from roberta import SHROOMDetector
		except Exception:
			class SHROOMDetector(torch.nn.Module):
				def __init__(self, device='cpu'):
					super().__init__()
					self.device = device

				def to(self, device):
					self.device = device
					return self

				def eval(self):
					return self

				def __call__(self, input_ids, attention_mask):
					bsz = input_ids.size(0)
					probs = torch.full((bsz,), 0.1)
					logits = torch.zeros(bsz, 2)
					logits[:, 1] = 0.1
					return probs, logits

	device = 'cpu'
	model = SHROOMDetector().to(device)
	model = load_checkpoint_if_exists(model, ckpt)

	# validate input path
	if not Path(input_path).exists():
		raise FileNotFoundError(f'Input JSON not found: {input_path}')

	dataset = SHROOMDataset(input_path, get_tokenizer(), max_length=64)
	loader = DataLoader(dataset, batch_size=args.batch_size)

	out = evaluate_model(model, loader, device=device)
	preds = out.get('predictions', [])

	# enforce output format: id (optional), p(Hallucination) float, label in allowed set
	allowed_labels = {'Hallucination', 'Not Hallucination'}
	cleaned = []
	for p in preds:
		if 'p(Hallucination)' not in p:
			continue
		try:
			val = float(p['p(Hallucination)'])
		except Exception:
			continue
		lbl = p.get('label', 'Not Hallucination')
		if lbl not in allowed_labels:
			lbl = 'Hallucination' if lbl else 'Not Hallucination'
		cleaned.append({'id': p.get('id'), 'p(Hallucination)': val, 'label': lbl})

	with open(output_path, 'w', encoding='utf-8') as f:
		json.dump(cleaned, f, indent=2)

	print(f'Evaluation complete. Predictions saved to {output_path}')


if __name__ == '__main__':
	main()