import torch
from models.base_model import SHROOMDetector
from data_preprocessing import get_tokenizer

# Re-export tokenizer helper for convenience
def get_smoke_tokenizer():
	return get_tokenizer()


if __name__ == '__main__':
	print('Running SHROOMDetector smoke test (may download weights)...')
	detector = SHROOMDetector()
	tok = get_smoke_tokenizer()
	sample = 'source [SEP] target [SEP] hypothesis'
	enc = tok(sample, return_tensors='pt', truncation=True, max_length=256)
	input_ids = enc['input_ids'].to(detector.device)
	attention_mask = enc['attention_mask'].to(detector.device)
	detector.eval()
	with torch.no_grad():
		prob, logits = detector(input_ids, attention_mask)
	print('prob:', prob)
	print('logits:', logits)