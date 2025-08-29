import json
import torch
from torch.utils.data import Dataset
from transformers import DebertaV2Tokenizer

# module-level tokenizer (will download tokenizer files if not cached)
tokenizer = DebertaV2Tokenizer.from_pretrained('microsoft/deberta-v3-base')

class SHROOMDataset(Dataset):
    def __init__(self, json_file, tokenizer, max_length=512):
        with open(json_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def prepare_input(self, item):
        """Combine texts based on ref field"""
        src = item.get('src', '')
        tgt = item.get('tgt', '')
        hyp = item.get('hyp', '')
        ref = item.get('ref', 'src')

        if ref == "tgt":
            text = f"{tgt} [SEP] {hyp}"
        elif ref == "src":
            text = f"{src} [SEP] {hyp}"
        elif ref == "either":
            text = f"{src} [SEP] {tgt} [SEP] {hyp}"
        else:
            text = f"{src} [SEP] {hyp}"

        return text

    def __getitem__(self, idx):
        item = self.data[idx]

        input_text = self.prepare_input(item)

        encoding = self.tokenizer(
            input_text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )

        # remove batch dimension
        input_ids = encoding['input_ids'].squeeze(0)
        attention_mask = encoding['attention_mask'].squeeze(0)

        prob_value = item.get('p(Hallucination)', 0.0)
        prob_target = torch.tensor(prob_value, dtype=torch.float)
        binary_target = torch.tensor(1 if item.get('label', '') == 'Hallucination' else 0, dtype=torch.long)

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'prob_target': prob_target,
            'binary_target': binary_target
        }
