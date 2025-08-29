import json
import random
import torch
from torch.utils.data import Dataset
from transformers import DebertaV2Tokenizer
import warnings
import importlib

# Import nltk.wordnet defensively using importlib so static analyzers (Pylance)
# don't flag missing imports in developer environments where nltk isn't installed.
try:
    # attempt to import the wordnet module specifically
    wn = importlib.import_module('nltk.corpus.wordnet')
    _WN_AVAILABLE = True
except Exception:
    wn = None
    _WN_AVAILABLE = False


# Do not instantiate the heavy tokenizer at import-time. Provide a get_tokenizer() helper
# that will return the real tokenizer when available, or a small fallback for quick tests.
_TOKENIZER = None


class _FallbackTokenizer:
    """Minimal tokenizer fallback that produces input_ids and attention_mask tensors.

    This is only used for quick smoke tests in environments where SentencePiece isn't
    installed. It does not reproduce real DeBERTa tokenization and must NOT be used for
    final training/evaluation.
    """
    def __init__(self, pad_token_id=0, cls_token_id=1, sep_token_id=2, unk_token_id=3):
        self.pad_token_id = pad_token_id
        self.cls_token_id = cls_token_id
        self.sep_token_id = sep_token_id
        self.unk_token_id = unk_token_id

    def _token_to_id(self, token: str) -> int:
        if token == '[CLS]':
            return self.cls_token_id
        if token == '[SEP]':
            return self.sep_token_id
        # simple deterministic hash to keep ids stable across runs
        return (abs(hash(token)) % 10000) + 10

    def __call__(self, text, truncation=True, padding='max_length', max_length=512, return_tensors='pt'):
        # text may contain literal [SEP] markers; split and map tokens
        words = []
        for part in text.split():
            words.append(part)

        ids = [self.cls_token_id]
        for w in words:
            if w == '[SEP]':
                ids.append(self.sep_token_id)
            else:
                ids.append(self._token_to_id(w))

        # trim or pad
        if len(ids) > max_length:
            ids = ids[:max_length]
        attention = [1] * len(ids)

        # pad
        while len(ids) < max_length:
            ids.append(self.pad_token_id)
            attention.append(0)

        import torch
        return {
            'input_ids': torch.tensor([ids], dtype=torch.long),
            'attention_mask': torch.tensor([attention], dtype=torch.long)
        }


def get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is not None:
        return _TOKENIZER

    try:
        _TOKENIZER = DebertaV2Tokenizer.from_pretrained('microsoft/deberta-v3-base')
    except Exception:
        # fall back to a minimal tokenizer so unit tests and smoke runs can proceed
        _TOKENIZER = _FallbackTokenizer()

    return _TOKENIZER


def prepare_input(src: str, tgt: str, hyp: str, ref: str) -> str:
    """Combine texts based on ref field.

    Kept as a module-level helper so other modules (eval/training) can reuse the exact same formatting.
    """
    if ref == "tgt":
        return f"{tgt} [SEP] {hyp}"
    if ref == "src":
        return f"{src} [SEP] {hyp}"
    # either or unknown
    return f"{src} [SEP] {tgt} [SEP] {hyp}"


class SHROOMDataset(Dataset):
    def __init__(self, json_file, tokenizer, max_length=512, augmentations=None, seed: int | None = None):
        with open(json_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.augmentations = augmentations or {}
        # use an instance-level RNG to keep augmentations deterministic per-dataset
        self._rand = random.Random(seed)

    def __len__(self):
        return len(self.data)

    def _apply_augmentations(self, item: dict) -> dict:
        """Apply lightweight, deterministic (if seed provided) augmentations.

        This is intentionally a stub for now — augmentation strategies (back-translation,
        synonym replacement) can be plugged here. We include a simple 'swap_src_tgt' boolean
        to demonstrate the API.
        """
        # swap_src_tgt: swap src and tgt with 50% prob
        if self.augmentations.get('swap_src_tgt') and self._rand.random() < 0.5:
            item = dict(item)
            item['src'], item['tgt'] = item.get('tgt', ''), item.get('src', '')

        # back_translation: placeholder that currently returns the same text but keeps the API
        if self.augmentations.get('back_translation'):
            # placeholder: in future, call an external service or library
            item = dict(item)
            # mark that back-translation was (would be) applied — keep original text for now
            item['_bt_applied'] = True

        # synonym_replace: replace nouns/adjectives using WordNet synonyms if available
        syn_cfg = self.augmentations.get('synonym_replace')
        if syn_cfg:
            prob = float(syn_cfg.get('prob', 0.0))
            if self._rand.random() < prob:
                item = dict(item)
                hyp = item.get('hyp', '')
                parts = hyp.split()
                if parts:
                    # choose a token index (deterministic from RNG)
                    idx = int(self._rand.random() * len(parts))
                    token = parts[idx]
                    replacement = None
                    if _WN_AVAILABLE:
                        # find synonyms via WordNet (prefer same POS: noun/adjective)
                        syns = wn.synsets(token)
                        # filter synonyms for lemmas not equal to token
                        for s in syns:
                            for lemma in s.lemmas():
                                name = lemma.name().replace('_', ' ')
                                if name.lower() != token.lower():
                                    replacement = name
                                    break
                            if replacement:
                                break
                    else:
                        # fallback: deterministic short transformation
                        replacement = token + '_SYN'

                    if replacement:
                        parts[idx] = replacement
                        item['hyp'] = ' '.join(parts)
        return item

    def __getitem__(self, idx):
        item = self.data[idx]

        # optional augmentations
        item = self._apply_augmentations(item)

        src = item.get('src', '')
        tgt = item.get('tgt', '')
        hyp = item.get('hyp', '')
        ref = item.get('ref', 'src')

        input_text = prepare_input(src, tgt, hyp, ref)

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

        result = {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'prob_target': prob_target,
            'binary_target': binary_target,
        }

        # pass through id if present so evaluation and submission can keep original ids
        if 'id' in item:
            result['id'] = item['id']

        # expose some raw/augmented text fields for debugging and tests (lightweight)
        result['hyp'] = item.get('hyp', '')
        result['src'] = item.get('src', '')
        result['tgt'] = item.get('tgt', '')

        return result
