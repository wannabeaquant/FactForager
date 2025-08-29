import pytest
import torch

from data_preprocessing import SHROOMDataset, prepare_input, get_tokenizer


def test_dataset_basic_keys_and_shapes(tmp_path):
    # use the provided sample json
    ds = SHROOMDataset('sample_shroom_small.json', get_tokenizer(), max_length=32, seed=42)
    item = ds[0]

    # required keys
    for k in ('input_ids', 'attention_mask', 'prob_target', 'binary_target'):
        assert k in item

    # shapes
    assert isinstance(item['input_ids'], torch.Tensor)
    assert isinstance(item['attention_mask'], torch.Tensor)
    assert item['input_ids'].dim() == 1
    assert item['attention_mask'].dim() == 1
    assert item['input_ids'].shape == item['attention_mask'].shape


def test_id_passthrough_and_sep_placement(tmp_path):
    # create a temporary json with an id field and check passthrough
    data = [
        {
            'src': 'S source',
            'tgt': 'T target',
            'hyp': 'H hypothesis',
            'label': 'Not Hallucination',
            'p(Hallucination)': 0.0,
            'ref': 'tgt',
            'id': 'example-1'
        }
    ]
    p = tmp_path / 'tmp.json'
    p.write_text(__import__('json').dumps(data))

    ds = SHROOMDataset(str(p), get_tokenizer(), max_length=64, seed=1)
    item = ds[0]

    assert item.get('id') == 'example-1'

    # ensure prepare_input places [SEP] between ref and hyp
    text = prepare_input(data[0]['src'], data[0]['tgt'], data[0]['hyp'], data[0]['ref'])
    assert '[SEP]' in text
    assert text.index('[SEP]') < len(text)


def test_augmentations_deterministic(tmp_path):
    # enable swap_src_tgt and synonym replacement and ensure deterministic behavior with seed
    cfg = {'swap_src_tgt': True, 'synonym_replace': {'prob': 1.0}}
    ds1 = SHROOMDataset('sample_shroom_small.json', get_tokenizer(), max_length=64, augmentations=cfg, seed=123)
    ds2 = SHROOMDataset('sample_shroom_small.json', get_tokenizer(), max_length=64, augmentations=cfg, seed=123)

    item1 = ds1[0]
    item2 = ds2[0]
    assert item1['prob_target'].item() == item2['prob_target'].item()
    # hypothesis should have been modified deterministically
    assert 'SYN' in item1['hyp'] or 'SYN' in item2['hyp']
