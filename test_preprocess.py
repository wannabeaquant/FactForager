from data_preprocessing import SHROOMDataset, get_tokenizer
from torch.utils.data import DataLoader

if __name__ == '__main__':
    dataset = SHROOMDataset('sample_shroom_small.json', get_tokenizer(), max_length=64)
    loader = DataLoader(dataset, batch_size=1)
    batch = next(iter(loader))
    print('Keys:', list(batch.keys()))
    for k,v in batch.items():
        print(k, type(v), getattr(v, 'shape', None))
