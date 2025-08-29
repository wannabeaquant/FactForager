from pathlib import Path
import torch


def load_checkpoint_if_exists(model, ckpt_path: str):
    if ckpt_path and Path(ckpt_path).exists():
        try:
            model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
            print(f'Loaded checkpoint from {ckpt_path}')
        except Exception as e:
            print(f'Warning: failed to load checkpoint {ckpt_path}: {e}')
    return model
