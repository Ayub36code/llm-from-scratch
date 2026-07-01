"""
training/dataset.py
====================
Efficient dataset for next-token-prediction pretraining.

The token streams produced by data/prepare_data.py are flat uint16
arrays on disk. We memory-map them (np.memmap) so that even a corpus far
larger than RAM can be iterated over without ever loading it all at once.

Batching strategy (GPT-2 / nanoGPT style): rather than padding variable
length documents, we treat the entire token stream as one long sequence
and sample random contiguous windows of length `block_size + 1` from it.
  - input  x = window[0 : block_size]
  - target y = window[1 : block_size + 1]   (x shifted left by one)
This is "teacher forcing": at every position t, the target is the *true*
next token, and the model is trained to predict it from the true
preceding context (not from its own previous predictions).
"""

import os

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class TokenBinDataset(Dataset):
    """Wraps a memmapped uint16 token file and yields fixed-length
    (input, target) windows. __len__ is defined so a DataLoader can shuffle
    indices, but the *content* of each sample is just an offset into the
    stream -- this keeps memory usage O(1) regardless of corpus size."""

    def __init__(self, bin_path: str, block_size: int):
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.block_size = block_size
        # number of distinct (non-overlapping-by-default but here we allow
        # overlap for more training signal) starting offsets
        self.n_samples = max(0, len(self.data) - block_size - 1)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        chunk = self.data[idx: idx + self.block_size + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


def get_dataloader(bin_path: str, block_size: int, batch_size: int,
                    shuffle: bool = True, num_workers: int = 0) -> DataLoader:
    ds = TokenBinDataset(bin_path, block_size)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )


def random_batch(bin_path_cache: dict, bin_path: str, block_size: int,
                  batch_size: int, device: str):
    """Lightweight alternative to a DataLoader for very fast random
    sampling (no worker overhead) -- handy for quick training scripts on
    a single small corpus, used by training/train.py for the demo run."""
    if bin_path not in bin_path_cache:
        bin_path_cache[bin_path] = np.memmap(bin_path, dtype=np.uint16, mode="r")
    data = bin_path_cache[bin_path]
    ix = np.random.randint(0, len(data) - block_size - 1, size=batch_size)
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y
