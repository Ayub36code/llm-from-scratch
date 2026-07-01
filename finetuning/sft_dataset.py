"""
finetuning/sft_dataset.py
==========================
Supervised Fine-Tuning (instruction tuning) dataset.

Chat template
-------------
We format multi-turn conversations into a single flat token stream using
a simple, explicit template (similar in spirit to ChatML / Llama chat
templates):

    <bos><|system|>\n{system}\n<|user|>\n{user_msg}\n<|assistant|>\n{assistant_msg}<eos>

Loss masking
------------
Critically, we only want the model to learn to *produce* assistant
turns -- not to learn to predict the user's or system's tokens (which
would just be modeling "what users tend to ask", not useful, and can
actively hurt instruction-following). So every target position that
falls inside a system/user span is set to `ignore_index` (-100 by
PyTorch convention) and excluded from the cross-entropy loss by
`F.cross_entropy(..., ignore_index=...)`. Only assistant-turn tokens
(and the EOS that ends them) contribute gradient.
"""

import os
import sys
from typing import List, Dict

import torch
from torch.utils.data import Dataset

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tokenizer.bpe_tokenizer import BPETokenizer

IGNORE_INDEX = -100

SYSTEM_TAG = "<|system|>"
USER_TAG = "<|user|>"
ASSISTANT_TAG = "<|assistant|>"


def format_conversation(example: Dict, tokenizer: BPETokenizer, max_len: int):
    """
    example = {
        "system": "You are a helpful assistant.",
        "turns": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}, ...]
    }
    Returns (input_ids, labels) both length <= max_len, left-truncated if needed.
    """
    ids: List[int] = [tokenizer.bos_id]
    labels: List[int] = [IGNORE_INDEX]

    def add_span(text: str, supervise: bool):
        span_ids = tokenizer.encode(text)
        ids.extend(span_ids)
        labels.extend(span_ids if supervise else [IGNORE_INDEX] * len(span_ids))

    if example.get("system"):
        add_span(f"{SYSTEM_TAG}\n{example['system']}\n", supervise=False)

    for turn in example["turns"]:
        if turn["role"] == "user":
            add_span(f"{USER_TAG}\n{turn['content']}\n", supervise=False)
        elif turn["role"] == "assistant":
            add_span(f"{ASSISTANT_TAG}\n{turn['content']}", supervise=True)
            ids.append(tokenizer.eos_id)
            labels.append(tokenizer.eos_id)  # supervise predicting EOS too -> model learns to stop

    ids = ids[:max_len]
    labels = labels[:max_len]
    return ids, labels


class SFTDataset(Dataset):
    """Each item: a fully tokenized, loss-masked conversation, padded to
    `max_len` (pad tokens are also excluded from the loss)."""

    def __init__(self, conversations: List[Dict], tokenizer: BPETokenizer, max_len: int = 256):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.examples = [format_conversation(c, tokenizer, max_len) for c in conversations]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ids, labels = self.examples[idx]
        pad_len = self.max_len - len(ids)
        input_ids = ids + [self.tokenizer.pad_id] * pad_len
        label_ids = labels + [IGNORE_INDEX] * pad_len
        # shift for next-token prediction: predict token t+1 from tokens <= t
        x = torch.tensor(input_ids[:-1], dtype=torch.long)
        y = torch.tensor(label_ids[1:], dtype=torch.long)
        return x, y


SAMPLE_SFT_DATA = [
    {
        "system": "You are a concise, helpful assistant.",
        "turns": [
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": "The capital of France is Paris."},
        ],
    },
    {
        "system": "You are a concise, helpful assistant.",
        "turns": [
            {"role": "user", "content": "Write a haiku about autumn."},
            {"role": "assistant", "content": "Leaves drift to the ground\nGolden light through bare branches\nAutumn whispers cold"},
        ],
    },
]

if __name__ == "__main__":
    tok = BPETokenizer.load(os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "tokenizer"))
    ds = SFTDataset(SAMPLE_SFT_DATA, tok, max_len=128)
    x, y = ds[0]
    print("input ids: ", x[:30].tolist())
    print("label ids:", y[:30].tolist())
    print("Decoded supervised span:",
          tok.decode([t for t in y.tolist() if t != IGNORE_INDEX]))
