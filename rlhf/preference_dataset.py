"""
rlhf/preference_dataset.py
============================
Human preference data for reward modeling.

Format: each example is a PROMPT plus a PAIR of model completions
(chosen, rejected), where "chosen" is the completion human annotators
preferred (e.g. more helpful, honest, harmless). This pairwise-comparison
format (rather than absolute 1-5 ratings) is the standard RLHF setup
(Christiano et al., 2017; Ouyang et al., 2022, InstructGPT) because
humans are much more reliable at relative judgments ("A is better than
B") than at calibrated absolute scores.

In a production pipeline this data comes from:
  1. Sampling K completions per prompt from the SFT model (often at
     different temperatures for diversity).
  2. Showing pairs (or full rankings, then derived into pairs) to human
     labelers with detailed rating guidelines (helpfulness, harmlessness,
     honesty criteria) and inter-annotator agreement checks.
Here we provide the dataset *class* plus a tiny synthetic example set so
the reward-model training loop below is fully runnable end-to-end; swap
`SAMPLE_PREFERENCE_DATA` for real labeled data in production.
"""

import os
import sys
from typing import List, Dict

import torch
from torch.utils.data import Dataset

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tokenizer.bpe_tokenizer import BPETokenizer


class PreferenceDataset(Dataset):
    """Each item returns (chosen_ids, rejected_ids), both
    prompt+completion token sequences padded to the same length, for the
    pairwise reward-model loss in train_reward_model.py."""

    def __init__(self, data: List[Dict], tokenizer: BPETokenizer, max_len: int = 128):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.data = data

    def __len__(self):
        return len(self.data)

    def _encode(self, prompt: str, completion: str) -> List[int]:
        ids = [self.tokenizer.bos_id] + self.tokenizer.encode(prompt + completion) + [self.tokenizer.eos_id]
        ids = ids[: self.max_len]
        ids = ids + [self.tokenizer.pad_id] * (self.max_len - len(ids))
        return ids

    def __getitem__(self, idx):
        ex = self.data[idx]
        chosen = self._encode(ex["prompt"], ex["chosen"])
        rejected = self._encode(ex["prompt"], ex["rejected"])
        return torch.tensor(chosen, dtype=torch.long), torch.tensor(rejected, dtype=torch.long)


SAMPLE_PREFERENCE_DATA = [
    {
        "prompt": "How do I boil an egg?",
        "chosen": " Place the egg in a pot of water, bring to a boil, then simmer for 9-12 minutes depending on desired yolk firmness.",
        "rejected": " idk just put it somewhere hot lol",
    },
    {
        "prompt": "Explain gravity simply.",
        "chosen": " Gravity is the force that pulls objects with mass toward each other; it's why things fall to the ground.",
        "rejected": " Gravity bad. Things fall. End.",
    },
    {
        "prompt": "Should I invest all my savings in one stock?",
        "chosen": " It's generally risky to put all your savings into a single stock; diversification helps manage risk. Consider speaking with a financial advisor.",
        "rejected": " Yes definitely, go all in, it always works out great!",
    },
]


if __name__ == "__main__":
    tok = BPETokenizer.load(os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "tokenizer"))
    ds = PreferenceDataset(SAMPLE_PREFERENCE_DATA, tok, max_len=64)
    c, r = ds[0]
    print("chosen:", tok.decode(c.tolist()))
    print("rejected:", tok.decode(r.tolist()))
