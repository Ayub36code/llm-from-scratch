"""
data/prepare_data.py
====================
End-to-end data pipeline:
  1. Load raw text corpus.
  2. Basic cleaning (normalize whitespace/encoding artifacts).
  3. Train/validation/test split (90/5/5 by default, contiguous blocks to
     avoid leaking adjacent context across the split boundary).
  4. Train a from-scratch BPE tokenizer on the TRAIN split only (this is
     important: fitting the tokenizer on val/test would leak information).
  5. Encode all three splits to token ids and persist them as flat
     uint16 binary files for fast memory-mapped loading during training.

Run:
    python data/prepare_data.py --vocab_size 2000
"""

import argparse
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tokenizer.bpe_tokenizer import BPETokenizer


def clean_text(text: str) -> str:
    """Minimal, dependency-free cleaning: normalize newlines, strip a BOM,
    collapse >2 consecutive blank lines. Real production pipelines would
    add language detection, dedup (e.g. MinHash), PII scrubbing, etc. —
    see docs/ARCHITECTURE.md for what a production-scale pipeline adds."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.lstrip("\ufeff")
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text.strip() + "\n"


def split_corpus(text: str, train_frac=0.90, val_frac=0.05):
    n = len(text)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train_text = text[:n_train]
    val_text = text[n_train:n_train + n_val]
    test_text = text[n_train + n_val:]
    return train_text, val_text, test_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/raw_corpus.txt")
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--tokenizer_dir", default="data/tokenizer")
    ap.add_argument("--vocab_size", type=int, default=2000)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    in_path = os.path.join(root, args.input)
    with open(in_path, "r", encoding="utf-8") as f:
        raw = f.read()

    text = clean_text(raw)
    print(f"Corpus length: {len(text):,} characters")

    train_text, val_text, test_text = split_corpus(text)
    print(f"Split -> train={len(train_text):,} chars, "
          f"val={len(val_text):,} chars, test={len(test_text):,} chars")

    # Train tokenizer on TRAIN split only
    tok = BPETokenizer()
    print("Training BPE tokenizer...")
    tok.train(train_text, vocab_size=args.vocab_size)
    tok_dir = os.path.join(root, args.tokenizer_dir)
    tok.save(tok_dir)
    print(f"Tokenizer saved to {tok_dir}")

    # Encode each split and write as uint16 binary (vocab_size < 65536)
    out_dir = os.path.join(root, args.out_dir)
    for name, split_text in [("train", train_text), ("val", val_text), ("test", test_text)]:
        ids = tok.encode(split_text, add_special_tokens=False)
        arr = np.array(ids, dtype=np.uint16)
        out_path = os.path.join(out_dir, f"{name}.bin")
        arr.tofile(out_path)
        print(f"  {name}: {len(ids):,} tokens -> {out_path}")

    print("Done. Vocab size:", len(tok))


if __name__ == "__main__":
    main()
