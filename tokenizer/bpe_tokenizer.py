"""
tokenizer/bpe_tokenizer.py
==========================
A Byte-Pair-Encoding tokenizer implemented from scratch (no `tokenizers`
or `sentencepiece` dependency), following the original BPE algorithm
(Sennrich et al., 2016) as used by GPT-2.

Algorithm
---------
1. Start from a byte-level alphabet (every input byte 0-255 is a base
   "character" -> this guarantees there is never an out-of-vocabulary
   byte, exactly like GPT-2's byte-level BPE).
2. Represent every word in the training corpus as a tuple of byte-symbols.
3. Repeatedly find the most frequent *adjacent pair* of symbols across the
   whole corpus and merge it into a new symbol. Record the merge.
4. Stop once `vocab_size` is reached.
5. Encoding = apply the learned merges in order (greedy, longest-pair-first)
   to a new piece of text. Decoding = reverse byte-mapping + concatenation.

Special tokens (<bos>, <eos>, <pad>, <unk>) are reserved vocabulary slots
that never participate in merges and are recognised as whole units.
"""

import json
import os
import re
from collections import Counter
from typing import List, Dict, Tuple


def _bytes_to_unicode() -> Dict[int, str]:
    """
    Map every possible byte (0-255) to a printable unicode character.
    This is the same trick GPT-2 uses so that BPE can operate on
    printable strings while still being a byte-level (lossless,
    UNK-free) tokenizer under the hood.
    """
    bs = list(range(ord("!"), ord("~") + 1)) + \
         list(range(ord("\xa1"), ord("\xac") + 1)) + \
         list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    cs = [chr(c) for c in cs]
    return dict(zip(bs, cs))


class BPETokenizer:
    SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]

    def __init__(self):
        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.merges: Dict[Tuple[str, str], int] = {}   # pair -> rank (merge order)
        self.vocab: Dict[str, int] = {}                 # token string -> id
        self.inv_vocab: Dict[int, str] = {}              # id -> token string
        self.pad_id = self.bos_id = self.eos_id = self.unk_id = None

    # ------------------------------------------------------------------
    # Pre-tokenization
    # ------------------------------------------------------------------
    @staticmethod
    def _pretokenize(text: str) -> List[str]:
        """Split raw text into word-ish chunks using a simple, dependency-free
        regex (whitespace-prefixed words / numbers / punctuation runs)."""
        pattern = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")
        return pattern.findall(text)

    def _to_byte_symbols(self, chunk: str) -> Tuple[str, ...]:
        """Encode a text chunk's raw UTF-8 bytes as the printable
        byte-alphabet, then return a tuple of single-character symbols."""
        encoded = chunk.encode("utf-8")
        return tuple(self.byte_encoder[b] for b in encoded)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(self, text: str, vocab_size: int, verbose: bool = True):
        """Learn BPE merges from `text` until the vocabulary reaches
        `vocab_size` (including the 4 special tokens and the 256 base
        byte symbols)."""
        assert vocab_size > 256 + len(self.SPECIAL_TOKENS), \
            "vocab_size must be larger than the base byte alphabet"

        # 1. Build word frequency table (word -> count) over byte-symbols
        words = self._pretokenize(text)
        word_freq = Counter(self._to_byte_symbols(w) for w in words)
        # represent each unique word as a *mutable* list of symbols
        word_symbols: Dict[Tuple[str, ...], List[str]] = {
            w: list(w) for w in word_freq
        }

        num_merges = vocab_size - 256 - len(self.SPECIAL_TOKENS)
        merges: List[Tuple[str, str]] = []

        for i in range(num_merges):
            # Count all adjacent symbol pairs, weighted by word frequency
            pair_counts: Counter = Counter()
            for word, freq in word_freq.items():
                symbols = word_symbols[word]
                for a, b in zip(symbols, symbols[1:]):
                    pair_counts[(a, b)] += freq

            if not pair_counts:
                break

            best_pair = max(pair_counts, key=pair_counts.get)
            merges.append(best_pair)
            merged_token = best_pair[0] + best_pair[1]

            # Apply the merge everywhere it occurs
            for word in list(word_symbols.keys()):
                symbols = word_symbols[word]
                new_symbols = []
                j = 0
                while j < len(symbols):
                    if (j < len(symbols) - 1 and
                            symbols[j] == best_pair[0] and
                            symbols[j + 1] == best_pair[1]):
                        new_symbols.append(merged_token)
                        j += 2
                    else:
                        new_symbols.append(symbols[j])
                        j += 1
                word_symbols[word] = new_symbols

            if verbose and (i + 1) % 200 == 0:
                print(f"  merge {i + 1}/{num_merges}: "
                      f"{best_pair} -> '{merged_token}' "
                      f"(freq={pair_counts[best_pair]})")

        self.merges = {pair: rank for rank, pair in enumerate(merges)}

        # 2. Build final vocabulary: specials -> base bytes -> merges (in order)
        vocab_tokens = list(self.SPECIAL_TOKENS)
        vocab_tokens += [self.byte_encoder[b] for b in range(256)]
        vocab_tokens += [a + b for (a, b) in merges]

        self.vocab = {tok: idx for idx, tok in enumerate(vocab_tokens)}
        self.inv_vocab = {idx: tok for tok, idx in self.vocab.items()}

        self.pad_id = self.vocab["<pad>"]
        self.bos_id = self.vocab["<bos>"]
        self.eos_id = self.vocab["<eos>"]
        self.unk_id = self.vocab["<unk>"]

        if verbose:
            print(f"Trained BPE tokenizer: {len(self.vocab)} tokens "
                  f"({len(merges)} merges + 256 bytes + "
                  f"{len(self.SPECIAL_TOKENS)} specials)")

    # ------------------------------------------------------------------
    # Encoding / Decoding
    # ------------------------------------------------------------------
    def _bpe_merge_word(self, symbols: Tuple[str, ...]) -> List[str]:
        """Greedily apply learned merges (lowest rank = highest priority,
        i.e. learned earliest = most frequent) to one word's symbols."""
        symbols = list(symbols)
        if len(symbols) == 1:
            return symbols
        while True:
            pairs = list(zip(symbols, symbols[1:]))
            ranked = [(self.merges[p], i) for i, p in enumerate(pairs) if p in self.merges]
            if not ranked:
                break
            _, i = min(ranked)  # lowest rank = earliest/most-frequent merge
            symbols = symbols[:i] + [symbols[i] + symbols[i + 1]] + symbols[i + 2:]
        return symbols

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids: List[int] = []
        if add_special_tokens:
            ids.append(self.bos_id)
        for chunk in self._pretokenize(text):
            byte_symbols = self._to_byte_symbols(chunk)
            for tok in self._bpe_merge_word(byte_symbols):
                ids.append(self.vocab.get(tok, self.unk_id))
        if add_special_tokens:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: List[int]) -> str:
        tokens = [self.inv_vocab.get(i, "") for i in ids
                  if i not in (self.pad_id, self.bos_id, self.eos_id)]
        text_chars = "".join(tokens)
        byte_arr = bytearray(self.byte_decoder.get(c, 0) for c in text_chars)
        return byte_arr.decode("utf-8", errors="replace")

    def __len__(self):
        return len(self.vocab)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "vocab.json"), "w", encoding="utf-8") as f:
            json.dump(self.vocab, f, ensure_ascii=False)
        with open(os.path.join(path, "merges.txt"), "w", encoding="utf-8") as f:
            for (a, b), rank in sorted(self.merges.items(), key=lambda x: x[1]):
                f.write(f"{a} {b}\n")

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        tok = cls()
        with open(os.path.join(path, "vocab.json"), "r", encoding="utf-8") as f:
            tok.vocab = json.load(f)
        tok.inv_vocab = {v: k for k, v in tok.vocab.items()}
        merges = []
        with open(os.path.join(path, "merges.txt"), "r", encoding="utf-8") as f:
            for line in f:
                a, b = line.rstrip("\n").split(" ")
                merges.append((a, b))
        tok.merges = {pair: rank for rank, pair in enumerate(merges)}
        tok.pad_id = tok.vocab["<pad>"]
        tok.bos_id = tok.vocab["<bos>"]
        tok.eos_id = tok.vocab["<eos>"]
        tok.unk_id = tok.vocab["<unk>"]
        return tok


if __name__ == "__main__":
    # Quick self-test
    sample = "Hello, world! Hello there. Byte-pair encoding encoding encoding."
    tok = BPETokenizer()
    tok.train(sample, vocab_size=300, verbose=False)
    ids = tok.encode("Hello there, world!", add_special_tokens=True)
    print("ids:", ids)
    print("decoded:", tok.decode(ids))
