"""
rlhf/train_reward_model.py
=============================
Trains the reward model on pairwise human-preference data using the
Bradley-Terry pairwise loss defined in reward_model.py.

Usage:
    python rlhf/train_reward_model.py --base_ckpt checkpoints/latest.pt
"""
import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.config import GPTConfig
from tokenizer.bpe_tokenizer import BPETokenizer
from rlhf.preference_dataset import PreferenceDataset, SAMPLE_PREFERENCE_DATA
from rlhf.reward_model import RewardModel, pairwise_reward_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_ckpt", default="checkpoints/latest.pt")
    ap.add_argument("--tokenizer_dir", default="data/tokenizer")
    ap.add_argument("--max_len", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--out_path", default="checkpoints/reward_model.pt")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = BPETokenizer.load(os.path.join(root, args.tokenizer_dir))
    ckpt = torch.load(os.path.join(root, args.base_ckpt), map_location=device)
    config = GPTConfig(**ckpt["config"])

    reward_model = RewardModel(config, pretrained_state_dict=ckpt["model_state_dict"]).to(device)

    ds = PreferenceDataset(SAMPLE_PREFERENCE_DATA, tok, max_len=args.max_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(reward_model.parameters(), lr=args.lr)

    reward_model.train()
    for epoch in range(args.epochs):
        for chosen, rejected in loader:
            chosen, rejected = chosen.to(device), rejected.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, acc, r_c, r_r = pairwise_reward_loss(reward_model, chosen, rejected)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reward_model.parameters(), 1.0)
            optimizer.step()
        print(f"epoch {epoch}: loss={loss.item():.4f} acc={acc.item():.2f} "
              f"r_chosen={r_c:.3f} r_rejected={r_r:.3f}")

    out_path = os.path.join(root, args.out_path)
    torch.save({"model_state_dict": reward_model.state_dict(), "config": config.__dict__}, out_path)
    print(f"Saved reward model -> {out_path}")


if __name__ == "__main__":
    main()
