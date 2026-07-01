"""
finetuning/sft_train.py
========================
Supervised fine-tuning (instruction tuning) training script.

Loads a pretrained checkpoint (from training/train.py), optionally wraps
it with LoRA adapters for parameter-efficient fine-tuning, and trains on
loss-masked conversation data (finetuning/sft_dataset.py) using the same
AdamW + cosine schedule + grad clipping machinery as pretraining.

Usage:
    python finetuning/sft_train.py --base_ckpt checkpoints/latest.pt --use_lora
"""
import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.config import GPTConfig
from model.gpt_model import GPTModel
from tokenizer.bpe_tokenizer import BPETokenizer
from finetuning.sft_dataset import SFTDataset, SAMPLE_SFT_DATA
from finetuning.lora import apply_lora_to_model, mark_only_lora_as_trainable, count_trainable_parameters
from training.train import configure_optimizer, lr_schedule


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_ckpt", default="checkpoints/latest.pt")
    ap.add_argument("--tokenizer_dir", default="data/tokenizer")
    ap.add_argument("--use_lora", action="store_true")
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out_path", default="checkpoints/sft_model.pt")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = BPETokenizer.load(os.path.join(root, args.tokenizer_dir))

    ckpt = torch.load(os.path.join(root, args.base_ckpt), map_location=device)
    config = GPTConfig(**ckpt["config"])
    model = GPTModel(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    print("Loaded pretrained base model.")

    if args.use_lora:
        apply_lora_to_model(model, r=args.lora_r, alpha=args.lora_alpha)
        mark_only_lora_as_trainable(model)
        trainable, total = count_trainable_parameters(model)
        print(f"LoRA applied: {trainable}/{total} trainable ({100 * trainable / total:.2f}%)")

    ds = SFTDataset(SAMPLE_SFT_DATA, tok, max_len=args.max_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    optimizer = configure_optimizer(model, weight_decay=0.0, lr=args.lr)
    model.train()

    step = 0
    total_steps = args.epochs * len(loader)
    for epoch in range(args.epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            lr = lr_schedule(step, warmup_steps=max(1, total_steps // 10),
                              max_steps=total_steps, max_lr=args.lr)
            for g in optimizer.param_groups:
                g["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            # Don't pass `targets=` to the model here: its internal loss uses
            # ignore_index=pad_token_id, but SFTDataset's labels use -100
            # (PyTorch's conventional ignore index) to mask BOTH padding and
            # non-assistant spans. So we get raw logits and compute the
            # loss ourselves with the correct ignore_index.
            logits, _, _ = model(x)
            import torch.nn.functional as F
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if step % 5 == 0:
                print(f"epoch {epoch} step {step}/{total_steps} | loss {loss.item():.4f} | lr {lr:.2e}")
            step += 1

    out_path = os.path.join(root, args.out_path)
    torch.save({"model_state_dict": model.state_dict(), "config": config.__dict__,
                "lora": args.use_lora}, out_path)
    print(f"Saved fine-tuned model -> {out_path}")


if __name__ == "__main__":
    main()
