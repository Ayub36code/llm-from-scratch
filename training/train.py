"""
training/train.py
==================
Full pretraining pipeline for the next-token-prediction objective.

Implements, end to end:
  - AdamW optimizer with decoupled weight decay (Loshchilov & Hutter,
    2019) -- decay is applied directly to weights instead of through the
    gradient, which (unlike vanilla Adam+L2) doesn't get rescaled by
    Adam's adaptive learning rate, giving more predictable regularization.
    We exclude biases/LayerNorm gains from weight decay (standard
    practice -- decaying those hurts more than it helps).
  - Learning-rate schedule: linear warmup -> cosine decay to a floor,
    the standard GPT-2/GPT-3 schedule. Warmup avoids large, destabilizing
    updates while Adam's second-moment estimate is still inaccurate early
    in training; cosine decay anneals smoothly toward convergence.
  - Gradient clipping (global norm) to guard against rare loss spikes /
    exploding gradients.
  - Mixed precision (torch.amp.autocast + GradScaler) -- runs the forward/
    backward pass in fp16/bf16 for ~2x throughput and lower memory on
    GPUs supporting it, while keeping a master fp32 copy of weights for
    numerically stable optimizer updates.
  - Gradient accumulation, so an effective large batch size can be
    simulated even on a single small GPU.
  - Checkpoint save/load (model + optimizer + scheduler + step) so
    training can resume exactly.
  - Distributed Data Parallel (DDP) support: when launched with
    `torchrun --nproc_per_node=N training/train.py`, each process gets a
    full model replica on its own GPU; gradients are averaged across
    processes after backward() so the effect is identical to training on
    one giant batch = N * local batch_size.
"""

import argparse
import math
import os
import sys
import time

import torch
import torch.nn as nn

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.config import GPTConfig
from model.gpt_model import GPTModel
from training.dataset import random_batch


# ----------------------------------------------------------------------
# Distributed setup helpers
# ----------------------------------------------------------------------
def setup_ddp():
    """If launched via torchrun, initialize the default process group and
    return (rank, local_rank, world_size, device). Otherwise returns a
    single-process, non-distributed configuration."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        import torch.distributed as dist
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return rank, local_rank, world_size, device, True
    return 0, 0, 1, ("cuda" if torch.cuda.is_available() else "cpu"), False


def configure_optimizer(model: nn.Module, weight_decay: float, lr: float, betas=(0.9, 0.95)):
    """Split params into 'decay' (matrices: Linear/Embedding weights) and
    'no_decay' (biases, LayerNorm gains, anything 1-dimensional)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=betas)


def lr_schedule(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr_ratio: float = 0.1):
    """Linear warmup -> cosine decay to `min_lr_ratio * max_lr`."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step > max_steps:
        return max_lr * min_lr_ratio
    decay_ratio = (step - warmup_steps) / max(1, (max_steps - warmup_steps))
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return max_lr * min_lr_ratio + coeff * (max_lr - max_lr * min_lr_ratio)


@torch.no_grad()
def estimate_loss(model, bin_cache, val_bin, block_size, batch_size, device, eval_iters=20):
    """Average loss (and perplexity = exp(loss)) over `eval_iters` random
    batches from the validation set. Model is put in eval() mode so
    dropout is disabled."""
    model.eval()
    losses = []
    for _ in range(eval_iters):
        x, y = random_batch(bin_cache, val_bin, block_size, batch_size, device)
        _, loss, _ = model(x, targets=y)
        losses.append(loss.item())
    model.train()
    mean_loss = sum(losses) / len(losses)
    perplexity = math.exp(mean_loss)
    return mean_loss, perplexity


def save_checkpoint(path, model, optimizer, step, config, extra=None):
    raw_model = model.module if hasattr(model, "module") else model  # unwrap DDP
    ckpt = {
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": step,
        "config": config.__dict__,
    }
    if extra:
        ckpt.update(extra)
    torch.save(ckpt, path)


def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location)
    raw_model = model.module if hasattr(model, "module") else model
    raw_model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt.get("step", 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_bin", default="data/train.bin")
    ap.add_argument("--val_bin", default="data/val.bin")
    ap.add_argument("--vocab_size", type=int, default=2000)
    ap.add_argument("--block_size", type=int, default=128)
    ap.add_argument("--n_layer", type=int, default=6)
    ap.add_argument("--n_head", type=int, default=6)
    ap.add_argument("--n_embd", type=int, default=192)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--grad_accum_steps", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=400)
    ap.add_argument("--warmup_steps", type=int, default=40)
    ap.add_argument("--max_lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--eval_interval", type=int, default=100)
    ap.add_argument("--log_interval", type=int, default=20)
    ap.add_argument("--out_dir", default="checkpoints")
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    rank, local_rank, world_size, device, is_ddp = setup_ddp()
    is_master = rank == 0

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    torch.manual_seed(1337 + rank)

    config = GPTConfig(
        vocab_size=args.vocab_size, block_size=args.block_size,
        n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPTModel(config).to(device)

    if is_ddp:
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank] if torch.cuda.is_available() else None
        )

    optimizer = configure_optimizer(model, args.weight_decay, args.max_lr)

    # Mixed precision: bf16 preferred when available (no loss-scaling
    # needed, wider dynamic range than fp16); GradScaler only required
    # for fp16 on older GPUs.
    use_cuda = torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = args.amp and use_cuda
    scaler = torch.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))

    start_step = 0
    if args.resume and os.path.exists(args.resume):
        start_step = load_checkpoint(args.resume, model, optimizer, map_location=device)
        if is_master:
            print(f"Resumed from {args.resume} at step {start_step}")

    bin_cache = {}
    train_bin = os.path.join(root, args.train_bin)
    val_bin = os.path.join(root, args.val_bin)
    os.makedirs(os.path.join(root, args.out_dir), exist_ok=True)

    t0 = time.time()
    for step in range(start_step, args.max_steps):
        lr = lr_schedule(step, args.warmup_steps, args.max_steps, args.max_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for micro in range(args.grad_accum_steps):
            x, y = random_batch(bin_cache, train_bin, args.block_size, args.batch_size, device)
            with torch.amp.autocast(device_type="cuda" if use_cuda else "cpu",
                                     dtype=amp_dtype, enabled=use_amp):
                _, loss, _ = model(x, targets=y)
                loss = loss / args.grad_accum_steps
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            accum_loss += loss.item()

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        if is_master and step % args.log_interval == 0:
            dt = time.time() - t0
            print(f"step {step:5d} | loss {accum_loss:.4f} | lr {lr:.2e} | "
                  f"{dt / max(1, step - start_step + 1):.3f}s/it")

        if is_master and (step % args.eval_interval == 0 or step == args.max_steps - 1) and step > 0:
            val_loss, ppl = estimate_loss(model, bin_cache, val_bin, args.block_size,
                                           args.batch_size, device)
            print(f"  [eval] step {step} | val_loss {val_loss:.4f} | perplexity {ppl:.2f}")
            ckpt_path = os.path.join(root, args.out_dir, f"ckpt_step{step}.pt")
            save_checkpoint(ckpt_path, model, optimizer, step, config, extra={"val_loss": val_loss})
            latest_path = os.path.join(root, args.out_dir, "latest.pt")
            save_checkpoint(latest_path, model, optimizer, step, config, extra={"val_loss": val_loss})
            print(f"  checkpoint saved -> {ckpt_path}")

    if is_ddp:
        import torch.distributed as dist
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
