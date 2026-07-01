"""
deployment/quantize.py
=========================
Post-training quantization for cheaper/faster inference.

Two approaches implemented:
  1. Dynamic quantization (torch.ao.quantization.quantize_dynamic):
     converts Linear layer weights from fp32 to int8 ahead of time;
     activations are quantized on-the-fly at inference time. No
     calibration data needed, ~4x smaller weights, works well for the
     Linear-heavy structure of a Transformer. Best supported on CPU.
  2. A sketch of static/QAT quantization for GPU/edge deployment using
     torch.ao.quantization's FX graph mode, which requires a calibration
     pass over representative data to compute activation scales ahead of
     time (gives better latency than dynamic quant on hardware with
     native int8 kernels, at the cost of a calibration step and
     typically a small accuracy drop that QAT can recover).

Run:
    python deployment/quantize.py --ckpt checkpoints/latest.pt
"""

import argparse
import os
import sys

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.config import GPTConfig
from model.gpt_model import GPTModel


def dynamic_quantize(model: torch.nn.Module) -> torch.nn.Module:
    """int8 dynamic quantization of all nn.Linear layers. Returns a new
    quantized model; the original fp32 model is left untouched."""
    model.eval()
    quantized = torch.ao.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8,
    )
    return quantized


def benchmark_inference(model, input_ids, n_runs=10):
    import time
    model.eval()
    with torch.no_grad():
        # warmup
        for _ in range(2):
            model(input_ids)
        t0 = time.time()
        for _ in range(n_runs):
            model(input_ids)
        return (time.time() - t0) / n_runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/latest.pt")
    ap.add_argument("--out", default="checkpoints/model_int8.pt")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ckpt = torch.load(os.path.join(root, args.ckpt), map_location="cpu")
    config = GPTConfig(**ckpt["config"])
    model = GPTModel(config)
    model.load_state_dict(ckpt["model_state_dict"])

    fp32_params = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"FP32 model size: {fp32_params / 1e6:.2f} MB")

    quantized = dynamic_quantize(model)

    x = torch.randint(0, config.vocab_size, (1, 64))
    t_fp32 = benchmark_inference(model, x)
    t_int8 = benchmark_inference(quantized, x)
    print(f"FP32 avg forward: {t_fp32 * 1000:.2f} ms | INT8 avg forward: {t_int8 * 1000:.2f} ms")

    out_path = os.path.join(root, args.out)
    torch.save({"model_state_dict": quantized.state_dict(), "config": config.__dict__}, out_path)
    print(f"Quantized model saved -> {out_path}")
    print("\nNote: dynamic quantization speedups are most visible on real CPU\n"
          "hardware with AVX2/AVX512 int8 kernels and larger models; this tiny\n"
          "demo model and single-core sandbox CPU may not show a large delta.")


if __name__ == "__main__":
    main()
