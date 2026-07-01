"""
deployment/export_onnx.py
============================
Exports the trained GPT model to ONNX format for cross-framework
deployment (ONNX Runtime, TensorRT, mobile/edge runtimes, etc.).

Why ONNX: it captures the model as a static computation graph (operators
+ weights) independent of PyTorch, so it can be loaded by inference
runtimes written in C++/Rust/etc. without a Python/PyTorch dependency,
and serves as the standard interchange format before further backend-
specific compilation (e.g. TensorRT, OpenVINO, CoreML).

We export the single-step forward pass (one token in, logits out, no KV
cache in the graph) for simplicity. Production export for fast
autoregressive decoding typically exports two graphs: a "prefill" graph
(full prompt -> logits + initial KV cache) and a "decode" graph (one new
token + KV cache -> logits + updated KV cache), so the runtime can reuse
cached attention keys/values exactly like inference/generate.py does in
PyTorch -- this avoids the quadratic recomputation cost ONNX's default
static graph would otherwise force.

Run:
    python deployment/export_onnx.py --ckpt checkpoints/latest.pt
"""

import argparse
import os
import sys

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.config import GPTConfig
from model.gpt_model import GPTModel


class ONNXExportWrapper(torch.nn.Module):
    """Thin wrapper so the exported graph's only input/output are plain
    tensors (no Python-side loss/None handling, which ONNX can't trace)."""

    def __init__(self, model: GPTModel):
        super().__init__()
        self.model = model

    def forward(self, idx):
        logits, _, _ = self.model(idx, targets=None, use_cache=False)
        return logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/latest.pt")
    ap.add_argument("--out", default="checkpoints/model.onnx")
    ap.add_argument("--seq_len", type=int, default=32)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ckpt = torch.load(os.path.join(root, args.ckpt), map_location="cpu")
    config = GPTConfig(**ckpt["config"])
    model = GPTModel(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    wrapper = ONNXExportWrapper(model)
    dummy_input = torch.randint(0, config.vocab_size, (1, args.seq_len))

    out_path = os.path.join(root, args.out)
    torch.onnx.export(
        wrapper,
        (dummy_input,),
        out_path,
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size", 1: "seq_len"},
        },
        opset_version=args.opset,
        dynamo=False,  # use the legacy TorchScript-based exporter: produces
                        # ops (e.g. Split with the older 'split' attribute
                        # instead of 'num_outputs') that are compatible with
                        # a wider range of ONNX Runtime / TensorRT versions
                        # than the newer torch.export-based dynamo exporter.
    )

    # IMPORTANT: torch.onnx.export's internal training-mode bookkeeping has
    # a known quirk where, after tracing, some submodules (particularly
    # ones reachable only through a tied/shared weight, like our lm_head
    # which shares its weight with the token embedding) are left in
    # `.train()` mode instead of being restored to `.eval()`. If you do
    # anything with `model`/`wrapper` in this same process AFTER exporting
    # (e.g. running a numerical sanity check, like below), you MUST
    # explicitly re-call `.eval()` -- otherwise dropout will silently be
    # active again and your "PyTorch vs ONNX" comparison will show large,
    # spurious differences that look like an export bug but are actually
    # just dropout noise in the PyTorch side.
    model.eval()
    print(f"Exported ONNX model -> {out_path}")

    # Sanity-check the export with ONNX Runtime if available
    try:
        import onnxruntime as ort
        import numpy as np
        sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"input_ids": dummy_input.numpy().astype(np.int64)})
        with torch.no_grad():
            torch_out = wrapper(dummy_input).numpy()
        max_diff = abs(ort_out[0] - torch_out).max()
        print(f"ONNX Runtime output max abs diff vs PyTorch: {max_diff:.6f}")
    except ImportError:
        print("onnxruntime not installed -- skipping numerical verification. "
              "Install with `pip install onnxruntime` to verify.")


if __name__ == "__main__":
    main()
