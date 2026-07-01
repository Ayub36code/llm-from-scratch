"""
deployment/serve.py
======================
FastAPI inference server.

Endpoints
---------
POST /generate            - full (non-streaming) generation, returns JSON
POST /generate/stream      - Server-Sent-Events token-by-token streaming
GET  /health               - liveness/readiness probe

Pipeline per request: safety preflight (safety/content_filter.py) ->
tokenize -> generate (inference/generate.py, with KV-cache) -> output
moderation -> detokenize -> respond.

Run:
    uvicorn deployment.serve:app --host 0.0.0.0 --port 8000
"""

import os
import sys
import time

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.config import GPTConfig
from model.gpt_model import GPTModel
from tokenizer.bpe_tokenizer import BPETokenizer
from inference.generate import GenerationConfig, generate, generate_stream
from safety.content_filter import safety_preflight, moderate_output

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_PATH = os.environ.get("MODEL_CKPT", os.path.join(ROOT, "checkpoints", "latest.pt"))
TOKENIZER_DIR = os.environ.get("TOKENIZER_DIR", os.path.join(ROOT, "data", "tokenizer"))

app = FastAPI(title="GPT-from-scratch Inference API")

_model = None
_tokenizer = None


def load_model():
    global _model, _tokenizer
    _tokenizer = BPETokenizer.load(TOKENIZER_DIR)
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    config = GPTConfig(**ckpt["config"])
    model = GPTModel(config).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    _model = model
    return _model, _tokenizer


@app.on_event("startup")
def startup_event():
    load_model()
    print(f"Model loaded on {DEVICE} from {CKPT_PATH}")


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 64
    temperature: float = 0.8
    top_k: int = 50
    top_p: float = 0.95
    do_sample: bool = True
    repetition_penalty: float = 1.1


class GenerateResponse(BaseModel):
    completion: str
    full_text: str
    latency_ms: float
    moderation_flagged: bool


@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE, "model_loaded": _model is not None}


@app.post("/generate", response_model=GenerateResponse)
def generate_endpoint(req: GenerateRequest):
    if _model is None:
        raise HTTPException(503, "Model not loaded")

    pre = safety_preflight(req.prompt)
    if pre.flagged:
        raise HTTPException(400, f"Request blocked by safety filter: {pre.categories}")

    t0 = time.time()
    prompt_ids = torch.tensor([_tokenizer.encode(req.prompt, add_special_tokens=False)], device=DEVICE)
    gen_cfg = GenerationConfig(
        max_new_tokens=req.max_new_tokens, temperature=req.temperature,
        top_k=req.top_k, top_p=req.top_p, do_sample=req.do_sample,
        repetition_penalty=req.repetition_penalty, eos_token_id=_tokenizer.eos_id,
    )
    out_ids = generate(_model, prompt_ids, gen_cfg)
    full_text = _tokenizer.decode(out_ids[0].tolist())
    completion = full_text[len(req.prompt):]

    post = moderate_output(completion)
    latency_ms = (time.time() - t0) * 1000

    return GenerateResponse(
        completion=completion if not post.flagged else "[redacted by output moderation]",
        full_text=full_text,
        latency_ms=latency_ms,
        moderation_flagged=post.flagged,
    )


@app.post("/generate/stream")
def generate_stream_endpoint(req: GenerateRequest):
    if _model is None:
        raise HTTPException(503, "Model not loaded")
    pre = safety_preflight(req.prompt)
    if pre.flagged:
        raise HTTPException(400, f"Request blocked by safety filter: {pre.categories}")

    prompt_ids = torch.tensor([_tokenizer.encode(req.prompt, add_special_tokens=False)], device=DEVICE)
    gen_cfg = GenerationConfig(
        max_new_tokens=req.max_new_tokens, temperature=req.temperature,
        top_k=req.top_k, top_p=req.top_p, do_sample=req.do_sample,
        repetition_penalty=req.repetition_penalty, eos_token_id=_tokenizer.eos_id,
    )

    def event_stream():
        for token_id in generate_stream(_model, prompt_ids, gen_cfg):
            piece = _tokenizer.decode([token_id])
            yield f"data: {piece}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
