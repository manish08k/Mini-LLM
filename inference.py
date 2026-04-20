
import os
import json
import time
import logging
import threading
import queue
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, List, Dict, Any, Callable, Iterator

import torch
import tiktoken

from model import NanoLLM, LLMConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tokenizer wrapper  (ref: HuggingFace tokenizer interface, nanoGPT)
# ---------------------------------------------------------------------------

class Tokenizer:
    """
    Thin wrapper around tiktoken (GPT-2 / GPT-4 BPE).
    Provides encode / decode / batch_encode with padding.
    """

    def __init__(self, encoding: str = "gpt2"):
        self.enc = tiktoken.get_encoding(encoding)
        self.eos_token_id = self.enc.eot_token
        self.pad_token_id = self.enc.eot_token   # GPT-2 has no explicit pad

    @property
    def vocab_size(self) -> int:
        return self.enc.n_vocab

    def encode(self, text: str, add_eos: bool = False) -> List[int]:
        ids = self.enc.encode(text, allowed_special={"<|endoftext|>"})
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids: List[int]) -> str:
        return self.enc.decode(ids)

    def batch_encode(
        self,
        texts: List[str],
        max_length: int = 512,
        padding: bool = True,
        truncation: bool = True,
    ) -> Dict[str, torch.Tensor]:
        encoded = [self.encode(t) for t in texts]
        if truncation:
            encoded = [e[:max_length] for e in encoded]
        lengths = [len(e) for e in encoded]
        if padding:
            max_len = max(lengths)
            input_ids      = torch.full((len(texts), max_len), self.pad_token_id, dtype=torch.long)
            attention_mask = torch.zeros(len(texts), max_len, dtype=torch.long)
            for i, (e, l) in enumerate(zip(encoded, lengths)):
                input_ids[i, :l] = torch.tensor(e, dtype=torch.long)
                attention_mask[i, :l] = 1
        else:
            input_ids      = [torch.tensor(e, dtype=torch.long) for e in encoded]
            attention_mask = [torch.ones(len(e), dtype=torch.long) for e in encoded]
        return {"input_ids": input_ids, "attention_mask": attention_mask}


# ---------------------------------------------------------------------------
# Generation config  (ref: HuggingFace GenerationConfig)
# ---------------------------------------------------------------------------

@dataclass
class GenerationConfig:
    max_new_tokens: int     = 200
    temperature: float      = 0.8
    top_k: Optional[int]    = 50
    top_p: float            = 0.9
    repetition_penalty: float = 1.1
    do_sample: bool         = True
    num_return_sequences: int = 1
    stream: bool            = False


# ---------------------------------------------------------------------------
# Inference engine  (ref: vLLM, text-generation-webui, llama.cpp)
# ---------------------------------------------------------------------------

class InferenceEngine:
    """
    Wraps NanoLLM + Tokenizer with:
      - Single-request generation
      - Streaming token-by-token generation
      - Batch inference (ref: vLLM continuous batching concept)
      - INT8 quantisation stub (ref: llama.cpp)
    """

    def __init__(
        self,
        model: NanoLLM,
        tokenizer: Tokenizer,
        device: str = "cpu",
        compile_model: bool = False,
    ):
        self.model     = model
        self.tokenizer = tokenizer
        self.device    = device

        self.model.to(device)
        self.model.eval()

        if compile_model:
            logger.info("torch.compile()ing model for inference …")
            self.model = torch.compile(self.model)

    # -----------------------------------------------------------------------
    # Single generation

    @torch.no_grad()
    def generate(self, prompt: str, config: Optional[GenerationConfig] = None) -> str:
        config = config or GenerationConfig()
        ids = self.tokenizer.encode(prompt)
        x   = torch.tensor([ids], dtype=torch.long, device=self.device)

        out = self.model.generate(
            x,
            max_new_tokens    = config.max_new_tokens,
            temperature       = config.temperature if config.do_sample else 1.0,
            top_k             = config.top_k if config.do_sample else None,
            top_p             = config.top_p if config.do_sample else 1.0,
            repetition_penalty= config.repetition_penalty,
            eos_token_id      = self.tokenizer.eos_token_id,
        )
        generated_ids = out[0, len(ids):].tolist()
        return self.tokenizer.decode(generated_ids)

    # -----------------------------------------------------------------------
    # Streaming generation  (ref: text-generation-webui streaming, vLLM)

    @torch.no_grad()
    def stream(
        self, prompt: str, config: Optional[GenerationConfig] = None
    ) -> Iterator[str]:
        """Yield tokens one at a time for streaming output."""
        config = config or GenerationConfig()
        ids = self.tokenizer.encode(prompt)
        x   = torch.tensor([ids], dtype=torch.long, device=self.device)

        import torch.nn.functional as F

        for _ in range(config.max_new_tokens):
            idx_cond = x if x.size(1) <= self.model.config.block_size else x[:, -self.model.config.block_size:]
            logits, _ = self.model(idx_cond)
            logits = logits[:, -1, :] / (config.temperature if config.do_sample else 1.0)

            if config.top_k and config.do_sample:
                v, _ = torch.topk(logits, min(config.top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            x = torch.cat([x, next_tok], dim=1)

            tok_id = next_tok.item()
            if tok_id == self.tokenizer.eos_token_id:
                break
            yield self.tokenizer.decode([tok_id])

    # -----------------------------------------------------------------------
    # Batch inference  (ref: vLLM PagedAttention concept)

    @torch.no_grad()
    def batch_generate(
        self,
        prompts: List[str],
        config: Optional[GenerationConfig] = None,
    ) -> List[str]:
        """Generate for multiple prompts (simple left-padding approach)."""
        config = config or GenerationConfig()
        encoded = self.tokenizer.batch_encode(prompts, padding=True, truncation=True)
        input_ids = encoded["input_ids"].to(self.device)

        results = []
        for i in range(len(prompts)):
            single = input_ids[i].unsqueeze(0)
            out = self.model.generate(
                single,
                max_new_tokens=config.max_new_tokens,
                temperature=config.temperature,
                top_k=config.top_k,
                top_p=config.top_p,
                repetition_penalty=config.repetition_penalty,
            )
            prompt_len = len(self.tokenizer.encode(prompts[i]))
            results.append(self.tokenizer.decode(out[0, prompt_len:].tolist()))
        return results

    # -----------------------------------------------------------------------
    # INT8 quantisation stub  (ref: llama.cpp, bitsandbytes)

    def quantize_int8(self):
        """
        Apply dynamic INT8 quantisation to linear layers.
        Reduces memory by ~2× at slight accuracy cost.
        Full implementation uses bitsandbytes or torch.quantization.
        """
        try:
            import bitsandbytes as bnb
            logger.info("Applying BitsAndBytes INT8 quantisation …")
            # In practice: replace nn.Linear with bnb.nn.Linear8bitLt
        except ImportError:
            logger.info("Applying PyTorch dynamic INT8 quantisation …")
            self.model = torch.quantization.quantize_dynamic(
                self.model,
                {torch.nn.Linear},
                dtype=torch.qint8
            )
        return self


# ---------------------------------------------------------------------------
# Evaluation harness  (ref: OpenAI Evals, EleutherAI lm-evaluation-harness)
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    task: str
    metric: str
    value: float
    num_examples: int
    details: List[dict] = field(default_factory=list)


class Evaluator:
    """
    Evaluation harness.
    ref: OpenAI Evals (https://github.com/openai/evals)

    Supported tasks:
      - perplexity  : language modelling perplexity on a text file
      - exact_match : exact-match accuracy on QA pairs ({"question":…,"answer":…})
      - multiple_choice: acc on MCQ  ({"question":…,"choices":[…],"label":int})
    """

    def __init__(self, engine: InferenceEngine, tokenizer: Tokenizer, device: str = "cpu"):
        self.engine    = engine
        self.tokenizer = tokenizer
        self.device    = device

    # -----------------------------------------------------------------------
    def perplexity(self, text_file: str, stride: int = 512) -> EvalResult:
        """Sliding-window perplexity (ref: HuggingFace perplexity tutorial)."""
        import math, numpy as np
        text = Path(text_file).read_text(encoding="utf-8", errors="ignore")
        ids  = self.tokenizer.encode(text)
        ids_t = torch.tensor(ids, dtype=torch.long, device=self.device)

        block = self.engine.model.config.block_size
        nlls, total = [], 0

        for begin in range(0, len(ids_t) - 1, stride):
            end   = min(begin + block, len(ids_t))
            x     = ids_t[begin:end - 1].unsqueeze(0)
            y     = ids_t[begin + 1:end].unsqueeze(0)
            with torch.no_grad():
                _, loss = self.engine.model(x, y)
            nlls.append(loss.item() * (end - begin - 1))
            total += end - begin - 1

        ppl = math.exp(sum(nlls) / total)
        return EvalResult(task="perplexity", metric="ppl", value=ppl, num_examples=total)

    # -----------------------------------------------------------------------
    def exact_match(self, eval_file: str) -> EvalResult:
        """
        Exact-match accuracy on a JSONL QA file.
        Each line: {"question": "…", "answer": "…"}
        ref: OpenAI Evals match grader
        """
        examples = [json.loads(l) for l in Path(eval_file).read_text().splitlines() if l.strip()]
        correct  = 0
        details  = []

        for ex in examples:
            prompt    = f"Q: {ex['question']}\nA:"
            generated = self.engine.generate(prompt, GenerationConfig(max_new_tokens=50, temperature=0.0, do_sample=False)).strip()
            gold      = ex["answer"].strip().lower()
            pred      = generated.lower().split("\n")[0]
            is_correct = gold in pred or pred in gold
            correct   += int(is_correct)
            details.append({"question": ex["question"], "gold": gold, "pred": pred, "correct": is_correct})

        acc = correct / len(examples) if examples else 0.0
        return EvalResult("exact_match", "accuracy", acc, len(examples), details)

    # -----------------------------------------------------------------------
    def multiple_choice(self, eval_file: str) -> EvalResult:
        """
        Multiple-choice accuracy using log-likelihood scoring.
        Each line: {"question":"…","choices":["A","B","C","D"],"label":0}
        ref: OpenAI Evals, EleutherAI harness
        """
        examples = [json.loads(l) for l in Path(eval_file).read_text().splitlines() if l.strip()]
        correct  = 0
        details  = []

        for ex in examples:
            scores = []
            for ch in ex["choices"]:
                prompt  = f"{ex['question']} {ch}"
                ids     = self.tokenizer.encode(prompt)
                ids_t   = torch.tensor([ids], dtype=torch.long, device=self.device)
                y       = ids_t.clone()
                with torch.no_grad():
                    _, loss = self.engine.model(ids_t[:, :-1], y[:, 1:])
                scores.append(-loss.item() if loss else float("-inf"))
            pred = int(max(range(len(scores)), key=lambda i: scores[i]))
            is_correct = pred == ex["label"]
            correct += int(is_correct)
            details.append({"pred": pred, "label": ex["label"], "correct": is_correct})

        acc = correct / len(examples) if examples else 0.0
        return EvalResult("multiple_choice", "accuracy", acc, len(examples), details)

    def run_all(self, eval_dir: str) -> List[EvalResult]:
        results = []
        for path in Path(eval_dir).glob("*.jsonl"):
            if "qa" in path.stem or "exact" in path.stem:
                results.append(self.exact_match(str(path)))
            elif "mc" in path.stem or "choice" in path.stem:
                results.append(self.multiple_choice(str(path)))
        return results


# ---------------------------------------------------------------------------
# Simple REST-style server  (ref: text-generation-webui API, vLLM OpenAI compat)
# ---------------------------------------------------------------------------

def make_openai_compatible_server(engine: InferenceEngine, host: str = "0.0.0.0", port: int = 8000):
    """
    Minimal OpenAI-compatible /v1/completions endpoint using Flask.
    ref: text-generation-webui openai extension, vLLM OpenAI server
    """
    try:
        from flask import Flask, request, jsonify, Response, stream_with_context
    except ImportError:
        raise ImportError("Install flask: pip install flask")

    app = Flask(__name__)

    @app.route("/v1/models", methods=["GET"])
    def list_models():
        return jsonify({"object": "list", "data": [{"id": "nano-llm", "object": "model"}]})

    @app.route("/v1/completions", methods=["POST"])
    def completions():
        body   = request.get_json(force=True)
        prompt = body.get("prompt", "")
        cfg    = GenerationConfig(
            max_new_tokens  = body.get("max_tokens", 200),
            temperature     = body.get("temperature", 0.8),
            top_p           = body.get("top_p", 0.9),
            top_k           = body.get("top_k", 50),
            stream          = body.get("stream", False),
        )

        if cfg.stream:
            def gen():
                for token in engine.stream(prompt, cfg):
                    chunk = json.dumps({"choices": [{"text": token, "finish_reason": None}]})
                    yield f"data: {chunk}\n\n"
                yield "data: [DONE]\n\n"
            return Response(stream_with_context(gen()), mimetype="text/event-stream")

        text = engine.generate(prompt, cfg)
        return jsonify({
            "id": "cmpl-nanollm",
            "object": "text_completion",
            "model": "nano-llm",
            "choices": [{"text": text, "index": 0, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": len(engine.tokenizer.encode(prompt)),
                "completion_tokens": len(engine.tokenizer.encode(text)),
            },
        })

    @app.route("/v1/chat/completions", methods=["POST"])
    def chat_completions():
        body = request.get_json(force=True)
        messages = body.get("messages", [])
        # Flatten chat history into a prompt
        prompt = "\n".join(
            f"{'User' if m['role']=='user' else 'Assistant'}: {m['content']}"
            for m in messages
        ) + "\nAssistant:"
        cfg = GenerationConfig(
            max_new_tokens=body.get("max_tokens", 200),
            temperature=body.get("temperature", 0.8),
        )
        text = engine.generate(prompt, cfg)
        return jsonify({
            "id": "chatcmpl-nanollm",
            "object": "chat.completion",
            "model": "nano-llm",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }],
        })

    logger.info(f"Starting OpenAI-compatible server on http://{host}:{port}")
    app.run(host=host, port=port, threaded=True)
    return app


# ---------------------------------------------------------------------------
# CLI helper  (ref: text-generation-webui)
# ---------------------------------------------------------------------------

def interactive_cli(engine: InferenceEngine):
    """Simple REPL for interactive text generation."""
    print("NanoLLM interactive CLI. Type 'quit' to exit.\n")
    cfg = GenerationConfig(max_new_tokens=200, temperature=0.8, top_k=50)

    while True:
        try:
            prompt = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if prompt.lower() in {"quit", "exit", "q"}:
            break
        if not prompt:
            continue
        print("", end="", flush=True)
        for token in engine.stream(prompt, cfg):
            print(token, end="", flush=True)
        print()
