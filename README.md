# 🧠 Mini-LLM (NanoLLM)




## 📖 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Training](#training)
- [Inference & Generation](#inference--generation)
- [LoRA Fine-Tuning](#lora-fine-tuning)
- [RAG Pipeline](#rag-pipeline)
- [OpenAI-Compatible API Server](#openai-compatible-api-server)
- [Evaluation](#evaluation)
- [Python API](#python-api)
  

---

## Overview

**Mini-LLM** is an educational yet fully functional implementation of a GPT-style decoder-only transformer. It is designed to be readable, hackable, and performant — supporting everything from training a tiny model on a custom corpus to fine-tuning GPT-2 with LoRA and deploying behind an OpenAI-compatible REST API.

Whether you're learning how LLMs work under the hood or building a lightweight local language model, this project gives you a solid, well-structured foundation.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        NanoLLM                              │
│                                                             │
│   Token Embedding  +  Positional Embedding                  │
│            ↓                                                │
│   ┌──────────────────────────────┐  × N layers             │
│   │  LayerNorm (pre-norm)        │                          │
│   │  CausalSelfAttention  ◄── LoRA (optional)              │
│   │  LayerNorm (pre-norm)        │                          │
│   │  MLP (GELU activation)       │                          │
│   └──────────────────────────────┘                          │
│            ↓                                                │
│   LayerNorm  →  LM Head (weight-tied to embedding)          │
└─────────────────────────────────────────────────────────────┘
```

The model follows the **pre-norm** GPT architecture with:
- Causal (masked) self-attention with multi-head support
- Flash Attention (PyTorch ≥ 2.0) for fast, memory-efficient training
- Weight tying between the token embedding layer and the language model head
- Optional LoRA adapters on attention projections for parameter-efficient fine-tuning

---

## Features

- Decoder-only GPT architecture
- Flash Attention (PyTorch ≥ 2.0)
- LoRA fine-tuning
- Weight tying & scaled init
- Gradient checkpointing
- AdamW + cosine LR schedule
- SFT with Alpaca format
- RAG pipeline (dense retrieval)
- Vector store (Chroma-compatible)
- Document ingestion & splitting
- INT8 quantisation stub
- Streaming generation
- OpenAI-compatible REST API
- Evaluation harness (perplexity / exact-match / MCQ)

---

## Project Structure

```
Mini-LLM/
├── model.py          # NanoLLM, LoRALinear, CausalSelfAttention, MLP, Block
├── train.py          # Trainer, DataLoader, Alpaca SFT dataset, LR scheduler
├── inference.py      # InferenceEngine, Tokenizer, Evaluator, OpenAI-compatible server
├── rag.py            # RAG pipeline: splitter, embedder, VectorStore, RAGChain
├── main.py           # CLI entry point (train / generate / rag / serve / eval / prepare)
├── my_corpus.txt     # Sample training corpus
├── requirements.txt  # Python dependencies
└── .gitignore
```

### Module Descriptions

**`model.py`** — Core model definition. Contains `LLMConfig` (dataclass for all hyperparameters), `LoRALinear` (low-rank adaptation layer), `CausalSelfAttention`, `MLP`, `Block`, and the main `NanoLLM` class. Also includes `from_pretrained()` for loading GPT-2 weights from HuggingFace and `merge_lora_weights()` for folding LoRA deltas into base weights before inference.

**`train.py`** — Training loop with cosine LR scheduling, gradient accumulation, checkpoint saving, and Alpaca-format SFT dataset support.

**`inference.py`** — Generation engine with temperature, top-k, top-p (nucleus sampling), and repetition penalty. Includes an `Evaluator` class and an OpenAI-compatible `/v1/completions` and `/v1/chat/completions` HTTP server.

**`rag.py`** — Retrieval-Augmented Generation pipeline. Handles document ingestion, chunking, embedding, vector store persistence (Chroma-compatible), and query answering.

**`main.py`** — Single CLI entry point for all operations: `prepare`, `train`, `generate`, `rag`, `serve`, and `eval`.

---

## Installation

### Prerequisites

- Python 3.9+
- PyTorch 2.0+ (for Flash Attention support)
- CUDA-capable GPU recommended for training

### Install dependencies

```bash
git clone https://github.com/manish08k/Mini-LLM.git
cd Mini-LLM
pip install -r requirements.txt
```

---

## Quick Start

### 1. Prepare your data

```bash
# Plain text (novels, Wikipedia dumps, etc.)
python main.py prepare my_corpus.txt --output_dir data/

# Alpaca instruction-following format (JSON)
python main.py prepare alpaca_data.json --output_dir data/ --format alpaca
```

### 2. Train from scratch

```bash
python main.py train \
  --data_dir data/ \
  --n_layer 6 --n_head 6 --n_embd 384 \
  --max_iters 5000 \
  --batch_size 8 \
  --device cuda
```

### 3. Generate text

```bash
python main.py generate \
  --prompt "Once upon a time" \
  --max_tokens 300 \
  --temperature 0.8 \
  --stream
```

---

## Training

### Train from scratch (small model)

```bash
python main.py train \
  --data_dir data/ \
  --n_layer 6 --n_head 6 --n_embd 384 \
  --block_size 512 \
  --max_iters 5000 \
  --batch_size 8 \
  --learning_rate 3e-4 \
  --device cuda
```

### Fine-tune GPT-2 with LoRA

```bash
python main.py train \
  --init_from gpt2 \
  --use_lora \
  --lora_rank 16 \
  --max_iters 1000 \
  --batch_size 4 \
  --device cuda
```

Supported `--init_from` values: `gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-xl`

---

## Inference & Generation

### Basic generation

```bash
python main.py generate \
  --prompt "The future of AI is" \
  --max_tokens 200 \
  --temperature 0.9 \
  --top_k 50 \
  --top_p 0.95
```

### Streaming output (token by token)

```bash
python main.py generate \
  --prompt "Explain transformers in simple terms" \
  --max_tokens 500 \
  --stream
```

### Generation parameters

| Parameter | Default | Description |
|---|---|---|
| `--temperature` | `1.0` | Sampling temperature (lower = more deterministic) |
| `--top_k` | `None` | Keep only top-k tokens at each step |
| `--top_p` | `1.0` | Nucleus sampling cumulative probability threshold |
| `--repetition_penalty` | `1.0` | Penalise repeated tokens (>1.0 discourages repetition) |
| `--stream` | `False` | Stream tokens to stdout as they are generated |

---

## LoRA Fine-Tuning

LoRA (Low-Rank Adaptation) allows efficient fine-tuning by training only a small set of additional parameters, leaving the base model weights frozen.

```bash
# Fine-tune with LoRA
python main.py train \
  --init_from gpt2 \
  --use_lora \
  --lora_rank 16 \
  --lora_alpha 32 \
  --max_iters 1000
```

After fine-tuning, merge the LoRA weights into the base model for zero-overhead inference:

```python
model.merge_lora_weights()
```

**How it works:** Each LoRA layer adds a low-rank decomposition `W' = W + (α/r) × B @ A`. Matrix `A` is randomly initialised; matrix `B` starts at zero, so the delta is zero at initialisation and grows only as the model trains.

---

## RAG Pipeline

Mini-LLM includes a full Retrieval-Augmented Generation (RAG) pipeline for grounding responses in your own documents.

### Ingest documents

```bash
python main.py rag --ingest ./my_docs/ --persist chroma_db/
```

Supports `.pdf`, `.txt`, `.md`, and other plain-text formats. Documents are split into overlapping chunks, embedded, and stored in a Chroma-compatible vector store.

### Query your documents

```bash
python main.py rag \
  --query "What is the main argument of the paper?" \
  --persist chroma_db/
```

The RAG chain retrieves the most relevant chunks via dense vector search, then passes them as context to the language model to generate a grounded answer.

---

## OpenAI-Compatible API Server

Start a local server with the same API surface as OpenAI, so you can drop Mini-LLM into any existing OpenAI client with minimal changes.

```bash
python main.py serve --port 8000
```

### Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/v1/completions` | POST | Text completion (OpenAI-compatible) |
| `/v1/chat/completions` | POST | Chat completion (OpenAI-compatible) |

### Example request

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nanollm",
    "prompt": "Once upon a time",
    "max_tokens": 100,
    "temperature": 0.8
  }'
```

---

## Evaluation

```bash
python main.py eval --eval_dir evals/ --device cuda
```

Supports:
- **Perplexity** — measures how well the model predicts a held-out text corpus
- **Exact match** — for short-answer question-answering tasks
- **MCQ (multiple choice)** — evaluates zero-shot classification across answer choices

---

## Python API

### Build and use a model

```python
from model import NanoLLM, LLMConfig
from inference import InferenceEngine, Tokenizer, GenerationConfig
from rag import build_rag_pipeline

# Build a small model from scratch
cfg   = LLMConfig(n_layer=6, n_head=6, n_embd=384, block_size=512)
model = NanoLLM(cfg)
print(model)  # NanoLLM | 28.4M params | 6L 6H 384D | ctx=512 | LoRA=off

# Load pretrained GPT-2
model = NanoLLM.from_pretrained("gpt2")

# LoRA fine-tuning workflow
cfg   = LLMConfig(use_lora=True, lora_rank=16, lora_alpha=32)
model = NanoLLM(cfg)
model.freeze_base_weights()   # only LoRA params are trainable
# ... training loop ...
model.merge_lora_weights()    # merge for fast inference

# Inference
tokenizer = Tokenizer()
engine    = InferenceEngine(model, tokenizer, device="cuda")
text      = engine.generate(
    "The meaning of life is",
    GenerationConfig(max_new_tokens=100, temperature=0.8)
)

# Streaming
for token in engine.stream("Hello, world!", GenerationConfig(stream=True)):
    print(token, end="", flush=True)

# RAG
ingestion, chain = build_rag_pipeline(persist_dir="chroma_db")
ingestion.ingest_file("research_paper.pdf")
result = chain.query("What methodology did the authors use?")
print(result["answer"])
```

---

## Configuration Reference

All model hyperparameters are controlled by `LLMConfig`:

| Parameter | Default | Description |
|---|---|---|
| `block_size` | `1024` | Maximum context length (sequence length) |
| `vocab_size` | `50304` | Vocabulary size (GPT-2 vocab, padded to nearest 64) |
| `n_layer` | `12` | Number of transformer blocks |
| `n_head` | `12` | Number of attention heads |
| `n_embd` | `768` | Embedding dimension |
| `dropout` | `0.0` | Dropout probability (set > 0 for regularisation) |
| `bias` | `True` | Whether to use bias in Linear and LayerNorm layers |
| `use_lora` | `False` | Enable LoRA adapters |
| `lora_rank` | `8` | LoRA rank `r` |
| `lora_alpha` | `16.0` | LoRA scaling factor `α` |
| `lora_dropout` | `0.05` | Dropout applied inside LoRA layers |
| `lora_target_modules` | `["c_attn", "c_proj"]` | Which attention projections to apply LoRA to |

### Model size presets

| Preset | Layers | Heads | Dim | Parameters |
|---|---|---|---|---|
| Tiny (custom) | 6 | 6 | 384 | ~28M |
| GPT-2 Small | 12 | 12 | 768 | 117M |
| GPT-2 Medium | 24 | 16 | 1024 | 345M |
| GPT-2 Large | 36 | 20 | 1280 | 774M |
| GPT-2 XL | 48 | 25 | 1600 | 1.5B |

---


## License

MIT License — feel free to use, modify, and build on this project.

---

*Built with ❤️ by [manish08k](https://github.com/manish08k)*
