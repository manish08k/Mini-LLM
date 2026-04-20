# NanoLLM 🧠

A complete, production-quality Large Language Model implementation in pure PyTorch — built from scratch by synthesising the best ideas from 15 open-source LLM repositories.

---

## Architecture at a Glance

```
┌─────────────────────────────────────────────────────────────┐
│                        NanoLLM                              │
│                                                             │
│  Token Embedding  +  Positional Embedding                   │
│           ↓                                                 │
│  ┌─────────────────────────────┐  × N layers               │
│  │  LayerNorm                  │                            │
│  │  CausalSelfAttention  ←── LoRA (optional)               │
│  │  LayerNorm                  │                            │
│  │  MLP (GELU)                 │                            │
│  └─────────────────────────────┘                            │
│           ↓                                                 │
│  LayerNorm  →  LM Head (weight-tied to embedding)           │
└─────────────────────────────────────────────────────────────┘
```

---

## Features

| Feature | Source inspiration |
|---|---|
| Decoder-only GPT architecture | nanoGPT, minGPT |
| Flash Attention (PyTorch ≥ 2.0) | nanoGPT, lit-gpt |
| LoRA fine-tuning | Microsoft LoRA |
| Weight tying & scaled init | HuggingFace GPT-2 |
| Gradient checkpointing | lit-gpt |
| AdamW + cosine LR schedule | nanoGPT |
| SFT with Alpaca format | Stanford Alpaca |
| RAG pipeline (dense retrieval) | LangChain, LlamaIndex, PrivateGPT |
| Vector store (Chroma-compatible) | Chroma |
| Document ingestion & splitting | LangChain, Haystack |
| INT8 quantisation stub | llama.cpp, bitsandbytes |
| Streaming generation | text-generation-webui, vLLM |
| OpenAI-compatible REST API | vLLM, text-generation-webui |
| Evaluation harness | OpenAI Evals |
| Perplexity / exact-match / MCQ eval | OpenAI Evals, EleutherAI |

---

## File Structure

```
llm/
├── model.py       — NanoLLM, LoRALinear, CausalSelfAttention, MLP, Block
├── train.py       — Trainer, DataLoader, Alpaca SFT dataset, LR scheduler
├── inference.py   — InferenceEngine, Tokenizer, Evaluator, OpenAI server
├── rag.py         — RAG pipeline: splitter, embedder, VectorStore, RAGChain
├── main.py        — CLI entry point (train/generate/rag/serve/eval/prepare)
└── requirements.txt
```

---

## Quick Start

### 1. Install
```bash
pip install -r requirements.txt
```

### 2. Prepare data
```bash
# Plain text (Shakespeare, books, etc.)
python main.py prepare my_corpus.txt --output_dir data/

# Alpaca instruction-following format
python main.py prepare alpaca_data.json --output_dir data/ --format alpaca
```

### 3. Train from scratch
```bash
python main.py train \
  --data_dir data/ \
  --n_layer 6 --n_head 6 --n_embd 384 \
  --max_iters 5000 \
  --batch_size 8 \
  --device cuda
```

### 4. Fine-tune GPT-2 with LoRA
```bash
python main.py train \
  --init_from gpt2 \
  --use_lora \
  --max_iters 1000 \
  --device cuda
```

### 5. Generate text
```bash
python main.py generate \
  --prompt "Once upon a time" \
  --max_tokens 300 \
  --temperature 0.8 \
  --stream
```

### 6. RAG — ingest documents and query
```bash
# Ingest a folder of PDFs / text files
python main.py rag --ingest ./my_docs/ --persist chroma_db/

# Ask a question
python main.py rag --query "What is the main argument of the paper?" --persist chroma_db/
```

### 7. OpenAI-compatible API server
```bash
python main.py serve --port 8000
# POST /v1/completions  (OpenAI API compatible)
# POST /v1/chat/completions
```

### 8. Evaluate
```bash
python main.py eval --eval_dir evals/ --device cuda
```

---

## Python API

```python
from model import NanoLLM, LLMConfig
from inference import InferenceEngine, Tokenizer, GenerationConfig
from rag import build_rag_pipeline

# --- Build a small model ---
cfg   = LLMConfig(n_layer=6, n_head=6, n_embd=384, block_size=512)
model = NanoLLM(cfg)
print(model)  # NanoLLM | 28.4M params | 6L 6H 384D

# --- Load pretrained GPT-2 ---
model = NanoLLM.from_pretrained("gpt2")

# --- LoRA fine-tuning ---
cfg = LLMConfig(use_lora=True, lora_rank=16)
model = NanoLLM(cfg)
model.freeze_base_weights()   # only LoRA params trainable
# ... train ...
model.merge_lora_weights()    # merge for fast inference

# --- Inference ---
tokenizer = Tokenizer()
engine    = InferenceEngine(model, tokenizer, device="cuda")
text      = engine.generate("The meaning of life is", GenerationConfig(max_new_tokens=100))

# --- Streaming ---
for token in engine.stream("Hello, world!", GenerationConfig(stream=True)):
    print(token, end="", flush=True)

# --- RAG ---
ingestion, chain = build_rag_pipeline(persist_dir="chroma_db")
ingestion.ingest_file("research_paper.pdf")
result = chain.query("What methodology did the authors use?")
print(result["answer"])
```

---

## References

1. **nanoGPT** — Andrej Karpathy — https://github.com/karpathy/nanoGPT
2. **minGPT** — Andrej Karpathy — https://github.com/karpathy/minGPT
3. **LangChain** — https://github.com/langchain-ai/langchain
4. **Chroma** — https://github.com/chroma-core/chroma
5. **PrivateGPT** — https://github.com/imartinez/privateGPT
6. **LoRA** — Microsoft — https://github.com/microsoft/LoRA
7. **HuggingFace Transformers** — https://github.com/huggingface/transformers
8. **lit-gpt** — Lightning AI — https://github.com/Lightning-AI/lit-gpt
9. **Stanford Alpaca** — https://github.com/tatsu-lab/stanford_alpaca
10. **text-generation-webui** — oobabooga — https://github.com/oobabooga/text-generation-webui
11. **vLLM** — https://github.com/vllm-project/vllm
12. **llama.cpp** — Georgi Gerganov — https://github.com/ggerganov/llama.cpp
13. **Haystack** — deepset — https://github.com/deepset-ai/haystack
14. **LlamaIndex** — https://github.com/run-llama/llama_index
15. **OpenAI Evals** — https://github.com/openai/evals
