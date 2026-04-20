"""
Data preparation script.
Tokenizes raw text datasets into binary .bin files for training.
ref: nanoGPT data/openwebtext/prepare.py
"""

import os
import sys
import argparse
import logging
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def prepare_text_file(
    input_path: str,
    output_dir: str,
    train_ratio: float = 0.9,
    encoding: str = "gpt2",
):
    """
    Tokenize a plain-text file and write train.bin / val.bin.
    Uses tiktoken (GPT-2 BPE) by default.
    """
    import tiktoken
    enc = tiktoken.get_encoding(encoding)

    text = Path(input_path).read_text(encoding="utf-8", errors="ignore")
    logger.info(f"Raw text: {len(text):,} characters")

    ids = enc.encode_ordinary(text)
    ids = np.array(ids, dtype=np.uint16)
    logger.info(f"Tokenized: {len(ids):,} tokens")

    split = int(len(ids) * train_ratio)
    train_ids = ids[:split]
    val_ids   = ids[split:]

    os.makedirs(output_dir, exist_ok=True)
    train_ids.tofile(os.path.join(output_dir, "train.bin"))
    val_ids.tofile(os.path.join(output_dir, "val.bin"))
    logger.info(f"Saved {len(train_ids):,} train tokens and {len(val_ids):,} val tokens to {output_dir}/")


def prepare_alpaca_dataset(
    json_path: str,
    output_dir: str,
    train_ratio: float = 0.95,
    encoding: str = "gpt2",
):
    """
    Prepare Stanford Alpaca JSON into tokenized .bin files for SFT.
    ref: https://github.com/tatsu-lab/stanford_alpaca
    """
    import json
    import tiktoken
    from inference import Tokenizer

    enc  = tiktoken.get_encoding(encoding)
    data = json.loads(Path(json_path).read_text())

    TEMPLATE = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n"
        "### Response:\n{output}<|endoftext|>"
    )
    TEMPLATE_INPUT = (
        "Below is an instruction that describes a task, paired with an input that provides further context. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n"
        "### Input:\n{input}\n\n"
        "### Response:\n{output}<|endoftext|>"
    )

    all_ids = []
    for ex in data:
        tmpl = TEMPLATE_INPUT if ex.get("input") else TEMPLATE
        text = tmpl.format(**ex)
        all_ids.extend(enc.encode(text, allowed_special={"<|endoftext|>"}))

    all_ids = np.array(all_ids, dtype=np.uint16)
    split   = int(len(all_ids) * train_ratio)
    os.makedirs(output_dir, exist_ok=True)
    all_ids[:split].tofile(os.path.join(output_dir, "train.bin"))
    all_ids[split:].tofile(os.path.join(output_dir, "val.bin"))
    logger.info(f"Alpaca SFT data: {len(all_ids):,} tokens → {output_dir}/")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="NanoLLM — A complete LLM from scratch")
    sub = parser.add_subparsers(dest="command")

    # --- train ---
    p_train = sub.add_parser("train", help="Train the model")
    p_train.add_argument("--config", default=None, help="JSON config file")
    p_train.add_argument("--data_dir", default="data")
    p_train.add_argument("--out_dir",  default="checkpoints")
    p_train.add_argument("--init_from", default="scratch", choices=["scratch","resume","gpt2","gpt2-medium","gpt2-large","gpt2-xl"])
    p_train.add_argument("--n_layer",  type=int, default=6)
    p_train.add_argument("--n_head",   type=int, default=6)
    p_train.add_argument("--n_embd",   type=int, default=384)
    p_train.add_argument("--max_iters",type=int, default=5000)
    p_train.add_argument("--use_lora", action="store_true")
    p_train.add_argument("--device",   default="cpu")
    p_train.add_argument("--compile",  action="store_true")
    p_train.add_argument("--batch_size",type=int, default=4)

    # --- generate ---
    p_gen = sub.add_parser("generate", help="Run inference")
    p_gen.add_argument("--ckpt",      default="checkpoints/ckpt.pt")
    p_gen.add_argument("--prompt",    default="Once upon a time")
    p_gen.add_argument("--max_tokens",type=int, default=200)
    p_gen.add_argument("--temperature",type=float, default=0.8)
    p_gen.add_argument("--top_k",     type=int, default=50)
    p_gen.add_argument("--device",    default="cpu")
    p_gen.add_argument("--stream",    action="store_true")

    # --- rag ---
    p_rag = sub.add_parser("rag", help="Run RAG pipeline")
    p_rag.add_argument("--ingest",  default=None, help="File or directory to ingest")
    p_rag.add_argument("--query",   default=None, help="Query to run")
    p_rag.add_argument("--persist", default="chroma_db")
    p_rag.add_argument("--ckpt",    default="checkpoints/ckpt.pt")
    p_rag.add_argument("--device",  default="cpu")

    # --- serve ---
    p_serve = sub.add_parser("serve", help="Start OpenAI-compatible API server")
    p_serve.add_argument("--ckpt",  default="checkpoints/ckpt.pt")
    p_serve.add_argument("--host",  default="0.0.0.0")
    p_serve.add_argument("--port",  type=int, default=8000)
    p_serve.add_argument("--device",default="cpu")

    # --- eval ---
    p_eval = sub.add_parser("eval", help="Evaluate model")
    p_eval.add_argument("--ckpt",     default="checkpoints/ckpt.pt")
    p_eval.add_argument("--eval_dir", default="evals")
    p_eval.add_argument("--device",   default="cpu")

    # --- prepare ---
    p_prep = sub.add_parser("prepare", help="Prepare dataset")
    p_prep.add_argument("input_file")
    p_prep.add_argument("--output_dir", default="data")
    p_prep.add_argument("--format", default="text", choices=["text","alpaca"])

    args = parser.parse_args()

    # -----------------------------------------------------------------------
    if args.command == "prepare":
        if args.format == "alpaca":
            prepare_alpaca_dataset(args.input_file, args.output_dir)
        else:
            prepare_text_file(args.input_file, args.output_dir)

    # -----------------------------------------------------------------------
    elif args.command == "train":
        from train import Trainer, TrainConfig
        import dataclasses

        cfg = TrainConfig(
            out_dir=args.out_dir,
            init_from=args.init_from,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            max_iters=args.max_iters,
            use_lora=args.use_lora,
            device=args.device,
            compile=args.compile,
            batch_size=args.batch_size,
        )
        if args.config:
            import json
            overrides = json.loads(Path(args.config).read_text())
            for k, v in overrides.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)

        trainer = Trainer(cfg, data_dir=args.data_dir)
        trainer.train()

    # -----------------------------------------------------------------------
    elif args.command == "generate":
        import torch
        from inference import InferenceEngine, Tokenizer, GenerationConfig

        tokenizer = Tokenizer()
        ckpt = torch.load(args.ckpt, map_location=args.device)
        from model import LLMConfig
        model = NanoLLM(LLMConfig(**ckpt["model_args"]))
        model.load_state_dict(ckpt["model"])

        engine = InferenceEngine(model, tokenizer, device=args.device)
        cfg = GenerationConfig(
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            stream=args.stream,
        )

        if args.stream:
            print(args.prompt, end="", flush=True)
            for tok in engine.stream(args.prompt, cfg):
                print(tok, end="", flush=True)
            print()
        else:
            output = engine.generate(args.prompt, cfg)
            print(args.prompt + output)

    # -----------------------------------------------------------------------
    elif args.command == "rag":
        import torch
        from inference import InferenceEngine, Tokenizer, GenerationConfig
        from rag import build_rag_pipeline

        tokenizer = Tokenizer()

        # Load model if checkpoint exists
        llm_fn = None
        if os.path.exists(args.ckpt):
            from model import LLMConfig
            ckpt  = torch.load(args.ckpt, map_location=args.device)
            model = NanoLLM(LLMConfig(**ckpt["model_args"]))
            model.load_state_dict(ckpt["model"])
            engine = InferenceEngine(model, tokenizer, device=args.device)
            gen_cfg = GenerationConfig(max_new_tokens=300, temperature=0.7)
            def llm_fn(prompt): return engine.generate(prompt, gen_cfg)
        else:
            logger.warning("No checkpoint found; using stub LLM.")

        ingestion, chain = build_rag_pipeline(persist_dir=args.persist, llm=llm_fn)

        if args.ingest:
            p = Path(args.ingest)
            if p.is_dir():
                n = ingestion.ingest_directory(str(p))
            else:
                n = ingestion.ingest_file(str(p))
            logger.info(f"Ingested {n} chunks.")

        if args.query:
            result = chain.query(args.query)
            print("\n=== Answer ===")
            print(result["answer"])
            print("\n=== Sources ===")
            for s in result["source_documents"]:
                print(f"  [{s['score']:.2f}] {s['metadata'].get('source','?')} — {s['text'][:120]}…")

    # -----------------------------------------------------------------------
    elif args.command == "serve":
        import torch
        from inference import InferenceEngine, Tokenizer, make_openai_compatible_server
        from model import LLMConfig

        tokenizer = Tokenizer()
        ckpt  = torch.load(args.ckpt, map_location=args.device)
        model = NanoLLM(LLMConfig(**ckpt["model_args"]))
        model.load_state_dict(ckpt["model"])
        engine = InferenceEngine(model, tokenizer, device=args.device)
        make_openai_compatible_server(engine, host=args.host, port=args.port)

    # -----------------------------------------------------------------------
    elif args.command == "eval":
        import torch
        from inference import InferenceEngine, Tokenizer, Evaluator
        from model import LLMConfig

        tokenizer = Tokenizer()
        ckpt  = torch.load(args.ckpt, map_location=args.device)
        model = NanoLLM(LLMConfig(**ckpt["model_args"]))
        model.load_state_dict(ckpt["model"])
        engine = InferenceEngine(model, tokenizer, device=args.device)

        evaluator = Evaluator(engine, tokenizer, device=args.device)
        results   = evaluator.run_all(args.eval_dir)
        for r in results:
            print(f"[{r.task}] {r.metric}: {r.value:.4f} (n={r.num_examples})")

    else:
        parser.print_help()


if __name__ == "__main__":
    from model import NanoLLM  # noqa: F401 (needed for ckpt loading)
    main()
