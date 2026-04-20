
import os
import time
import math
import json
import pickle
import logging
from contextlib import nullcontext
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, List, Dict, Any

import numpy as np
import torch

from model import NanoLLM, LLMConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Training config
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    # I/O
    out_dir: str = "checkpoints"
    eval_interval: int = 250
    log_interval: int = 10
    eval_iters: int = 200
    eval_only: bool = False
    always_save_checkpoint: bool = True
    init_from: str = "scratch"       # 'scratch' | 'resume' | 'gpt2*'

    # Data
    dataset: str = "openwebtext"
    gradient_accumulation_steps: int = 5   # simulate larger batch
    batch_size: int = 12
    block_size: int = 1024

    # Model
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = False

    # LoRA  (ref: Microsoft LoRA)
    use_lora: bool = False
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05

    # Optimizer
    learning_rate: float = 6e-4
    max_iters: int = 600_000
    weight_decay: float = 1e-1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # LR schedule (cosine with warmup)
    decay_lr: bool = True
    warmup_iters: int = 2_000
    lr_decay_iters: int = 600_000
    min_lr: float = 6e-5

    # System
    device: str = "cuda"
    dtype: str = "bfloat16"          # 'float32' | 'bfloat16' | 'float16'
    compile: bool = True             # torch.compile (PyTorch 2.0+)

    # SFT  (ref: Stanford Alpaca)
    alpaca_style: bool = False       # instruction fine-tuning mode


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------

class DataLoader:
    """
    Memory-mapped numpy data loader.
    Expects {split}.bin files produced by prepare.py.
    Fills the batch randomly from the bin (ref: nanoGPT).
    """

    def __init__(self, data_dir: str, split: str, block_size: int,
                 batch_size: int, device: str):
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device

        data_path = os.path.join(data_dir, f"{split}.bin")
        if not os.path.exists(data_path):
            raise FileNotFoundError(
                f"Data file not found: {data_path}. "
                "Run data/prepare.py first."
            )
        self.data = np.memmap(data_path, dtype=np.uint16, mode="r")
        logger.info(f"Loaded {split} data: {len(self.data):,} tokens")

    def get_batch(self) -> tuple:
        ix = torch.randint(len(self.data) - self.block_size, (self.batch_size,))
        x = torch.stack([
            torch.from_numpy(self.data[i : i + self.block_size].astype(np.int64))
            for i in ix
        ])
        y = torch.stack([
            torch.from_numpy(self.data[i + 1 : i + 1 + self.block_size].astype(np.int64))
            for i in ix
        ])
        if "cuda" in self.device:
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        else:
            x, y = x.to(self.device), y.to(self.device)
        return x, y


# ---------------------------------------------------------------------------
# Alpaca instruction-following dataset  (ref: Stanford Alpaca)
# ---------------------------------------------------------------------------

ALPACA_PROMPT_TEMPLATE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Response:\n{output}"
)

ALPACA_PROMPT_WITH_INPUT = (
    "Below is an instruction that describes a task, paired with an input that provides further context. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n{output}"
)


def format_alpaca_example(example: Dict[str, str]) -> str:
    if example.get("input"):
        return ALPACA_PROMPT_WITH_INPUT.format(**example)
    return ALPACA_PROMPT_TEMPLATE.format(**example)


class AlpacaDataset(torch.utils.data.Dataset):
    """
    Instruction-following dataset in Stanford Alpaca format.
    JSON file: list of {"instruction": ..., "input": ..., "output": ...}
    """

    def __init__(self, json_path: str, tokenizer, block_size: int):
        with open(json_path) as f:
            examples = json.load(f)
        self.block_size = block_size
        self.samples: List[torch.Tensor] = []
        for ex in examples:
            text = format_alpaca_example(ex)
            ids  = tokenizer.encode(text)[:block_size]
            self.samples.append(torch.tensor(ids, dtype=torch.long))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq = self.samples[idx]
        x   = seq[:-1]
        y   = seq[1:]
        # Pad to block_size - 1 with -1 (ignore_index)
        pad_len = (self.block_size - 1) - len(x)
        if pad_len > 0:
            x = torch.cat([x, torch.full((pad_len,), -1, dtype=torch.long)])
            y = torch.cat([y, torch.full((pad_len,), -1, dtype=torch.long)])
        return x, y


# ---------------------------------------------------------------------------
# LR scheduler  (ref: nanoGPT)
# ---------------------------------------------------------------------------

def get_lr(it: int, cfg: TrainConfig) -> float:
    """Cosine decay with linear warmup."""
    if it < cfg.warmup_iters:
        return cfg.learning_rate * it / cfg.warmup_iters
    if it > cfg.lr_decay_iters:
        return cfg.min_lr
    decay_ratio = (it - cfg.warmup_iters) / (cfg.lr_decay_iters - cfg.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """
    Full training loop with:
      - Gradient accumulation
      - Mixed precision (AMP)
      - Gradient clipping
      - LR scheduling
      - Checkpoint save/resume
      - Eval loop
      - torch.compile support
    ref: nanoGPT train.py, lit-gpt
    """

    def __init__(self, cfg: TrainConfig, data_dir: str = "data"):
        self.cfg = cfg
        self.data_dir = data_dir

        os.makedirs(cfg.out_dir, exist_ok=True)

        # Device / dtype
        self.device = cfg.device
        ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16,
                   "float16": torch.float16}[cfg.dtype]
        self.ctx = (
            nullcontext()
            if cfg.device == "cpu"
            else torch.amp.autocast(device_type="cuda", dtype=ptdtype)
        )

        # Model
        model_cfg = LLMConfig(
            block_size=cfg.block_size,
            n_layer=cfg.n_layer,
            n_head=cfg.n_head,
            n_embd=cfg.n_embd,
            dropout=cfg.dropout,
            bias=cfg.bias,
            use_lora=cfg.use_lora,
            lora_rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
        )

        self.iter_num = 0
        self.best_val_loss = float("inf")

        if cfg.init_from == "scratch":
            logger.info("Initializing model from scratch.")
            self.model = NanoLLM(model_cfg)
        elif cfg.init_from == "resume":
            self.model, self.iter_num, self.best_val_loss = self._load_checkpoint()
        elif cfg.init_from.startswith("gpt2"):
            logger.info(f"Loading pretrained {cfg.init_from}.")
            self.model = NanoLLM.from_pretrained(cfg.init_from, {"dropout": cfg.dropout})

        self.model.to(self.device)

        # LoRA: freeze base weights
        if cfg.use_lora:
            self.model.freeze_base_weights()
            n_lora = sum(p.numel() for p in self.model.lora_parameters())
            logger.info(f"LoRA mode: {n_lora:,} trainable params.")

        # Scaler for fp16
        self.scaler = torch.cuda.amp.GradScaler(enabled=(cfg.dtype == "float16"))

        # Optimizer
        self.optimizer = self.model.configure_optimizers(
            cfg.weight_decay, cfg.learning_rate, (cfg.beta1, cfg.beta2), cfg.device
        )

        # torch.compile  (ref: PyTorch 2.0)
        if cfg.compile:
            logger.info("Compiling model with torch.compile …")
            self.model = torch.compile(self.model)

        # Data loaders
        self.train_loader = DataLoader(data_dir, "train", cfg.block_size, cfg.batch_size, cfg.device)
        self.val_loader   = DataLoader(data_dir, "val",   cfg.block_size, cfg.batch_size, cfg.device)

        logger.info(str(self.model))

    # -----------------------------------------------------------------------
    def _load_checkpoint(self):
        ckpt_path = os.path.join(self.cfg.out_dir, "ckpt.pt")
        assert os.path.exists(ckpt_path), f"No checkpoint at {ckpt_path}"
        ckpt = torch.load(ckpt_path, map_location=self.cfg.device)
        model = NanoLLM(LLMConfig(**ckpt["model_args"]))
        model.load_state_dict(ckpt["model"])
        return model, ckpt["iter_num"], ckpt["best_val_loss"]

    def _save_checkpoint(self, val_loss: float):
        raw_model = self.model if not hasattr(self.model, "_orig_mod") else self.model._orig_mod
        ckpt = {
            "model": raw_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "model_args": asdict(raw_model.config),
            "iter_num": self.iter_num,
            "best_val_loss": val_loss,
        }
        torch.save(ckpt, os.path.join(self.cfg.out_dir, "ckpt.pt"))

    # -----------------------------------------------------------------------
    @torch.no_grad()
    def estimate_loss(self) -> Dict[str, float]:
        losses = {}
        self.model.eval()
        for split, loader in [("train", self.train_loader), ("val", self.val_loader)]:
            split_losses = torch.zeros(self.cfg.eval_iters)
            for k in range(self.cfg.eval_iters):
                X, Y = loader.get_batch()
                with self.ctx:
                    _, loss = self.model(X, Y)
                split_losses[k] = loss.item()
            losses[split] = split_losses.mean().item()
        self.model.train()
        return losses

    # -----------------------------------------------------------------------
    def train(self):
        cfg = self.cfg
        X, Y = self.train_loader.get_batch()
        t0 = time.time()
        local_iter_num = 0

        while self.iter_num <= cfg.max_iters:

            # LR update
            lr = get_lr(self.iter_num, cfg) if cfg.decay_lr else cfg.learning_rate
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

            # Eval
            if self.iter_num % cfg.eval_interval == 0:
                losses = self.estimate_loss()
                logger.info(
                    f"step {self.iter_num}: "
                    f"train loss {losses['train']:.4f}, val loss {losses['val']:.4f}"
                )
                if losses["val"] < self.best_val_loss or cfg.always_save_checkpoint:
                    self.best_val_loss = losses["val"]
                    if self.iter_num > 0:
                        self._save_checkpoint(self.best_val_loss)

            if cfg.eval_only:
                break

            # Forward / backward with gradient accumulation
            for micro_step in range(cfg.gradient_accumulation_steps):
                with self.ctx:
                    _, loss = self.model(X, Y)
                    loss = loss / cfg.gradient_accumulation_steps

                X, Y = self.train_loader.get_batch()
                self.scaler.scale(loss).backward()

            # Gradient clipping
            if cfg.grad_clip != 0.0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)

            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)

            # Logging
            t1 = time.time()
            dt = t1 - t0
            t0 = t1
            if self.iter_num % cfg.log_interval == 0:
                lossf = loss.item() * cfg.gradient_accumulation_steps
                logger.info(f"iter {self.iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, lr {lr:.2e}")

            self.iter_num += 1
            local_iter_num += 1

        logger.info("Training complete.")
