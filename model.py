

import math
import inspect
from dataclasses import dataclass, field
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class LLMConfig:
    """Model hyper-parameters (GPT-2 small defaults)."""
    block_size: int = 1024        # max sequence length
    vocab_size: int = 50304       # GPT-2 vocab, padded to nearest 64 for efficiency
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True             # bias in Linear/LayerNorm layers
    # LoRA
    use_lora: bool = False
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(default_factory=lambda: ["c_attn", "c_proj"])


# ---------------------------------------------------------------------------
# LoRA  (ref: Microsoft LoRA repo)
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """
    Low-Rank Adaptation of a Linear layer.
    W' = W + (alpha/r) * B @ A
    A is initialized with kaiming_uniform, B with zeros → zero delta at init.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 rank: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.scaling = alpha / rank

        # Frozen base weight
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        # Trainable LoRA matrices
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # lora_B already zeros → delta = 0 at init

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.weight, self.bias)
        lora_out = (self.lora_dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return base_out + lora_out

    def merge_weights(self):
        """Merge LoRA delta into base weight (for inference speed)."""
        self.weight.data += (self.lora_B @ self.lora_A) * self.scaling


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class LayerNorm(nn.Module):
    """LayerNorm with optional bias (bias=False not available pre-PT 2.1)."""

    def __init__(self, ndim: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention.
    Optionally uses Flash Attention (PyTorch ≥ 2.0) for speed.
    Optionally wraps projection with LoRA.
    ref: nanoGPT, HuggingFace GPT-2
    """

    def __init__(self, config: LLMConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.head_dim = config.n_embd // config.n_head

        def make_linear(in_f, out_f):
            if config.use_lora and "c_attn" in config.lora_target_modules:
                return LoRALinear(in_f, out_f, bias=config.bias,
                                  rank=config.lora_rank, alpha=config.lora_alpha,
                                  dropout=config.lora_dropout)
            return nn.Linear(in_f, out_f, bias=config.bias)

        # QKV projection (3× width), output projection
        self.c_attn = make_linear(config.n_embd, 3 * config.n_embd)

        if config.use_lora and "c_proj" in config.lora_target_modules:
            self.c_proj = LoRALinear(config.n_embd, config.n_embd, bias=config.bias,
                                     rank=config.lora_rank, alpha=config.lora_alpha,
                                     dropout=config.lora_dropout)
        else:
            self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Flash Attention check
        self.flash = hasattr(torch.nn.functional, "scaled_dot_product_attention")
        if not self.flash:
            print("WARNING: Flash Attention not available; using manual attention.")
            self.register_buffer(
                "bias",
                torch.tril(torch.ones(config.block_size, config.block_size))
                     .view(1, 1, config.block_size, config.block_size)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # batch, seq_len, embed_dim

        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        # reshape to (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if self.flash:
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True
            )
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    """Position-wise feed-forward with GELU activation (ref: GPT-2 / nanoGPT)."""

    def __init__(self, config: LLMConfig):
        super().__init__()
        self.c_fc   = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu   = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    """Transformer block: pre-norm + attention + pre-norm + MLP."""

    def __init__(self, config: LLMConfig):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp  = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


# ---------------------------------------------------------------------------
# Main GPT model  (ref: nanoGPT, lit-gpt, HuggingFace)
# ---------------------------------------------------------------------------

class NanoLLM(nn.Module):
    """
    Decoder-only transformer (GPT-style).
    Features:
      - Flash Attention (PyTorch ≥ 2.0)
      - Weight tying (token embedding == lm_head)
      - LoRA fine-tuning support
      - Gradient checkpointing ready
      - from_pretrained / configure_optimizers helpers
    """

    def __init__(self, config: LLMConfig):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte  = nn.Embedding(config.vocab_size, config.n_embd),          # token emb
            wpe  = nn.Embedding(config.block_size, config.n_embd),          # pos emb
            drop = nn.Dropout(config.dropout),
            h    = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying (ref: Ofir Press & Lior Wolf 2016)
        self.transformer.wte.weight = self.lm_head.weight

        # Init weights
        self.apply(self._init_weights)
        # Scale residual projections (ref: GPT-2 paper)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    # -----------------------------------------------------------------------
    # Weight init
    # -----------------------------------------------------------------------

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # -----------------------------------------------------------------------
    # Parameter count
    # -----------------------------------------------------------------------

    def get_num_params(self, non_embedding: bool = True) -> int:
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    # -----------------------------------------------------------------------
    # Forward
    # -----------------------------------------------------------------------

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        device = idx.device
        B, T = idx.shape
        assert T <= self.config.block_size, (
            f"Sequence length {T} > block_size {self.config.block_size}"
        )

        pos = torch.arange(0, T, dtype=torch.long, device=device)

        tok_emb = self.transformer.wte(idx)   # (B, T, n_embd)
        pos_emb = self.transformer.wpe(pos)   # (T, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)

        for block in self.transformer.h:
            x = block(x)

        x = self.transformer.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )
        else:
            # Inference: only compute logits for the last token (efficiency)
            logits = self.lm_head(x[:, [-1], :])
            loss = None

        return logits, loss

    # -----------------------------------------------------------------------
    # Optimizer  (ref: nanoGPT configure_optimizers)
    # -----------------------------------------------------------------------

    def configure_optimizers(
        self,
        weight_decay: float,
        learning_rate: float,
        betas: Tuple[float, float],
        device_type: str,
    ) -> torch.optim.Optimizer:
        """AdamW with weight decay only on 2-D params (matrices, not biases/norms)."""
        decay_params    = [p for n, p in self.named_parameters() if p.requires_grad and p.dim() >= 2]
        no_decay_params = [p for n, p in self.named_parameters() if p.requires_grad and p.dim() < 2]

        optim_groups = [
            {"params": decay_params,    "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

        use_fused = (device_type == "cuda") and ("fused" in inspect.signature(torch.optim.AdamW).parameters)
        extra = {"fused": True} if use_fused else {}
        return torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra)

    # -----------------------------------------------------------------------
    # Generation  (ref: nanoGPT / HuggingFace generate)
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Autoregressive generation with temperature, top-k, top-p (nucleus),
        and repetition penalty.
        ref: HuggingFace transformers GenerationMixin
        """
        for _ in range(max_new_tokens):
            # Crop context to block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature   # (B, vocab_size)

            # Repetition penalty  (ref: Keskar et al. 2019)
            if repetition_penalty != 1.0:
                for b in range(idx.size(0)):
                    for token_id in set(idx[b].tolist()):
                        if logits[b, token_id] < 0:
                            logits[b, token_id] *= repetition_penalty
                        else:
                            logits[b, token_id] /= repetition_penalty

            # Top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # Top-p (nucleus) filtering  (ref: Holtzman et al. 2020)
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_idx_to_remove = cumulative_probs - F.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[sorted_idx_to_remove] = float("-inf")
                logits = torch.zeros_like(logits).scatter_(1, sorted_idx, sorted_logits)

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)

            if eos_token_id is not None and (next_token == eos_token_id).all():
                break

        return idx

    # -----------------------------------------------------------------------
    # LoRA helpers  (ref: Microsoft LoRA)
    # -----------------------------------------------------------------------

    def freeze_base_weights(self):
        """Freeze all non-LoRA parameters for parameter-efficient fine-tuning."""
        for name, param in self.named_parameters():
            if "lora_" not in name:
                param.requires_grad = False

    def unfreeze_all(self):
        for param in self.parameters():
            param.requires_grad = True

    def lora_parameters(self):
        return [p for n, p in self.named_parameters() if "lora_" in n]

    def merge_lora_weights(self):
        """Fold LoRA deltas into base weights for zero-overhead inference."""
        for module in self.modules():
            if isinstance(module, LoRALinear):
                module.merge_weights()

    # -----------------------------------------------------------------------
    # Pretrained loader  (ref: nanoGPT from_pretrained)
    # -----------------------------------------------------------------------

    @classmethod
    def from_pretrained(cls, model_type: str, override_args: Optional[dict] = None):
        """
        Load GPT-2 weights from HuggingFace.
        model_type: 'gpt2' | 'gpt2-medium' | 'gpt2-large' | 'gpt2-xl'
        """
        assert model_type in {"gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"}
        override_args = override_args or {}
        assert all(k == "dropout" for k in override_args), "Only dropout can be overridden."

        from transformers import GPT2LMHeadModel
        print(f"Loading weights from HuggingFace: {model_type}")

        config_args = {
            "gpt2":        dict(n_layer=12, n_head=12, n_embd=768),
            "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),
            "gpt2-large":  dict(n_layer=36, n_head=20, n_embd=1280),
            "gpt2-xl":     dict(n_layer=48, n_head=25, n_embd=1600),
        }[model_type]
        config_args["vocab_size"] = 50257
        config_args["block_size"] = 1024
        config_args["bias"] = True
        if "dropout" in override_args:
            config_args["dropout"] = override_args["dropout"]

        config = LLMConfig(**config_args)
        model  = cls(config)
        sd     = model.state_dict()
        sd_keys = [k for k in sd.keys() if not k.endswith(".attn.bias")]

        hf_model = GPT2LMHeadModel.from_pretrained(model_type)
        hf_sd = hf_model.state_dict()

        # HF uses Conv1D (transposed); we need to transpose those weights
        transposed = ["attn.c_attn.weight", "attn.c_proj.weight",
                      "mlp.c_fc.weight", "mlp.c_proj.weight"]
        hf_keys = [k for k in hf_sd.keys() if not k.endswith(".attn.masked_bias") and not k.endswith(".attn.bias")]
        assert len(hf_keys) == len(sd_keys), f"Mismatch: {len(hf_keys)} vs {len(sd_keys)}"

        for dst, src in zip(sd_keys, hf_keys):
            if any(src.endswith(t) for t in transposed):
                sd[dst].copy_(hf_sd[src].T)
            else:
                sd[dst].copy_(hf_sd[src])

        return model

    # -----------------------------------------------------------------------
    # Gradient checkpointing  (ref: lit-gpt)
    # -----------------------------------------------------------------------

    def enable_gradient_checkpointing(self):
        """Trade compute for memory during training."""
        from torch.utils.checkpoint import checkpoint

        def make_checkpointed(block):
            original_forward = block.forward
            def checkpointed_forward(x):
                return checkpoint(original_forward, x, use_reentrant=False)
            block.forward = checkpointed_forward

        for block in self.transformer.h:
            make_checkpointed(block)

    def __repr__(self):
        n = self.get_num_params()
        return (
            f"NanoLLM | {n/1e6:.1f}M params | "
            f"{self.config.n_layer}L {self.config.n_head}H {self.config.n_embd}D | "
            f"ctx={self.config.block_size} | LoRA={'on' if self.config.use_lora else 'off'}"
        )
