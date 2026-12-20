#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR AGPL-3.0-only
# Copyright (c) 2026 Ján Otčenáš (GEEA R&D)

"""
WikiText-2 Bounded-Degree Attention Benchmark (BPE / GPT-2 Tokenizer)
====================================================================
Compares three causal self-attention topologies under identical
architecture, optimizer, and training steps using subword BPE tokenization:
  1. Dense Baseline (full causal context, block_size=256)
  2. Sliding Window Baseline (strict local degree cap k_max=32)
  3. RNP Bounded-Degree Attention (strict degree cap k_max=32:
     local percolation backbone + dynamic long-range top-k links)

Dependencies:
  pip install torch datasets tiktoken

License: Apache-2.0 OR GNU AGPL-3.0
Author: Ján Otčenáš (GEEA R&D)
"""

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 1. Experiment Configuration
# ==========================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
BATCH_SIZE = 32
BLOCK_SIZE = 256      # 256 BPE tokens (~1,000-1,200 characters of semantic context)
N_EMBD = 256          # Embedding dimension
N_HEAD = 4            # Number of attention heads
N_LAYER = 4           # Number of Transformer blocks
DROPOUT = 0.1
LR = 5e-4
MAX_STEPS = 2000      # ~6-10 min total on T4 GPU
EVAL_INTERVAL = 200
EVAL_ITERS = 40
K_MAX = 32            # Strict degree cap per query token
LOCAL_FRAC = 0.75     # 24 local percolation backbone + 8 dynamic long-range links

torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==========================================
# 2. Load & Tokenize WikiText-2 (BPE GPT-2)
# ==========================================
def load_wikitext2_bpe():
    """
    Loads WikiText-2 and encodes it with GPT-2 BPE tokenizer (`tiktoken`).
    Subword tokenization exposes paragraph-level semantic dependencies
    beyond short local windows.
    """
    try:
        import tiktoken
    except ImportError as e:
        raise RuntimeError(
            "Missing `tiktoken`. Install via: pip install -q tiktoken"
        ) from e

    try:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
        train_text = "\n".join(ds["train"]["text"])
        val_text = "\n".join(ds["validation"]["text"])
    except Exception as e:
        raise RuntimeError(
            "Failed to load WikiText-2. Install via: pip install -q datasets\n"
            f"Original error: {e}"
        ) from e

    enc = tiktoken.get_encoding("gpt2")
    train_ids = enc.encode_ordinary(train_text)
    val_ids = enc.encode_ordinary(val_text)

    train_data = torch.tensor(train_ids, dtype=torch.long)
    val_data = torch.tensor(val_ids, dtype=torch.long)
    vocab_size = enc.n_vocab  # 50257
    return train_data, val_data, vocab_size


def get_batch(data_tensor):
    ix = torch.randint(len(data_tensor) - BLOCK_SIZE - 1, (BATCH_SIZE,))
    x = torch.stack([data_tensor[i : i + BLOCK_SIZE] for i in ix])
    y = torch.stack([data_tensor[i + 1 : i + BLOCK_SIZE + 1] for i in ix])
    return x.to(DEVICE), y.to(DEVICE)


# ==========================================
# 3. Attention Layers (Dense, Sliding, RNP)
# ==========================================
class BoundedDegreeCausalAttention(nn.Module):
    def __init__(self, mode="dense", k_max=32, local_frac=0.75):
        super().__init__()
        assert N_EMBD % N_HEAD == 0
        self.mode = mode
        self.k_max = k_max
        self.n_head = N_HEAD
        self.head_dim = N_EMBD // N_HEAD
        self.local_window = max(1, int(k_max * local_frac))
        self.dyn_k = max(0, k_max - self.local_window)

        self.c_attn = nn.Linear(N_EMBD, 3 * N_EMBD, bias=False)
        self.c_proj = nn.Linear(N_EMBD, N_EMBD, bias=False)
        self.attn_dropout = nn.Dropout(DROPOUT)
        self.resid_dropout = nn.Dropout(DROPOUT)

        mask = torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, BLOCK_SIZE, BLOCK_SIZE))

        idx = torch.arange(BLOCK_SIZE)
        dist = idx[:, None] - idx[None, :]
        sliding_mask = (dist >= 0) & (dist < self.k_max)
        local_core_mask = (dist >= 0) & (dist < self.local_window)
        self.register_buffer("sliding_mask", sliding_mask.view(1, 1, BLOCK_SIZE, BLOCK_SIZE))
        self.register_buffer("local_core_mask", local_core_mask.view(1, 1, BLOCK_SIZE, BLOCK_SIZE))

        self.last_mean_degree = float(BLOCK_SIZE)

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(N_EMBD, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        causal = self.causal_mask[:, :, :T, :T]

        if self.mode == "dense":
            att = att.masked_fill(~causal, float("-inf"))
            self.last_mean_degree = float((T + 1) / 2.0)

        elif self.mode == "sliding":
            s_mask = self.sliding_mask[:, :, :T, :T]
            att = att.masked_fill(~s_mask, float("-inf"))
            self.last_mean_degree = float(s_mask.float().sum(dim=-1).mean().item())

        elif self.mode == "rnp":
            # 1) Local percolation backbone
            core_mask = self.local_core_mask[:, :, :T, :T].expand(B, self.n_head, T, T)

            # 2) Dynamic long-range bounded top-k links
            if self.dyn_k > 0:
                far_valid = causal & (~core_mask)
                far_scores = att.masked_fill(~far_valid, float("-inf"))

                k_pick = min(self.dyn_k, T)
                top_vals, top_idx = torch.topk(far_scores, k=k_pick, dim=-1)

                dyn_mask = torch.zeros_like(core_mask)
                dyn_mask.scatter_(-1, top_idx, torch.isfinite(top_vals))
                final_mask = core_mask | dyn_mask
            else:
                final_mask = core_mask

            att = att.masked_fill(~final_mask, float("-inf"))
            self.last_mean_degree = float(final_mask.float().sum(dim=-1).mean().item())

        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y


class Block(nn.Module):
    def __init__(self, mode, k_max, local_frac):
        super().__init__()
        self.ln1 = nn.LayerNorm(N_EMBD)
        self.attn = BoundedDegreeCausalAttention(mode=mode, k_max=k_max, local_frac=local_frac)
        self.ln2 = nn.LayerNorm(N_EMBD)
        self.mlp = nn.Sequential(
            nn.Linear(N_EMBD, 4 * N_EMBD),
            nn.GELU(),
            nn.Linear(4 * N_EMBD, N_EMBD),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab_size, mode="dense", k_max=32, local_frac=0.75):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, N_EMBD)
        self.pos_emb = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.drop = nn.Dropout(DROPOUT)
        self.blocks = nn.ModuleList([Block(mode, k_max, local_frac) for _ in range(N_LAYER)])
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, vocab_size, bias=False)
        # Weight tying for compact BPE vocabulary efficiency
        self.head.weight = self.tok_emb.weight

    def forward(self, idx, targets=None):
        B, T = idx.size()
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def mean_attn_degree(self):
        return sum(b.attn.last_mean_degree for b in self.blocks) / len(self.blocks)


# ==========================================
# 4. Evaluation & Training Loop
# ==========================================
@torch.no_grad()
def estimate_loss(model, val_data):
    model.eval()
    losses = torch.zeros(EVAL_ITERS)
    for k in range(EVAL_ITERS):
        x, y = get_batch(val_data)
        _, loss = model(x, y)
        losses[k] = loss.item()
    model.train()
    mean_loss = losses.mean().item()
    ppl = math.exp(min(mean_loss, 20.0))
    return mean_loss, ppl


def train_regime(label, mode, train_data, val_data, vocab_size):
    print(f"\n[{label}] Starting training (mode={mode}, k_max={K_MAX if mode != 'dense' else BLOCK_SIZE})...")
    torch.manual_seed(SEED)
    model = MiniGPT(vocab_size, mode=mode, k_max=K_MAX, local_frac=LOCAL_FRAC).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    t0 = time.time()
    best_val_loss = float("inf")
    best_val_ppl = float("inf")

    for step in range(1, MAX_STEPS + 1):
        x, y = get_batch(train_data)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % EVAL_INTERVAL == 0 or step == MAX_STEPS:
            val_loss, val_ppl = estimate_loss(model, val_data)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_ppl = val_ppl
            elapsed = time.time() - t0
            deg = model.mean_attn_degree()
            print(
                f"  Step {step:4d}/{MAX_STEPS} | Train Loss: {loss.item():.4f} | "
                f"Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f} | "
                f"Avg k/token: {deg:.1f} | Time: {elapsed:.1f}s"
            )

    return {
        "label": label,
        "val_loss": best_val_loss,
        "val_ppl": best_val_ppl,
        "avg_deg": model.mean_attn_degree(),
        "time_s": time.time() - t0,
    }


def main():
    print("=" * 82)
    print(f"WikiText-2 RNP Bounded-Degree BPE Benchmark | Device: {DEVICE}")
    print(f"BLOCK_SIZE={BLOCK_SIZE} | K_MAX={K_MAX} | LAYERS={N_LAYER} | HEADS={N_HEAD} | EMBD={N_EMBD}")
    print("=" * 82)

    train_data, val_data, vocab_size = load_wikitext2_bpe()
    print(f"Dataset loaded: train={len(train_data):,} tokens | val={len(val_data):,} tokens | vocab={vocab_size}")

    results = []
    results.append(train_regime("1/3 Dense Baseline (Full Causal)", "dense", train_data, val_data, vocab_size))
    results.append(train_regime(f"2/3 Sliding Window (k_max={K_MAX})", "sliding", train_data, val_data, vocab_size))
    results.append(train_regime(f"3/3 RNP Bounded-Degree (k_max={K_MAX})", "rnp", train_data, val_data, vocab_size))

    print("\n" + "=" * 82)
    print(f"{'ATTENTION REGIME':<38} | {'VAL LOSS':>8} | {'VAL PPL':>8} | {'AVG k/TOK':>9} | {'TIME [s]':>8}")
    print("-" * 82)
    for r in results:
        print(
            f"{r['label']:<38} | {r['val_loss']:8.4f} | {r['val_ppl']:8.2f} | "
            f"{r['avg_deg']:9.1f} | {r['time_s']:8.1f}"
        )
    print("=" * 82)


if __name__ == "__main__":
    main()
