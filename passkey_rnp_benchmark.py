#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR AGPL-3.0-only
# Copyright (c) 2026 Ján Otčenáš (GEEA R&D)

"""
Passkey Retrieval (Needle-in-a-Haystack) Bounded-Degree Attention Benchmark
===========================================================================
Demonstrates long-range memory retention under strict per-token degree caps:
  - A random 5-digit passkey is embedded near the start of a 256-token sequence
    filled with distractor text.
  - The model must retrieve the exact passkey at the end of the sequence.
  - Because max multi-hop receptive field of Sliding Window (4 layers x 32 = 128)
    is shorter than the sequence distance (~230 tokens), Sliding Window fails
    (random guessing ~10% per digit), whereas RNP Bounded-Degree Attention
    retrieves the passkey via dynamic long-range top-k links (~95-100%).

Dependencies:
  pip install torch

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
BATCH_SIZE = 64
BLOCK_SIZE = 256      # Total sequence length T
N_EMBD = 128          # Compact embedding dimension for fast convergence
N_HEAD = 4            # Number of attention heads
N_LAYER = 4           # 4 layers -> Sliding Window max theoretical reach = 4 * 32 = 128 tokens
DROPOUT = 0.0
LR = 1e-3
MAX_STEPS = 800       # ~1-2 min total on T4 GPU
EVAL_INTERVAL = 200
EVAL_BATCHES = 20
K_MAX = 32            # Strict degree cap per query token
LOCAL_FRAC = 0.75     # 24 local percolation backbone + 8 dynamic long-range links
PASSKEY_LEN = 5       # 5-digit secret code

torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==========================================
# 2. Synthetic Passkey Dataset Generator
# ==========================================
# Compact character vocabulary (ASCII printable subset)
CHARS = sorted(list(set(
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,;:-_()[]!?\n"
)))
STOI = {ch: i for i, ch in enumerate(CHARS)}
VOCAB_SIZE = len(CHARS)

FILLER_SENTENCES = [
    "The grass is green and the sky is blue during the afternoon. ",
    "Distributed systems require bounded memory and predictable latency. ",
    "Every node in the sparse graph maintains at most k active neighbors. ",
    "Signal propagation across long sequences depends on small world links. ",
]
FILLER_TOKENS = torch.tensor([STOI[c] for c in "".join(FILLER_SENTENCES)], dtype=torch.long)


def generate_passkey_batch(batch_size, block_size=BLOCK_SIZE):
    """
    Constructs sequences of exact length `block_size`:
      [Prefix + 'Passkey: XXXXX. '] + [Distractor Haystack] + ['Answer: XXXXX']
    The needle is placed in the first 30 tokens so distance to the answer > 210 tokens
    (strictly beyond the 4 * 32 = 128 receptive field of Sliding Window).
    """
    x_batch = torch.zeros((batch_size, block_size), dtype=torch.long)
    y_batch = torch.full((batch_size, block_size), -100, dtype=torch.long)  # Supervise only answer digits
    digit_positions = []

    digits_chars = "0123456789"
    for b in range(batch_size):
        # Generate random 5-digit passkey
        code_idx = torch.randint(0, 10, (PASSKEY_LEN,))
        code_str = "".join(digits_chars[i] for i in code_idx)

        needle_str = f"Secret passkey is {code_str}. "
        query_str = f"Recall secret passkey: {code_str}"

        needle_ids = [STOI[c] for c in needle_str]
        query_ids = [STOI[c] for c in query_str]

        # Random early offset (0..15) so position isn't completely static
        offset = int(torch.randint(0, 16, (1,)).item())
        prefix_ids = [STOI["."]] * offset

        haystack_len = block_size - len(prefix_ids) - len(needle_ids) - len(query_ids)
        start_fill = int(torch.randint(0, len(FILLER_TOKENS) - haystack_len, (1,)).item())
        haystack_ids = FILLER_TOKENS[start_fill : start_fill + haystack_len].tolist()

        seq = prefix_ids + needle_ids + haystack_ids + query_ids
        assert len(seq) == block_size

        seq_t = torch.tensor(seq, dtype=torch.long)
        x_batch[b] = seq_t

        # Autoregressive targets for the 5 passkey digits at the very end
        ans_start = block_size - PASSKEY_LEN
        for d in range(PASSKEY_LEN):
            pos = ans_start + d
            y_batch[b, pos - 1] = seq_t[pos]
        if b == 0:
            digit_positions = list(range(ans_start - 1, block_size - 1))

    return x_batch.to(DEVICE), y_batch.to(DEVICE), digit_positions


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
            core_mask = self.local_core_mask[:, :, :T, :T].expand(B, self.n_head, T, T)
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
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)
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
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class PasskeyGPT(nn.Module):
    def __init__(self, vocab_size, mode="dense", k_max=32, local_frac=0.75):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, N_EMBD)
        self.pos_emb = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks = nn.ModuleList([Block(mode, k_max, local_frac) for _ in range(N_LAYER)])
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, vocab_size, bias=False)

    def forward(self, idx, targets=None):
        B, T = idx.size()
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    def mean_attn_degree(self):
        return sum(b.attn.last_mean_degree for b in self.blocks) / len(self.blocks)


# ==========================================
# 4. Evaluation & Training Loop
# ==========================================
@torch.no_grad()
def evaluate_passkey(model):
    model.eval()
    total_digit_correct = 0
    total_digits = 0
    total_exact_match = 0
    total_samples = 0
    total_loss = 0.0

    for _ in range(EVAL_BATCHES):
        x, y, digit_pos = generate_passkey_batch(BATCH_SIZE)
        logits, loss = model(x, y)
        total_loss += loss.item()

        preds = logits[:, digit_pos, :].argmax(dim=-1)  # (B, PASSKEY_LEN)
        targets = y[:, digit_pos]                       # (B, PASSKEY_LEN)

        matches = (preds == targets)
        total_digit_correct += matches.sum().item()
        total_digits += targets.numel()
        total_exact_match += matches.all(dim=-1).sum().item()
        total_samples += BATCH_SIZE

    model.train()
    digit_acc = 100.0 * total_digit_correct / total_digits
    exact_acc = 100.0 * total_exact_match / total_samples
    return total_loss / EVAL_BATCHES, digit_acc, exact_acc


def train_regime(label, mode):
    print(f"\n[{label}] Starting Passkey training (mode={mode}, k_max={K_MAX if mode != 'dense' else BLOCK_SIZE})...")
    torch.manual_seed(SEED)
    model = PasskeyGPT(VOCAB_SIZE, mode=mode, k_max=K_MAX, local_frac=LOCAL_FRAC).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    t0 = time.time()
    for step in range(1, MAX_STEPS + 1):
        x, y, _ = generate_passkey_batch(BATCH_SIZE)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % EVAL_INTERVAL == 0 or step == MAX_STEPS:
            val_loss, digit_acc, exact_acc = evaluate_passkey(model)
            elapsed = time.time() - t0
            deg = model.mean_attn_degree()
            print(
                f"  Step {step:4d}/{MAX_STEPS} | Loss: {val_loss:.4f} | "
                f"Digit Acc: {digit_acc:6.2f}% | Exact 5-Digit Match: {exact_acc:6.2f}% | "
                f"Avg k/token: {deg:.1f} | Time: {elapsed:.1f}s"
            )

    val_loss, digit_acc, exact_acc = evaluate_passkey(model)
    return {
        "label": label,
        "loss": val_loss,
        "digit_acc": digit_acc,
        "exact_acc": exact_acc,
        "avg_deg": model.mean_attn_degree(),
        "time_s": time.time() - t0,
    }


def main():
    print("=" * 90)
    print(f"Passkey Retrieval (Needle-in-a-Haystack) RNP Benchmark | Device: {DEVICE}")
    print(f"BLOCK_SIZE={BLOCK_SIZE} | K_MAX={K_MAX} | LAYERS={N_LAYER} | HEADS={N_HEAD} | EMBD={N_EMBD}")
    print("=" * 90)

    results = []
    results.append(train_regime("1/3 Dense Baseline (Full Causal)", "dense"))
    results.append(train_regime(f"2/3 Sliding Window (k_max={K_MAX})", "sliding"))
    results.append(train_regime(f"3/3 RNP Bounded-Degree (k_max={K_MAX})", "rnp"))

    print("\n" + "=" * 90)
    print(f"{'ATTENTION REGIME':<36} | {'LOSS':>7} | {'DIGIT ACC':>9} | {'EXACT MATCH':>11} | {'AVG k/TOK':>9} | {'TIME [s]':>8}")
    print("-" * 90)
    for r in results:
        print(
            f"{r['label']:<36} | {r['loss']:7.4f} | {r['digit_acc']:8.2f}% | "
            f"{r['exact_acc']:10.2f}% | {r['avg_deg']:9.1f} | {r['time_s']:8.1f}"
        )
    print("=" * 90)


if __name__ == "__main__":
    main()
