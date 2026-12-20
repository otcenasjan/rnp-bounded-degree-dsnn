# RNP Bounded-Degree Dynamic Sparse Neural Networks (DSNN)

[![Zenodo Whitepaper DOI](https://zenodo.org)](https://doi.org/10.5281/zenodo.24506915)
[![Zenodo RNP Theory DOI](https://zenodo.org)](https://doi.org/10.5281/zenodo.24861562)
[![Zenodo Community](https://shields.io)](https://zenodo.org/communities/rnp-sparse-architectures)
[![License: Apache 2.0 OR AGPL-3.0](https://shields.io)](LICENSE-APACHE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)

Official reference implementation and reproducible verification benchmark for **Bounded-Degree Dynamic Sparse Neural Networks (DSNN)** grounded in the **Relational Network Permittivity (RNP)** framework.

---

## Overview

Standard dynamic sparse training algorithms (such as RigL or SET) typically enforce only a **global sparsity budget** (\(E \le E_{\max}\)). On modern SIMD/SIMT hardware (GPUs, TPUs) and in distributed graph engines, unconstrained local degree variance creates severe **load imbalance (warp stalls)**, non-deterministic memory access latency, and localized percolation bottlenecks.

This repository provides a PyTorch implementation of an **RNP-guided topology rewiring mechanism** that enforces a strict per-node degree cap (\(k_i \le k_{\max}\)) alongside a constitutive edge-permittivity tension balance, yielding:

* **Hardware-Predictable Execution:** Guaranteed \(\mathcal{O}(k_{\max})\) bounded local memory footprint and elimination of heavy-tailed row-degree outliers.
* **Percolation-Safe Connectivity:** Maintains global graph connectivity above the critical percolation threshold (\(u \ge u_c\)) without dense fallback layers.
* **Direct Architectural Relevance:** Applicable to bounded-degree sparse attention / deterministic \(\mathcal{O}(k_{\max})\) KV-cache scaling in Large Language Models (LLMs) and navigable small-world graph indexing (HNSW/DiskANN) in vector databases.

## Verified CUDA Benchmark Results (NVIDIA T4 GPU)

### 1. Image Classification: CIFAR-10

Reference benchmark execution on `cuda` (NVIDIA T4, PyTorch, 5 epochs on CIFAR-10; full raw log in [`cifar10_rnp_paper1_benchmark_gpu_t4.txt`](cifar10_rnp_paper1_benchmark_gpu_t4.txt)):

| Model Regime | Active Parameters | Sparsity | Compression | Test Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Dense Baseline (Unbounded)** | 1,051,136 / 1,051,136 | 0.00% | 1.00× | **73.36%** |
| **RNP Balanced (\(k_{\max} = 1024\))** | 263,674 / 1,051,136 | 74.92% | 3.99× | **71.90%** |
| **RNP Extreme (\(k_{\max} = 32\))** | 8,512 / 1,051,136 | 99.19% | 123.49× | **64.58%** |

### 2. Long-Range Causal Attention: Passkey Retrieval (Needle-in-a-Haystack)

Evaluates long-distance memory retention across a 256-token sequence (`BLOCK_SIZE=256`, 4 layers, 4 heads, `EMBD=128`, 800 steps on NVIDIA T4 GPU; raw log in [`passkey_rnp_benchmark_gpu_t4.txt`](passkey_rnp_benchmark_gpu_t4.txt)). The secret 5-digit passkey is embedded >210 tokens before the query—strictly beyond the \(4 \times 32 = 128\) maximum multi-hop receptive field of Sliding Window Attention:

| Attention Regime | Degree Cap (\(k_{\max}\)) | Avg Active Keys / Token | Edge Reduction | Digit Accuracy | Exact 5-Digit Match |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dense Baseline (Full Causal)** | 256 (Unbounded) | 128.5 | 0.0% | 99.88% | 99.38% |
| **Sliding Window Baseline** | 32 | 30.1 | 76.6% | 9.75% | 0.00% |
| **RNP Bounded-Degree (Ours)** | **32** | **30.1** | **76.6%** | **99.97%** | **99.84%** |

### 3. Language Modeling Stability: WikiText-2 Subword (GPT-2 BPE)

Evaluates causal language modeling quality on WikiText-2 using GPT-2 BPE subword tokenization (`vocab_size=50,257`, `BLOCK_SIZE=256`, 4 layers, 4 heads, `EMBD=256`, 2,000 steps on NVIDIA T4 GPU; raw log in [`wikitext2_rnp_bpe_benchmark_gpu_t4.txt`](wikitext2_rnp_bpe_benchmark_gpu_t4.txt)). Demonstrates that enforcing a strict per-token degree cap (\(k_{\max}=32\)) preserves full dense language modeling perplexity:

| Attention Regime | Degree Cap (\(k_{\max}\)) | Avg Active Keys / Token | Edge Reduction | Validation Loss | Validation Perplexity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dense Baseline (Full Causal)** | 256 (Unbounded) | 128.5 | 0.0% | 6.7997 | 897.57 |
| **Sliding Window Baseline** | 32 | 30.1 | 76.6% | 6.7725 | 873.51 |
| **RNP Bounded-Degree (Ours)** | **32** | **30.1** | **76.6%** | **6.8010** | **898.72** |

> **Note on Execution Timing:** Reference attention benchmarks use PyTorch dense masking (`masked_fill` + `topk`) to verify exact mathematical equivalence and memory-budget behavior on standard hardware. Custom fused sparse CUDA/Triton kernels realizing \(\mathcal{O}(T \cdot k_{\max})\) wall-clock speedup and bounded KV-cache footprint are available for R&D and industrial collaboration.

## License

This project is dual-licensed under either of the following licenses, at your option:

* [Apache License, Version 2.0](LICENSE-APACHE)
* [GNU Affero General Public License v3.0](LICENSE-AGPL)

---

## Repository Structure

```text
.
├── cifar10_rnp_paper1_benchmark.py            # PyTorch benchmark comparing Dense, Global-Sparse, and RNP Bounded-Degree layers
├── cifar10_rnp_paper1_benchmark_output.txt    # Raw execution log & hardware verification metrics (CPU/reference)
├── cifar10_rnp_paper1_benchmark_gpu_t4.txt    # Raw execution log on NVIDIA T4 GPU (CIFAR-10)
├── passkey_rnp_benchmark.py                   # Long-range Passkey Retrieval (Needle-in-a-Haystack) causal attention benchmark
├── passkey_rnp_benchmark_gpu_t4.txt           # Raw execution log on NVIDIA T4 GPU (Passkey Retrieval: 99.84% vs 0.00% Sliding Window)
├── wikitext2_rnp_bpe_benchmark.py             # WikiText-2 subword (GPT-2 BPE) causal attention benchmark under k_max=32 cap
├── wikitext2_rnp_bpe_benchmark_gpu_t4.txt     # Raw execution log on NVIDIA T4 GPU (WikiText-2 BPE)
├── LICENSE-APACHE                             # Apache License, Version 2.0
├── LICENSE-AGPL                               # GNU Affero General Public License v3.0
├── requirements.txt                           # Python dependencies
└── README.md                                  # Project documentation
```
