# RNP Bounded-Degree Dynamic Sparse Neural Networks (DSNN)

[![Zenodo Whitepaper DOI](https://img.shields.io/badge/Zenodo_DSNN-10.5281%2Fzenodo.%5BVASE--DSNN--DOI--ID%5D-blue)](https://doi.org/10.5281/zenodo.24506915)
[![Zenodo RNP Theory DOI](https://img.shields.io/badge/Zenodo_RNP_v2.0.2-10.5281%2Fzenodo.%5BVASE--RNP--DOI--ID%5D-blue)](https://doi.org/10.5281/zenodo.24231255)
[![Zenodo Community](https://img.shields.io/badge/Zenodo-Community_Archive-informational)](https://zenodo.org/communities/rnp-bounded-degree-dsnn)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)

Official reference implementation and reproducible verification benchmark for **Bounded-Degree Dynamic Sparse Neural Networks (DSNN)** grounded in the **Relational Network Permittivity (RNP)** framework.

---

## Overview

Standard dynamic sparse training algorithms (such as RigL or SET) typically enforce only a **global sparsity budget** ($E \le E_{\max}$). On modern SIMD/SIMT hardware (GPUs, TPUs) and in distributed graph engines, unconstrained local degree variance creates severe **load imbalance (warp stalls)**, non-deterministic memory access latency, and localized percolation bottlenecks.

This repository provides a PyTorch implementation of an **RNP-guided topology rewiring mechanism** that enforces a strict per-node degree cap ($k_i \le k_{\max}$) alongside a constitutive edge-permittivity tension balance, yielding:
* **Hardware-Predictable Execution:** Guaranteed $\mathcal{O}(k_{\max})$ bounded local memory footprint and elimination of heavy-tailed row-degree outliers.
* **Percolation-Safe Connectivity:** Maintains global graph connectivity above the critical percolation threshold ($u \ge u_c$) without dense fallback layers.
* **Direct Architectural Relevance:** Applicable to bounded-degree sparse attention / deterministic $\mathcal{O}(k_{\max})$ KV-cache scaling in Large Language Models (LLMs) and navigable small-world graph indexing (HNSW/DiskANN) in vector databases.

---

## Repository Structure

```text
.
├── cifar10_rnp_paper1_benchmark.py            # PyTorch benchmark comparing Dense, Global-Sparse, and RNP Bounded-Degree layers
├── cifar10_rnp_paper1_benchmark_outputv1.txt  # Raw execution log & hardware verification metrics
├── requirements.txt                           # Python dependencies
└── README.md                                  # Project documentation
