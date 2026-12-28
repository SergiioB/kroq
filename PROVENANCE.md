# Clean-Room Provenance & Prior-Art Attribution (`KroQ v1.0`)

**License:** Apache License, Version 2.0 (`SPDX-License-Identifier: Apache-2.0`)

## 1. Clean-Room Engineering Boundary

Every file in this repository — including the normative specification ([`docs/FORMAT_SPEC.md`](docs/FORMAT_SPEC.md)), C11 reference codec ([`csrc/`](csrc/)), Intel Xe2 OpenCL kernels ([`kernels/xe2/`](kernels/xe2/)), NVIDIA CUDA kernels ([`kernels/cuda/`](kernels/cuda/)), Python quantizer & CLI tools ([`python/kroq/`](python/kroq/)), downstream evaluation harness ([`eval/`](eval/)), and Lean 4 formal proofs ([`proofs/`](proofs/)) — was authored clean-room under Apache-2.0.

Specifically, **this repository contains zero code** copied, derived, or vendored from any `MITNC-1.0`, GPL, LGPL, AGPL, or proprietary/non-commercial package.

## 2. Prior Art & Algorithmic Lineage

KroQ builds on and gratefully acknowledges the open research literature and systems engineering community that established modern trellis and incoherence-processed quantization:

| Lineage | Attribution | Relationship to KroQ v1.0 |
|---|---|---|
| **Incoherence Processing (QuIP#)** | Tseng et al., *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks* (ICML 2024) | Establishes randomized Hadamard incoherence preprocessing (`H · diag(s)`); KroQ extends this to 2-sided `H_128`/`H_16` rotation with Lever F sign refinement and formal Lean 4 proofs (`LoRAFusion.lean`). |
| **Trellis-Coded Quantization (QTIP)** | Tseng et al., *QTIP: Quantization with Trellises and Incoherence Processing* (NeurIPS 2024) | Establishes LUT-free/compute-generated trellis codebooks and Viterbi trellis encoding for LLM weights. |
| **ExLlamaV3 `mul1` & `16×16` MMA Tile Layout** | turboderp, *ExLlamaV3* (MIT) | KroQ adopts the interoperable `mul1` LCG multiplier (`0x83DCD12D`) byte-sum hash family and the `16×16` MMA tile permutation (`perm_a` / `perm_i`) for clean GPU register mapping, while specifying a clean-room `cubic_warp` Horner codebook, `0x3600` zero-SLM INT8 transcoding, fractional `1/8` & `1/16` bpw Bresenham packing, and `KRQ1`/`KRZ1` headers. |
| **LDLQ / GPTQ** | Frantar et al., *GPTQ* (ICLR 2023); Chee et al., *QuIP* (NeurIPS 2023) | Establishes Hessian-guided sequential error-feedback weight quantization (`H_x = E[x x^T]`). |
| **Fisher-Aware 2-Sided Quantization (FITQ)** | Fisher-Information-weighted quantization literature | Motivates pairing input Hessians (`H_x`) with output-channel Fisher sensitivity (`D_y`) for heterogeneous layer bit-allocation (`MCKP`) and per-row scaling. |

## 3. Independently Engineered Components

| Component | Description | Verification |
|---|---|---|
| **`KRQ1` / `KRZ1` Wire Container** | 48-byte fail-closed linear & Zipf-MCKP headers with optional read-only legacy compatibility (`XEV4` / `XEZ4`) | `csrc/test_kroq_ref.c`, `csrc/kroq_verify_cpp20.cpp`, `tests/test_kroq.py`, `proofs/FracRateAndNVMe.lean` |
| **Bresenham `1/8` & `1/16` bpw Grid** | Periodicity-8 `mask16` fractional bit-advance schedule across all 57 standard rates (`1.5000..5.0000 bpw`, extended to `6.0000 bpw`) | `proofs/FracRateAndNVMe.lean` (`21` theorems, `0 sorry`) |
| **`cubic_warp` Trellis Codebook (`B=16/18`)** | Exact IEEE-754 binary16 Horner polynomial (`0x3B95`, `0x24D9`) with pure-integer 0-ULP C11 & Python reference | `csrc/golden_vectors.json` (`10/10` SHA-256 digests) |
| **Zero-SLM `0x3600` FP16 → INT8** | Folded binary16 bias (`0x3600 = 0.375h`) mapping all 1,021 `bsum` values strictly into `[0x3581, 0x367F]` (`[-127, +127]`, zero clamp, zero SLM) | `proofs/XeTrellisV4ZeroClamp.lean` (`37` theorems, exhaustive kernel-`decide`) |
| **FP32 `0x4B400000` `A8` / `k8v4`** | Even-binade magic bias (`1.5 * 2^23`) preserving IEEE RNE tie-breaking parity with explicit refutation of `0x4B000000` | `proofs/FP32MagicBias.lean` (`25` theorems, `0 sorry`) |
| **2-Sided Kronecker-Fisher + `H_128`/`H_16` + LoRA Fusion** | Symmetric involutive Sylvester Hadamard transforms & zero-error rotated-space LoRA double-fusion | `proofs/LoRAFusion.lean` (`42` theorems) + `proofs/XeFITQ_Unified_Proof.lean` (`209` theorems) |
| **`4 KiB` NVMe `io_uring` MoE Slab** | Metadata separation eliminating `3,988 B/expert` `O_DIRECT` pad waste across all 57 fractional rates | `proofs/FracRateAndNVMe.lean` (`glm53_raw_payload_mod_4096_all_rates`) |

## 4. Automated Hygiene Guarantees

[`scripts/verify_all.sh`](scripts/verify_all.sh) continuously enforces:
- Zero secrets, API keys, Hugging Face tokens, private IP addresses, or personal emails.
- Zero local machine hostnames or personal filesystem paths in source, docs, receipts, or proofs.
- Zero `MITNC-1.0` / non-commercial references in all source directories.
- `SPDX-License-Identifier: Apache-2.0` headers on all source files and zero broken local Markdown links.
- Zero `sorry`, `admit`, `native_decide`, or custom axioms across all 5 Lean 4 proof modules (`334` theorems).
