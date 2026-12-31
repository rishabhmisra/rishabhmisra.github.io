---
layout: post
type: blog
title: "Quantization Tradeoffs in LLMs: The Unpacking Tax"
description: "How model quantization affects LLM inference latency and GPU cost: why 4-bit W4A16 wins at low batch, loses to native FP8 above Batch 64 due to SRAM unpacking tax, plus interactive H100 lab."
comments: true
mathjax: true
summary: "Quantizing a 70B LLM to 4-bit does not guarantee lower latency. Here is how SRAM dequantization ('Unpacking Tax') and batch size dictate whether W4A16 or native FP8 wins."
image: "/images/blog/quantization-unpacking.svg"
show_hero: true
executable_figure: true
last_modified_at: 2026-12-31
keywords: ["W4A16 vs FP8 quantization latency", "INT4 dequantization unpacking tax", "batch-size quantization crossover", "AWQ GPTQ Marlin kernel", "H100 Tensor Core roofline"]
---

Compressing a 70B-parameter Large Language Model (LLM) from 16-bit down to 4-bit weight-only precision (`W4A16`) shrinks checkpoint storage 4x on disk - yet under high-concurrency production traffic (`Batch >= 64` on Hopper GPUs), P99 decode latency routinely regresses by 18% to 28% relative to native 8-bit floating point (`FP8`).

The math behind the quantizer is sound, and the weights are undeniably smaller. The regression comes from treating quantization as a disk-compression exercise while ignoring GPU roofline physics and the hidden ALU cost of the **Unpacking Tax**. In this article, I derive why `W4A16` wins cleanly in mid-concurrency memory-bound regimes (`Batch 8-32`), why it loses at both `Batch 1` (without fused kernels) and `Batch 64+` against native hardware `FP8`, and where quantizing the **KV cache** delivers a larger capacity gain on 32K+ contexts.

## Why Moving 4x Fewer Bytes Does Not Automatically Yield 4x Speed

During autoregressive text generation, per-token decode step time across active parameter count $P$ at batch size $B$ and context length $S$ is governed by the slower of High Bandwidth Memory (HBM) reads and on-chip compute plus SRAM bit-unpacking:

<div>$$T_{\text{step}}(B) \approx \max\!\left( \frac{P \cdot b_w + B \cdot S \cdot b_{\text{kv}}}{\beta_{\text{HBM}}},\; \frac{2 B P + B \cdot \phi_{\text{unpack}}(b_w)}{\Phi_{\text{TC}}} \right)$$</div>

Moving a 70B model from `FP16` (`b_w = 2` bytes/weight, ~140 GB total) to `INT4` (`b_w = 0.5` bytes/weight, ~35 GB total) reduces HBM weight traffic 4x per generated token. On an NVIDIA H100 (`3.35 TB/s` peak HBM3 bandwidth), raw single-GPU weight-transfer time drops from ~41.8 ms down to ~10.4 ms - suggesting a near 4x speedup on paper.

The hardware catch is the term $\phi_{\text{unpack}}(b_w)$: GPU Tensor Cores do not execute mixed-precision `INT4 x FP16` matrix multiplications natively. Under **W4A16** quantization (4-bit weights multiplied against 16-bit activations, as used in AWQ and GPTQ), weights stream across HBM 4x faster, then must be **dequantized (unpacked and rescaled) back to FP16 inside on-chip SRAM registers** immediately before every matrix multiply. That bit-shifting and scale-multiplication step consumes ALU cycles on every forward pass - the **Unpacking Tax**.

## Three Batch-Size Regimes on the GPU Roofline

Whether `W4A16` accelerates or slows a serving pool depends directly on operational batch size relative to the GPU's compute-to-bandwidth ridge point:

1.  **Batch 1 (Single-Stream / Edge Serving):** Memory movement is strictly bandwidth-bound, so 4-bit weights save substantial HBM time - *provided* the runtime dispatches hardware-fused dequantization kernels such as **Marlin** or TensorRT-LLM fused `W4A16` GEMV kernels. With naive, unfused PyTorch or generic `bitsandbytes` dequantize-then-matmul paths, kernel launch overhead and register unpacking stall execution and regularly make Batch-1 latency slower than `FP16`.
2.  **Batch 8 to 32 (Mid-Concurrency Sweet Spot):** The workload remains firmly memory-bandwidth-bound while offering enough parallel work per weight fetch to hide fused SRAM unpacking behind HBM transfers. In this regime, `W4A16` (AWQ / GPTQ with fused kernels) delivers its headline **2.5x to 3x throughput lift** and lets a 70B model fit onto fewer GPUs.
3.  **Batch 64+ (High-Concurrency Compute-Bound Crossover):** Once concurrent tokens per iteration cross roughly 48 to 64 on Hopper GPUs, arithmetic intensity rises into the **compute-bound** regime. Here HBM weight reads are already amortized across dozens of requests, so unpacking INT4 bits back into FP16 on every pass wastes precious compute cycles. **Native hardware `FP8` (`W8A8` on H100/B200)** wins cleanly above Batch 64 because Tensor Cores execute 8-bit floating-point matrix math directly with **zero unpacking tax** and double the FP16 Tensor Core FLOPs.

{% include executable-figure.html type="quantization-crossover" %}

## Choosing Calibration Methods: PTQ, QAT, and FP8 KV Cache

Once the batch-size regime establishes *which* precision format fits target silicon, choose the calibration strategy that preserves modeling quality:

*   **Post-Training Quantization (PTQ):** Compresses an already trained checkpoint using a small calibration set (typically 128 to 512 domain-representative prompts) with zero retraining. **AWQ (Activation-aware Weight Quantization)** protects the ~1% of salient weight channels associated with large activation magnitudes via per-channel scaling, preserving reasoning quality better than round-to-nearest or uncalibrated **GPTQ** on outlier-heavy weights. **GGUF** remains suited for CPU and Apple Silicon local serving rather than high-QPS H100 clusters.
*   **Quantization-Aware Training (QAT):** Inserts simulated rounding error ("fake quantization") during the final stages of post-training so weights adapt directly to 4-bit constraints. QAT recovers most of the accuracy lost under aggressive 4-bit PTQ on complex code and math tasks, at the cost of training-data access and multi-GPU post-training hours.
*   **The Sleeper Win - FP8 KV-Cache Quantization:** On 32K+ enterprise RAG contexts, dynamic KV-cache VRAM (not static model weights) caps active batch size. Quantizing the KV cache to `FP8` doubles concurrent sequence capacity immediately. One sharp failure mode to test on Llama and Qwen families: the first two and final two Transformer layers carry large attention-sink outliers. Calibrate per-head KV scaling factors on ~512 real production prompts (never generic WikiText), and keep boundary layers in `FP16` if needle-in-a-haystack recall dips.

<div tabindex="0" role="region" aria-labelledby="quant-table-caption" class="table-wrapper">
  <table>
    <caption id="quant-table-caption" class="visually-hidden">Comparison of LLM quantization formats across operational batch sizes, unpacking overhead, and hardware fit</caption>
    <thead>
      <tr>
        <th scope="col">Precision and method</th>
        <th scope="col">Dominant hardware regime</th>
        <th scope="col">Latency and throughput impact</th>
        <th scope="col">Recommended production fit</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row">FP16 / BF16 baseline</th>
        <td>HBM bandwidth (2 bytes/param)</td>
        <td>Zero unpacking tax; highest VRAM cost</td>
        <td>Accuracy reference or memory-abundant clusters</td>
      </tr>
      <tr>
        <th scope="row">W4A16 (AWQ / GPTQ) at Batch 1</th>
        <td>Memory-bound, sensitive to kernel fusion</td>
        <td>Faster with Marlin fused kernels; regresses if unfused</td>
        <td>VRAM-constrained single-GPU serving with fused kernels</td>
      </tr>
      <tr>
        <th scope="row">W4A16 (AWQ / GPTQ) at Batch 8-32</th>
        <td>Memory-bound; 4x HBM cut amortized</td>
        <td>2.5x-3x throughput gain over FP16</td>
        <td>Mid-QPS multi-tenant APIs minimizing GPU count</td>
      </tr>
      <tr>
        <th scope="row">Native FP8 (W8A8) at Batch 64+</th>
        <td>Compute-bound (native Hopper Tensor Cores)</td>
        <td>Zero unpacking tax; beats W4A16 at high concurrency</td>
        <td>High-QPS H100/B200 production fleets</td>
      </tr>
      <tr>
        <th scope="row">FP8 KV cache + QAT weights</th>
        <td>Long-context VRAM &amp; quality bound</td>
        <td>2x concurrent long-context capacity; top 4-bit fidelity</td>
        <td>32K+ enterprise RAG with production-prompt calibration</td>
      </tr>
    </tbody>
  </table>
</div>

## When NOT to Use 4-Bit Quantization: Negative Crossover &amp; Decision Matrix

Weight-only 4-bit compression (`W4A16`) is not a universal cost reducer: once continuous batching pushes operational concurrency past `Batch ~58-64` on Hopper or Blackwell GPUs, or when compact `1B-8B` models execute brittle SQL/code synthesis, 4-bit PTQ harms either throughput or task accuracy. Verify the exact crossover batch on target GPU SKUs in the [GPU Roofline and Margin Simulator](/labs/gpu-roofline-margin-calculator/).

| Operating Regime | Fragile Default | Production Architecture | Measured Latency / Cost Impact |
| :--- | :--- | :--- | :--- |
| High-QPS Hopper/Blackwell pool (`Batch >= 64` active streams) | `W4A16` AWQ/GPTQ weight-only `INT4` | Native hardware `W8A8` `FP8` weights + calibrated `FP8` KV | Eliminates SRAM unpacking tax; 18%-28% higher tok/s at higher accuracy |
| Compact `1B-8B` models on strict SQL, math, or JSON tool calls | Aggressive 4-bit PTQ calibrated on generic web text | Native `FP8` (or `BF16`, only 8-16 GB total weights) | Preserves 3-7 pt schema/SQL pass rate where small models fit 1 GPU easily |
| Single-stream `Batch 1` without Marlin / TensorRT-LLM kernels | Unfused `bitsandbytes` `NF4`/`INT4` dequant-then-GEMM | Fused Marlin `W4A16` kernel or native `FP8` | Avoids 1.4x-2.1x Batch-1 latency regression from unfused kernel launches |
| 64K-128K RAG with uncalibrated global KV quantization | Uniform per-tensor `INT4`/`FP8` KV across all 80 layers | Per-head calibrated `FP8` KV keeping first/last 2 layers in `BF16` | Doubles KV capacity while preventing 15%-25% boundary-layer recall drop |

## Conclusion and Architectural Trade-offs

Quantize for **operational batch size and target silicon**, never for checkpoint file size on disk. Before committing weeks to 4-bit compression, profile the serving engine at peak production concurrency rather than a synthetic Batch-1 benchmark:

*   When peak traffic sits in the **Batch 8-32** band and GPU count is the primary cost driver, deploy **AWQ `W4A16` with fused Marlin kernels** paired with [PagedAttention virtualized KV blocks](/pagedattention-vllm/).
*   When operating **Hopper/Blackwell clusters above Batch 64**, move straight to **native `FP8` weights and calibrated `FP8` KV cache** (explore the live Batch-64 crossover in the [GPU roofline and gross-margin simulator](/labs/gpu-roofline-margin-calculator/) and our [multi-GPU inference optimization guide](/advanced-llm-inference-optimization/)) to avoid paying the SRAM unpacking tax on every compute-bound iteration.
