---
layout: post
type: blog
title: "Quantization Tradeoffs in LLMs: The Unpacking Tax"
description: "How model quantization affects LLM inference latency and GPU cost: why 4-bit W4A16 wins at low batch, loses to native FP8 above Batch 64 due to SRAM unpacking tax, plus interactive H100 lab."
comments: true
mathjax: false
summary: "Quantizing a 70B LLM to 4-bit does not guarantee lower latency. Learn how SRAM dequantization ('Unpacking Tax') and batch size dictate whether W4A16 or native FP8 wins."
image: "/images/blog/quantization-unpacking.svg"
show_hero: true
executable_figure: true
last_modified_at: 2026-12-26
keywords: ["W4A16 vs FP8 quantization latency", "INT4 dequantization unpacking tax", "batch-size quantization crossover", "AWQ GPTQ Marlin kernel", "H100 Tensor Core roofline"]
---

Recently, I watched an experienced ML engineer spend three weeks quantizing a 70B-parameter Large Language Model (LLM) down to 4-bit precision to cut serving latency and GPU spend. The checkpoint shrank 4x on disk and passed accuracy checks, yet under live production traffic, P99 latency actually regressed.

The math behind the quantizer was sound, and the weights were undeniably smaller. The failure came from treating quantization as a disk-compression exercise while ignoring GPU roofline physics and the hidden cost of the **Unpacking Tax**. In this article, I explain why 4-bit weight-only quantization (`W4A16`) wins cleanly in mid-concurrency memory-bound regimes, why it can regress at both Batch 1 (without fused kernels) and Batch 64+ against native hardware `FP8`, and where quantizing the **KV cache** delivers an even bigger win on long contexts.

## Why Moving 4x Fewer Bytes Does Not Automatically Yield 4x Speed

During autoregressive text generation at low-to-moderate batch sizes, LLM serving is bottlenecked by High Bandwidth Memory (HBM) transfers rather than Tensor Core arithmetic. Decode step time approximates:

`Step Time ≈ Total Bytes Read from HBM / GPU HBM Bandwidth`

Moving a 70B model from FP16 (2 bytes per weight, ~140 GB total) to INT4 (0.5 bytes per weight, ~35 GB total) reduces memory bus traffic by 4x per generated token. On an NVIDIA H100 (3.35 TB/s HBM3 bandwidth), pure memory-transfer time drops from roughly 42 ms down to 10.5 ms - suggesting a near 4x speedup on paper.

The unspoken hardware catch is that GPU Tensor Cores do not natively execute mixed-precision `INT4 x FP16` matrix multiplications. Under **W4A16** quantization (4-bit weights multiplied against 16-bit activations, as used in AWQ and GPTQ), weights stream across HBM 4x faster, then must be **dequantized (unpacked and rescaled) back to FP16 inside on-chip SRAM registers** immediately before every matrix multiply. That bit-manipulation and type-conversion step consumes Arithmetic Logic Unit (ALU) cycles on every forward pass - the **Unpacking Tax**.

## Three Batch-Size Regimes on the GPU Roofline

Whether `W4A16` speeds up or slows down your service depends directly on your operational batch size relative to the GPU's compute-to-bandwidth ridge point:

1.  **Batch 1 (Single-Stream / Edge Serving):** Memory movement is strictly bandwidth-bound, so 4-bit weights save substantial HBM time - *provided* you run hardware-fused dequantization kernels such as **Marlin** or TensorRT-LLM's fused `W4A16` GEMV kernels. With naive, unfused PyTorch or generic `bitsandbytes` dequantize-then-matmul paths, kernel launch overhead and register unpacking stall execution and regularly make Batch-1 latency slower than FP16.
2.  **Batch 8 to 32 (Mid-Concurrency Sweet Spot):** The workload remains firmly memory-bandwidth-bound while offering enough parallel work per weight fetch to hide fused SRAM unpacking behind HBM transfers. In this regime, `W4A16` (AWQ / GPTQ with fused kernels) delivers its headline **2.5x to 3x throughput lift** and lets a 70B model fit onto fewer GPUs.
3.  **Batch 64+ (High-Concurrency Compute-Bound Crossover):** Once concurrent tokens per iteration cross roughly 48 to 64 on Hopper GPUs, arithmetic intensity rises into the **compute-bound** regime. Here HBM weight reads are already amortized across dozens of requests, so unpacking INT4 bits back into FP16 on every pass wastes precious compute cycles. **Native hardware `FP8` (`W8A8` on H100/B200)** wins cleanly above Batch 64 because Tensor Cores execute 8-bit floating-point matrix math directly with **zero unpacking tax** and double the FP16 Tensor Core FLOPs.

{% include executable-figure.html type="quantization-crossover" %}

## Choosing Calibration Methods: PTQ, QAT, and FP8 KV Cache

Once your batch-size regime tells you *which* precision format fits your hardware, choose the calibration strategy that preserves modeling quality:

*   **Post-Training Quantization (PTQ):** Compresses an already trained checkpoint using a small calibration set (typically 128 to 512 domain-representative prompts) with zero retraining. **AWQ (Activation-aware Weight Quantization)** protects the ~1% of salient weight channels associated with large activation magnitudes via per-channel scaling, consistently preserving reasoning quality better than basic round-to-nearest or uncalibrated **GPTQ** on outlier-heavy weights. **GGUF** remains ideal for CPU and Apple Silicon local serving rather than high-QPS H100 clusters.
*   **Quantization-Aware Training (QAT):** Inserts simulated rounding error ("fake quantization") during the final stages of post-training so weights adapt directly to 4-bit constraints. QAT recovers most of the accuracy lost under aggressive 4-bit PTQ on complex code and math tasks, but requires full access to training data and multi-GPU compute.
*   **The Sleeper Win - FP8 KV-Cache Quantization:** On 32K+ enterprise RAG contexts, dynamic KV-cache VRAM (not static model weights) caps your batch size. Quantizing the KV cache to `FP8` doubles concurrent sequence capacity immediately. One sharp failure mode to test on Llama-3 and Qwen-2.5 families: the first two and final two Transformer layers often carry large attention-sink outliers. Always calibrate per-head KV scaling factors on ~512 real production prompts (never generic WikiText), and keep boundary layers in FP16 if needle-in-a-haystack recall dips.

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

## Conclusion and Architectural Trade-offs

Quantize for your **operational batch size and target silicon**, never for checkpoint file size on disk. Before committing weeks to 4-bit compression, profile your serving engine at your true peak concurrency (not a synthetic Batch-1 laptop benchmark):

*   If peak traffic sits in the **Batch 8-32** band and GPU count is your main cost driver, deploy **AWQ `W4A16` with fused Marlin kernels** paired with [PagedAttention virtualized KV blocks](/pagedattention-vllm/).
*   If you run **Hopper/Blackwell clusters above Batch 64**, move straight to **native `FP8` weights and calibrated `FP8` KV cache** (explore the live Batch-64 crossover in the [GPU roofline and gross-margin simulator](/labs/gpu-roofline-margin-calculator/) and our [multi-GPU inference optimization guide](/advanced-llm-inference-optimization/)) to avoid paying the SRAM unpacking tax on every compute-bound iteration.
