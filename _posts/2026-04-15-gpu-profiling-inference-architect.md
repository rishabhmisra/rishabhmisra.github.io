---
layout: post
type: blog
title: "From AI Enthusiast to Inference Architect: Mastering GPU Profiling"
comments: true
mathjax: true
summary: "Derive the H100's 295 FLOPs/Byte roofline ridge point and apply four concrete hardware profiling tests to move beyond prompt chaining into production AI systems."
image: "/images/blog/gpu-roofline.svg"
show_hero: true
last_modified_at: 2026-12-31
keywords: ["GPU roofline model LLM inference", "H100 295 FLOPs per byte ridge point", "arithmetic intensity prefill vs decode", "Nsight Systems PyTorch profiler", "LLM inference cost and gross margin"]
---

Roughly 90% of engineers building with AI today work exclusively at the application wrapper layer - wiring API prompts, tool frameworks, and retrieval scripts. Fewer than 10% possess the systems depth required to keep a 70B foundation model or generative recommender fast and economically viable at 10,000 QPS.

Having built production ML platforms across Amazon, Twitter, Attentive, and Atlassian - and interviewed more than 500 senior ML candidates - I see one habit consistently separate application builders from **Inference Architects**: they stop guessing from wrapper abstractions and start profiling the underlying hardware. Prompt phrasing will not rescue a serving cluster burning \$50,000 a month while P99 latency stalls past 3 seconds. Below are the four diagnostic tests that determine whether a stack is engineered for real production load.

## 1. The Roofline Physics Test (Arithmetic Intensity)

Why does an NVIDIA H100 sit over 99% compute-idle during single-stream `Batch 1` text generation (~97% idle even at `Batch 8`)? The answer comes straight from the **roofline ridge point** - the ratio of peak compute throughput to memory bandwidth:

<div>$$\text{Ridge Point} = \frac{989\text{ TFLOPS (FP16 Tensor Core)}}{3.35\text{ TB/s (HBM3 Bandwidth)}} \approx 295\text{ FLOPs / Byte}$$</div>

To keep an H100's Tensor Cores saturated, every byte fetched from High Bandwidth Memory (HBM) must drive roughly 295 floating-point operations. During Batch-1 autoregressive decoding of a 70B `FP16` model, generating a single token executes roughly $2 \times 70\text{B} = 140\text{ GFLOPs}$ while reading **140 GB** of model weights across HBM - an arithmetic intensity of just **1.0 FLOP / Byte** (`295x` below the ridge point, or ~0.34% of peak `FP16` Tensor Core capacity). Until effective concurrency per weight read rises, buying higher-FLOP accelerators barely moves decode latency.

## 2. The Memory-State Test (KV-Cache Virtualization)

Computing a service's per-request KV-cache footprint explains immediately how allocation policy triggers Out-Of-Memory crashes when half the GPU appears free. As derived in the [KV cache breakdown](/kv-cache-silent-killer/), storing `FP16` Key and Value vectors on a 70B GQA model consumes ~328 KB per token (~2.68 GB per 8K-token prompt). Under legacy contiguous pre-allocation, worst-case length reservations strand 50% to 60% of VRAM in empty holes.

An Inference Architect pairs **PagedAttention** virtual block tables (dropping internal fragmentation under 4% and enabling hash-addressed prefix sharing) with workload-profiled `block_size` (`16` or `32` tokens) and calibrated `FP8` KV-cache quantization on 32K+ contexts.

## 3. The Precision-vs-Batch Test (The Unpacking Tax)

Quantizing a 70B model from `FP16` down to `INT4` (`W4A16`) can make P99 latency *worse* at both ends of the concurrency curve. Because GPUs cannot execute `INT4 x FP16` matrix multiplies natively, weights must be unpacked back into `FP16` inside SRAM registers before every matmul.

*   **At Batch 1 without fused kernels:** Unpacking overhead and launch latency eat the HBM bandwidth savings.
*   **At Batch 8-32 with fused Marlin kernels:** The GPU is firmly memory-bound, so moving 4x fewer bytes yields a clean 2.5x to 3x throughput jump.
*   **Above Batch 64 on Hopper GPUs:** Compute overtakes bandwidth, so repeated `INT4` unpacking stalls ALUs and **native hardware `FP8` (`W8A8`)** wins decisively with zero unpacking overhead.

## 4. The Iteration-Scheduling Test (Tail Latency Under Mixed Load)

Protecting 500 active text streams when one user uploads a high-resolution screenshot or 12K-token PDF is an iteration-scheduling problem. A single dense image expands into 1,500 to 2,048 visual patch tokens; executing that compute-bound prefill as one unchunked 850 ms block inside a shared continuous batch freezes every memory-bound chat stream waiting on an 18 ms decode step.

Production inference architectures isolate tail latency via **Chunked Prefill** (slicing heavy prefills into 256-token chunks with `max_num_batched_tokens` tuned around `1024-2048` on H100s), **disaggregated prefill/decode pools** at higher QPS, and **$\alpha$- and batch-gated Speculative Decoding** (automatically turning speculation off below acceptance rate $\alpha \approx 0.45$ or above queue depth ~32).

<div tabindex="0" role="region" aria-labelledby="gpu-prof-table-caption" class="table-wrapper">
  <table>
    <caption id="gpu-prof-table-caption" class="visually-hidden">Four-pillar LLM inference architect profiling diagnostic matrix</caption>
    <thead>
      <tr>
        <th scope="col">Diagnostic pillar</th>
        <th scope="col">Core metric to profile</th>
        <th scope="col">Production failure symptom</th>
        <th scope="col">Architectural lever</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row">1. Roofline physics</th>
        <td>Arithmetic intensity (FLOPs / Byte)</td>
        <td>H100 Tensor Cores &gt;97%-99% idle at Batch 1-8 (1-8 vs. 295 ridge)</td>
        <td>Raise effective batch concurrency; cut HBM weight bytes</td>
      </tr>
      <tr>
        <th scope="row">2. Memory state</th>
        <td>Active KV-cache bytes vs. reserved VRAM</td>
        <td>OOM crashes with 50%+ VRAM stranded empty</td>
        <td>PagedAttention block tables, CoW prefixes, FP8 KV cache</td>
      </tr>
      <tr>
        <th scope="row">3. Precision vs. batch</th>
        <td>SRAM dequantization time vs. HBM savings</td>
        <td>INT4 slower than FP16 (unfused) or FP8 (Batch 64+)</td>
        <td>Fused W4A16 at Batch 8-32; native FP8 above Batch 64</td>
      </tr>
      <tr>
        <th scope="row">4. Iteration scheduling</th>
        <td>Skewed-load P99 TTFT and inter-token jitter</td>
        <td>One 2K-token image prefill stalls 500 text decodes</td>
        <td>Chunked prefill (<code>1024-2048</code>) &amp; batch-gated speculation</td>
      </tr>
    </tbody>
  </table>
</div>

## When NOT to Over-Optimize GPU Kernels: Negative Crossover &amp; Decision Matrix

Low-level CUDA profiling and self-hosted `8x H100` clusters lose money when fleet utilization is bursty and low-duty-cycle, or when upstream agent orchestration wastes 10x more tokens than kernel tuning can ever recover. Audit end-to-end unit economics across hardware utilization, prefix caching, and SLM routing first in the [GPU Roofline and Agent Gross-Margin Simulator](/labs/gpu-roofline-margin-calculator/).

| Operating Regime | Fragile Default | Production Architecture | Measured Latency / Cost Impact |
| :--- | :--- | :--- | :--- |
| Low/bursty traffic (&lt; 25% daily GPU duty cycle, &lt; \$8,000/mo API spend) | Dedicated self-hosted `8x H100` node (\$18K-\$25K/mo fixed burn) | Managed `FP8` serverless/API endpoints with canonical prefix caching | Cuts monthly spend 60%-80% by eliminating 18 hrs/day of idle silicon |
| Unrouted 5-hop agent loop burning 55K input tokens/task | Spending 4 weeks tuning `W4A16` / `FP8` kernels on the 70B model | 15 ms `1B-3B` SLM complexity router + pinned tool prefix cache first | Cuts COGS 15x-26x (\$49.86 -&gt; \$1.87 / 1K tasks) vs. ~1.4x from kernel tuning alone |
| Python HTTP/JSON serialization bottleneck (&lt; 50 tok/s client throughput) | Recompiling custom TensorRT-LLM C++ GEMM plans | Profile full trace in Nsight / OpenTelemetry; fix sync Python GIL or streaming proxy | Removes 150-400 ms app-gateway overhead masking actual 18 ms GPU steps |
| Sustained multi-tenant fleet (&gt; 40% duty cycle, &gt; 50M tok/day, strict P99) | Unprofiled default `FP16` container or retail frontier APIs | Roofline-sized `FP8` vLLM/SGLang or TensorRT-LLM on NVLink nodes | Cuts unit token COGS 3x-5x while holding P99 ITL &lt; 25 ms |

## Conclusion and Recommended Profiling Order

Prompt templates and agent orchestration libraries churn every six months; memory hierarchy physics, virtualized state, and scheduling math compound across every model generation.

Engineers who are already fluent in AI modeling and application APIs can build genuine systems intuition without starting from raw CUDA C++ by working through these four pillars in sequence: (1) calculate roofline arithmetic intensity on a single decode step in the [interactive GPU roofline simulator](/labs/gpu-roofline-margin-calculator/), (2) trace how [PagedAttention maps logical tokens to physical KV blocks](/pagedattention-vllm/), (3) profile an 8B or 70B checkpoint at Batch 1, Batch 16, and Batch 64 to observe the [Batch-64 W4A16 quantization unpacking tax](/quantization-tradeoffs-unpacking-tax/), and (4) inject mixed 4K-token prefills to measure P99 jitter before and after enabling [chunked prefill](/multimodal-vision-tax-chunked-prefill/).
