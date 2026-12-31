---
layout: post
type: blog
title: "The Multimodal Vision Tax: Why One Image Upload Stalls 500 Text Streams"
comments: true
mathjax: true
summary: "How compute-bound vision prefills hijack continuous batching queues, and how chunked prefill plus disaggregated serving keep P99 streaming flat."
image: "/images/blog/multimodal-vision-tax.svg"
show_hero: true
last_modified_at: 2026-12-31
keywords: ["chunked prefill multimodal LLM", "disaggregated prefill and decode serving", "vision encoder TTFT tail latency", "head-of-line blocking continuous batching", "P99 streaming token latency"]
---

Adding screenshot and PDF uploads to a fast, well-tuned 70B Large Language Model (LLM) chat cluster (`4x H100-80GB`, `TP = 4`, `FP8`) rarely fails on VRAM capacity first. On one production rollout serving 500 concurrent streams, total request volume barely moved, yet within 48 hours P99 inter-token latency for text-only users spiked 12x - jumping from ~70 ms to over 850 ms. Nothing was broken in the model weights and the cluster still had over 100 GB of free KV-cache VRAM; the service had run headlong into the **Multimodal Vision Tax**.

The root cause is a scheduling conflict inside shared serving queues: one dense visual input turns into thousands of compute-heavy prompt tokens that lock GPU Streaming Multiprocessors (SMs) while hundreds of active text streams stall waiting for a single memory-bound decode step. In this post, I break down why naive continuous batching breaks under mixed text-and-image traffic, how **Chunked Prefill** and `max_num_batched_tokens` tuning eliminate jitter, and when sustained multimodal load justifies **Disaggregated Serving**.

## Two Hardware Regimes Sharing One Queue

Every production LLM serving engine straddles two opposing hardware bottlenecks inside the same GPU:

*   **Prefill (prompt ingestion) is compute-bound:** Processing all prompt tokens in parallel saturates GPU Tensor Cores with dense matrix-matrix multiplications (GEMMs).
*   **Decode (token generation) is memory-bandwidth-bound:** Generating one output token per stream forces the cluster to read ~140 GB of `FP16` weights (or ~70 GB in `FP8` on a 70B model) plus active KV blocks across High Bandwidth Memory (HBM), leaving Tensor Cores 80%+ idle across typical live decode batches.

In a text-only chat service, most user turns span 30 to 150 tokens, so prefills finish quickly and blend smoothly into continuous batching. Multimodal inputs break that symmetry immediately. A single high-resolution screenshot, architecture diagram, or dense PDF page is sliced into spatial visual patches by a Vision Transformer (`ViT`) tower and expands into **1,500 to 2,048 tokens** (or **6,000 to 8,192 tokens** for a 4-page PDF) before the language backbone emits a single output word.

In a naive continuous-batching scheduler that executes incoming vision towers and prefills atomically on the shared worker stream, ingesting a heavy visual upload locks GPU Streaming Multiprocessors for roughly **850 ms**. Meanwhile, 500 concurrent text-only streams that only needed an 18 ms median decode step sit frozen behind the prefill barrier. One visual turn triggers a fleet-wide head-of-line stall.

## Fix 1: Chunked Prefill (and the Parameter That Governs Jitter)

The first architectural defense in runtimes such as vLLM and SGLang is **Chunked Prefill**. Rather than running a 2,048-token visual prefill as one monolithic 850 ms block, the scheduler slices the language prompt into fixed token chunks across consecutive iterations and piggybacks active text decodes onto every step:

<div>$$T_{\text{step}}(C) = T_{\text{ViT}} \cdot \mathbb{I}_{\text{sync}} + \max\!\left( \frac{M_{\text{weights}} + B_{\text{dec}} \cdot \bar{S} \cdot M_{\text{KV}}}{p \cdot \text{BW}_{\text{HBM}}},\; \frac{2 \cdot P_{\text{active}} \cdot C}{p \cdot F_{\text{peak}} \cdot \eta_{\text{MFU}}} \right) \le \text{SLO}_{\text{ITL}}$$</div>

Sizing the iteration token budget $C$ (`max_num_batched_tokens`) near the hardware ridge point (`1024-2048` tokens on `4x H100` `FP8`) hides 256-token prefill chunks underneath the ~18-22 ms HBM decode floor while keeping step latency below `SLO_ITL` - provided synchronous inline `ViT` patch encoding (`I_sync = 1`) is also isolated off the decode CUDA stream.

Benchmarking mixed chat and screenshot workloads on H100s surfaces one practical tuning trap: enabling `--enable-chunked-prefill` alone is only half the configuration. The flag that actually governs streaming jitter is `max_num_batched_tokens`:

*   **Set too high (e.g., `8192`):** Concurrent image uploads still pack oversized compute iterations that bully decode streams and re-introduce inter-token stutter.
*   **Set too low (e.g., `512`):** Tensor Core GEMM efficiency drops on heavy vision batches, hurting aggregate cluster throughput.
*   **H100 production sweet spot (`1024 - 2048`):** Preserves high Tensor Core utilization on visual patches while bounding per-iteration step latency tightly enough for smooth interactive streaming.

## Fix 2: Disaggregated Prefill and Decode Pools

When multimodal requests shift from occasional screenshots to sustained document, video-frame, or slide-deck ingestion, sharing one GPU pool across heavy compute-bound prefills and strict-SLO chat decoding reaches a ceiling even with chunking.

At high multimodal QPS, the cleaner topology is **Encoder-Prefill-Decode (EPD) Disaggregated Serving**: isolate synchronous `ViT` patch encoding on dedicated vision workers (since `--enable-chunked-prefill` chunks only language-model tokens, not monolithic inline `ViT` forward passes), run prompt ingestion on a compute-optimized **Prefill Pool**, transfer the resulting KV-cache blocks (~671 MB in `FP16` or ~335 MB in `FP8` per 2,048-token prompt on an 80-layer GQA-8 70B model) across NVLink or 400 Gb/s RDMA (~7-14 ms transfer), and stream output tokens from a latency-protected **Decode Pool**. Prefill bursts queue gracefully in the compute tier without adding jitter to interactive chat streams.

<div tabindex="0" role="region" aria-labelledby="vision-tax-table-caption" class="table-wrapper">
  <table>
    <caption id="vision-tax-table-caption" class="visually-hidden">Comparison of multimodal scheduling strategies under mixed text and image load</caption>
    <thead>
      <tr>
        <th scope="col">Scheduling architecture</th>
        <th scope="col">2,048-token image TTFT</th>
        <th scope="col">Concurrent text decode P99</th>
        <th scope="col">Best production fit</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row">Unchunked continuous batching</th>
        <td>~850 ms monolithic prefill</td>
        <td>800+ ms head-of-line stall (12x spike)</td>
        <td>Offline batch jobs only; unsafe for interactive chat</td>
      </tr>
      <tr>
        <th scope="row">Chunked prefill (<code>max_num_batched_tokens=1024-2048</code>)</th>
        <td>~950-1,050 ms (sliced across steps)</td>
        <td>~22-30 ms (flat streaming)</td>
        <td>Mixed enterprise chat with occasional image or PDF uploads</td>
      </tr>
      <tr>
        <th scope="row">Disaggregated prefill and decode pools</th>
        <td>~800 ms + RDMA KV transfer</td>
        <td>~18-20 ms (isolated SLO pool)</td>
        <td>High-QPS multimodal assistants and heavy document ingestion</td>
      </tr>
    </tbody>
  </table>
</div>

## When NOT to Disaggregate or Micro-Chunk: Negative Crossover &amp; Decision Matrix

Neither tiny prefill chunks nor multi-pool disaggregation is universally optimal. Splitting prefill and decode pools when visual uploads represent a small fraction of traffic strands idle GPU capacity and pays unnecessary network KV-transfer overhead, whereas enabling `--enable-chunked-prefill` alone without isolating heavy Vision Transformer (`ViT`) towers leaves synchronous patch-encoding stalls intact - boundary regimes reproducible directly in the [10M-QPS GPU Serving Simulator](/labs/survive-10m-qps/).

| Operating Regime | Fragile Default | Production Architecture | Measured Latency / Cost Impact |
| :--- | :--- | :--- | :--- |
| Low multimodal mix (&lt; 10% image turns) on PCIe or 100 GbE (`12.5 GB/s`, no RDMA) | Cross-node Disaggregated Prefill + Decode Pools | Single unified pool with Chunked Prefill (`max_num_batched_tokens=1024-2048`) | Avoids 27-54 ms/image KV transfer (~335-671 MB) and split-pool idle tax; 30%-40% lower GPU-\$/hr |
| Offline batch PDF / OCR / document extraction (throughput-only, no streaming SLO) | Aggressive small-chunk prefill (`max_num_batched_tokens=512`) | Unchunked large-token continuous batching (`max_num_batched_tokens=8192-16384`) | Eliminates repeated KV-page reloads across micro-steps; +20%-35% higher pages/sec/GPU |
| High-resolution dynamic-tile VLMs (`4-12` tiles/upload, heavy `ViT` encoder) | `--enable-chunked-prefill` alone with inline synchronous `ViT` execution | Asynchronous `ViT` encoder workers / CUDA stream isolation + chunked prefill | Removes 120-300 ms monolithic `ViT` SM locks; 4x-6x lower P99 inter-token jitter |
| Sustained heavy multimodal load (&gt; 25% visual tokens, sub-25 ms P99 ITL SLO) on 400 Gb/s RDMA | Shared single-pool chunked prefill (`C = 1024-2048`) | 3-stage Encoder-Prefill-Decode (EPD) Disaggregated Pools over NVLink / RoCEv2 | Isolates ~18-20 ms decode P99 while cutting queued image TTFT from 3.5+ s to ~820 ms |

## Conclusion and Architectural Trade-offs

Multimodal serving breaks down whenever teams treat "1 request" as the unit of queue scheduling. A 2,048-token screenshot and a 25-token chat message sit on opposite sides of the GPU roofline; budget every scheduler iteration strictly by **batched token compute**, not request count.

Start by enabling **Chunked Prefill** tuned around `max_num_batched_tokens=1024-2048` with asynchronous `ViT` worker isolation on top of [PagedAttention continuous batching](/pagedattention-vllm/) (live 2,048-token vision bursts can be injected directly inside the [10M-QPS GPU Serving Simulator](/labs/survive-10m-qps/) alongside arithmetic-intensity checks in [GPU roofline profiling](/gpu-profiling-inference-architect/)), and graduate to disaggregated serving only when sustained prefill compute saturates the shared cluster or P99 decode Service-Level Objectives (SLOs) demand strict hardware isolation.
