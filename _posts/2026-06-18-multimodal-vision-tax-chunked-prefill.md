---
layout: post
type: blog
title: "The Multimodal Vision Tax: Why One Image Upload Stalls 500 Text Streams"
comments: true
mathjax: false
summary: "How compute-bound vision prefills hijack continuous batching queues, and how chunked prefill plus disaggregated serving keep P99 streaming flat."
image: "/images/blog/multimodal-vision-tax.png"
show_hero: true
last_modified_at: 2026-12-23
keywords: ["chunked prefill multimodal LLM", "disaggregated prefill and decode serving", "vision encoder TTFT tail latency", "head-of-line blocking continuous batching", "P99 streaming token latency"]
---

Earlier this year, I watched an engineering team add screenshot and PDF uploads to a fast, well-tuned Large Language Model (LLM) chat service. Request volume barely moved, yet within 48 hours P99 inter-token latency for text-only users spiked 12x. Nothing was broken in the vision encoder and the cluster still had ample free VRAM; the service had run headlong into the **Multimodal Vision Tax**.

The root cause is a scheduling conflict inside shared serving queues: one dense visual input turns into thousands of compute-heavy prompt tokens that lock GPU Streaming Multiprocessors (SMs) while hundreds of active text streams stall waiting for a single memory-bound decode step. In this post, I break down why naive continuous batching breaks under mixed text-and-image traffic, how **Chunked Prefill** and `max_num_batched_tokens` tuning eliminate jitter, and when sustained multimodal load justifies **Disaggregated Serving**.

## Two Hardware Regimes Sharing One Queue

Every production LLM serving engine straddles two opposing hardware bottlenecks inside the same GPU:

*   **Prefill (prompt ingestion) is compute-bound:** Processing all prompt tokens in parallel saturates GPU Tensor Cores with dense matrix-matrix multiplications (GEMMs).
*   **Decode (token generation) is memory-bandwidth-bound:** Generating one output token at a time forces the GPU to stream ~140 GB of FP16 weights (for a 70B model) across High Bandwidth Memory (HBM) while Tensor Cores sit roughly 80% idle.

In a text-only chat service, most user turns span 30 to 150 tokens, so prefills finish quickly and blend smoothly into continuous batching. Multimodal inputs break that symmetry immediately. A single high-resolution screenshot, architecture diagram, or dense PDF page is sliced into spatial visual patches and expands into **1,500 to 2,048 tokens** before the model emits a single output word.

In a naive continuous-batching scheduler that executes incoming prefills atomically, ingesting those 2,048 visual tokens locks GPU compute cores for roughly **850 ms**. Meanwhile, 500 concurrent text-only users who only needed an 18 ms decode iteration sit frozen behind a single upload. One screenshot causes a fleet-wide head-of-line stall.

## Fix 1: Chunked Prefill (and the Parameter That Governs Jitter)

The first architectural defense in runtimes such as vLLM and SGLang is **Chunked Prefill**. Rather than running a 2,048-token visual prefill as one monolithic 850 ms block, the scheduler slices the image prompt into fixed 256-token chunks across eight consecutive iterations and piggybacks active text decodes onto every step.

Piggybacking works cleanly because each 256-token prefill chunk absorbs idle Tensor Core FLOPs that the memory-bound decode batch would otherwise waste. Image Time-To-First-Token (TTFT) rises modestly (from ~850 ms to ~1,000 ms), while concurrent text streaming P99 remains flat around 22 to 30 ms.

Benchmarking mixed chat and screenshot workloads on H100s surfaces one practical tuning trap: enabling `--enable-chunked-prefill` alone is only half the configuration. The flag that actually governs streaming jitter is `max_num_batched_tokens`:

*   **Set too high (e.g., `8192`):** Concurrent image uploads still pack oversized compute iterations that bully decode streams and re-introduce inter-token stutter.
*   **Set too low (e.g., `512`):** Tensor Core GEMM efficiency drops on heavy vision batches, hurting aggregate cluster throughput.
*   **H100 production sweet spot (`1024 - 2048`):** Preserves high Tensor Core utilization on visual patches while bounding per-iteration step latency tightly enough for smooth interactive streaming.

## Fix 2: Disaggregated Prefill and Decode Pools

When multimodal requests shift from occasional screenshots to sustained document, video-frame, or slide-deck ingestion, sharing one GPU pool across heavy compute-bound prefills and strict-SLO chat decoding reaches a ceiling even with chunking.

At high multimodal QPS, the cleaner topology is **Disaggregated Serving**: route heavy visual prefills to a dedicated, compute-optimized **Prefill Pool**, transfer the resulting KV-cache blocks across high-speed NVLink or RDMA interconnect, and stream output tokens from an isolated, latency-protected **Decode Pool**. Prefill bursts can queue gracefully in the compute tier without adding a single millisecond of jitter to interactive chat streams.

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

## Conclusion and Architectural Trade-offs

Multimodal serving breaks down whenever teams treat "1 request" as the unit of queue scheduling. A 2,048-token screenshot and a 25-token chat message sit on opposite sides of the GPU roofline; budget every scheduler iteration strictly by **batched token compute**, not request count.

Do not jump straight to disaggregated pools if multimodal inputs represent under 10% of traffic: cross-node KV transfer adds networking complexity, RDMA dependencies, and split-pool capacity planning overhead. Start by enabling **Chunked Prefill** tuned around `max_num_batched_tokens=1024-2048` on top of [PagedAttention continuous batching](/pagedattention-vllm/) (you can inject live 2,048-token vision bursts inside the [10M-QPS GPU serving simulator](/labs/survive-10m-qps/) and verify hardware arithmetic intensity in [GPU roofline profiling](/gpu-profiling-inference-architect/)), and graduate to disaggregated serving only when sustained prefill compute saturates your shared cluster or P99 decode SLOs demand strict hardware isolation.
