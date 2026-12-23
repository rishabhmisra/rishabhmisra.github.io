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
---

Earlier this year, I watched an engineering team roll out screenshot and PDF uploads to a fast, well-tuned LLM chat service. Traffic volume barely moved. Within 48 hours, P99 inter-token latency for text-only users spiked 12x.

Nothing was wrong with their vision encoder, and their cluster still had plenty of free VRAM. They got hit by what I call the **Multimodal Vision Tax**.

## Two Hardware Regimes Sharing One Queue

Every production LLM serving engine straddles two completely different hardware bottlenecks:

*   **Prefill (Prompt Ingestion) is Compute-Bound:** Processing all input tokens in parallel saturates GPU Tensor Cores with dense matrix-matrix multiplications (GEMMs).
*   **Decode (Token Generation) is Memory-Bandwidth-Bound:** Generating one output token at a time forces the GPU to stream ~140 GB of weights (for a 70B FP16 model) across High Bandwidth Memory (HBM) while Tensor Cores sit roughly 80% idle.

In a text-only chat service, most user turns are 30 to 150 tokens, so prefills finish quickly and blend smoothly into continuous batching. Multimodal inputs break that symmetry overnight. A single high-resolution screenshot, architecture diagram, or dense PDF page gets sliced into visual patches and expands into **1,500 to 2,048 tokens** before a single output word is generated.

In a naive continuous-batching scheduler that prioritizes incoming prefills, ingesting those 2,048 visual tokens locks up the GPU's Streaming Multiprocessors for roughly **850 milliseconds**. Meanwhile, 500 active text-only users who only needed an 18ms memory-bound decode step sit frozen behind a single image upload. One screenshot causes a fleet-wide head-of-line stall.

## Fix 1: Chunked Prefill (and the Flag That Actually Matters)

The first line of defense in engines like vLLM and SGLang is **Chunked Prefill**. Instead of executing a 2,048-token multimodal prefill as one monolithic 850ms compute block, the scheduler slices the image prompt into fixed 256-token chunks across eight consecutive iterations - piggybacking active text decode tokens onto every single step.

Why does piggybacking work so well? Because the 256-token prefill chunk consumes idle Tensor Core FLOPs that the memory-bound decode batch was leaving on the table anyway. Image Time-To-First-Token (TTFT) rises slightly, while text streaming P99 stays flat.

One practical tuning lesson from benchmarking mixed chat and screenshot workloads on H100s: flipping on `--enable-chunked-prefill` is only half the fix. The parameter that actually governs streaming jitter is `max_num_batched_tokens`:

*   **Set too high (e.g., 8192):** Multiple concurrent image uploads still pack massive compute steps that bully active decode streams and spike inter-token jitter.
*   **Set too low (e.g., 512):** Tensor Core utilization drops on heavy vision batches, hurting overall cluster throughput.
*   **Production sweet spot (`1024 - 2048` on H100s):** Balances high GEMM efficiency on visual patches while keeping per-iteration step times tight enough for smooth real-time text streaming.

## Fix 2: Disaggregated Prefill and Decode Pools

Once multimodal traffic grows beyond occasional uploads into sustained document or screenshot pipelines, sharing the exact same GPU pool for heavy vision prefills and low-latency chat streaming becomes suboptimal even with chunking.

At higher QPS, the cleanest architecture is **Disaggregated Serving**: route heavy multimodal requests to a dedicated, compute-optimized **Prefill Pool** (tuned for maximum FLOP throughput), transfer the resulting KV-cache blocks over high-speed RDMA or NVLink interconnect, and stream tokens out from a separate, latency-SLO-protected **Decode Pool**.

<div tabindex="0" role="region" aria-labelledby="vision-tax-table-caption" class="table-wrapper">
  <table>
    <caption id="vision-tax-table-caption" class="visually-hidden">Comparison of Multimodal Scheduling Strategies Under Mixed Text and Image Load</caption>
    <thead>
      <tr>
        <th scope="col">Scheduling Architecture</th>
        <th scope="col">2,048-Token Image TTFT</th>
        <th scope="col">Concurrent Text Decode P99</th>
        <th scope="col">Best Production Workload Fit</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row">Unchunked Continuous Batching</th>
        <td>~850 ms monolithic prefill</td>
        <td>800+ ms head-of-line stall (12x spike)</td>
        <td>Offline batch pipelines only; unsafe for interactive chat</td>
      </tr>
      <tr>
        <th scope="row">Chunked Prefill (<code>max_num_batched_tokens=1024-2048</code>)</th>
        <td>~950 - 1,050 ms (sliced across iterations)</td>
        <td>~22 - 30 ms (flat streaming)</td>
        <td>Mixed enterprise chat + occasional screenshot/PDF uploads</td>
      </tr>
      <tr>
        <th scope="row">Disaggregated Prefill / Decode Pools</th>
        <td>~800 ms + RDMA KV transfer</td>
        <td>~18 - 20 ms (isolated SLO pool)</td>
        <td>High-QPS multimodal assistants &amp; heavy document ingestion</td>
      </tr>
    </tbody>
  </table>
</div>

## Architectural Takeaway

Multimodal serving fails when teams treat "1 request" as the unit of scheduling. A 2,048-token high-resolution image and a 25-token chat message have completely different roofline footprints. Budget and schedule your queues by **batched token compute per iteration**, never by raw request count.
