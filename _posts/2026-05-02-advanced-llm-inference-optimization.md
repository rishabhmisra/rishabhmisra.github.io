---
layout: post
type: blog
title: "Advanced LLM Inference Optimization Techniques"
comments: true
mathjax: true
summary: "How Tensor Parallelism vs. Pipeline Parallelism micro-batches, Grouped-Query Attention, and serving engines (vLLM, TensorRT-LLM, Triton) resolve the GPU Memory Wall."
image: "/images/blog/advanced-llm-inference.svg"
show_hero: true
last_modified_at: 2026-12-23
keywords: ["Tensor Parallelism vs Pipeline Parallelism", "vLLM vs TensorRT-LLM vs Triton", "NVLink multi-GPU LLM serving", "Udacity LLM inference optimization", "production GPU cluster sizing"]
---

Open-weight foundation models such as Llama-3 and Qwen have inverted the engineering bottleneck of enterprise AI. Fine-tuning a strong 70B checkpoint now takes days and a few thousand dollars; serving that same checkpoint at sub-second P99 latency across thousands of concurrent users can burn tens of thousands of dollars per month in underutilized silicon.

In my Udacity course, *Advanced LLM Inference Optimization Techniques*, I trace production serving from the hardware memory bus up through distributed sharding and runtime orchestration. Because autoregressive token generation is bounded by **High Bandwidth Memory (HBM) transfers** rather than compute FLOPs, scaling a multi-GPU cluster cleanly requires co-designing three distinct layers: **model parallelism**, **attention parameterization**, and **specialized serving engines**.

## Why Single-GPU Serving Hits the Memory Wall

During autoregressive decoding, generating one output token requires streaming the model's entire weight matrix from HBM into on-chip compute cores. For a 70B model in FP16, that means reading ~140 GB of data across the memory bus for *every single token emitted*. Not only does 140 GB exceed a single 80 GB H100's physical VRAM capacity before a single user prompt arrives, but running on one GPU caps aggregate memory bandwidth at 3.35 TB/s - leaving Tensor Cores ~80% idle while waiting on weights.

Breaking past both VRAM capacity and single-chip bandwidth limits forces you to shard inference across multiple GPUs, where interconnect topology dictates which parallelism scheme wins.

## Sharding Models Across GPUs: Tensor vs. Pipeline Parallelism

When a model outgrows one accelerator (or requires higher aggregate HBM bandwidth to meet latency SLAs), production clusters combine two complementary sharding dimensions:

### 1. Tensor Parallelism (Intra-Layer Sharding for Low Latency)

**Tensor Parallelism (TP)** splits individual linear weight matrices column-wise and row-wise across $p$ GPUs so every device computes a partial shard of each Transformer layer simultaneously. By pooling the HBM bandwidth of 4 or 8 GPUs on a single decode step, TP directly reduces per-token latency.

The constraint is communication: combining partial matrix products requires synchronous **`all-reduce` collective operations twice per Transformer layer** (once after self-attention and once after the MLP block - 160 `all-reduce` syncs per token on an 80-layer 70B model). TP therefore scales cleanly **only within a single node connected by high-speed NVLink** (~900 GB/s bidirectional on H100 NVSwitch). Stretching TP across nodes over slower Ethernet or PCIe causes communication wait time to erase the bandwidth speedup.

### 2. Pipeline Parallelism (Inter-Layer Sharding for Cross-Node Scale)

**Pipeline Parallelism (PP)** assigns contiguous groups of layers sequentially across $p$ GPUs (e.g., layers 1-20 on Node 1, layers 21-40 on Node 2). Because GPUs exchange only compact point-to-point activation tensors at stage boundaries rather than heavy intra-layer `all-reduce` collectives, PP tolerates slower inter-node networking cleanly.

The trade-off is idle **pipeline bubbles**: while Stage 1 processes a request, downstream stages wait. Dividing each batch into $m$ **micro-batches** (e.g., via 1F1B scheduling) shrinks the idle bubble fraction to:

<div>$$\text{Pipeline Bubble Fraction} = \frac{p - 1}{m + p - 1}$$</div>

With $p = 4$ stages and $m = 1$ (no micro-batching), 75% of cluster time sits idle; splitting into $m = 16$ micro-batches drops bubble waste to `3 / 19 ≈ 15.8%`. Crucially, PP improves **aggregate throughput** across giant models but does **not** reduce single-request latency the way TP does.

## Compressing Attention State and Choosing a Serving Engine

Sharding weights solves static capacity, yet dynamic KV-cache state and Python runtime overhead quickly dominate once concurrency rises. Two final layers complete a production stack:

*   **Grouped-Query Attention (GQA):** Standard Multi-Head Attention caches a separate Key and Value vector per Query head. By sharing one KV pair across groups of 4 to 8 Query heads, GQA compresses KV-cache VRAM and decode memory traffic by $4\times$ to $8\times$ with minimal accuracy loss, unlocking larger concurrent batch sizes and longer context windows on identical GPUs.
*   **vLLM (Dynamic Open-Source Serving):** Pioneers **PagedAttention** virtual block tables, Copy-on-Write prefix sharing, continuous batching, and chunked prefill - making it the fastest path to high utilization for multi-tenant, rapidly iterating LLM workloads.
*   **TensorRT-LLM (Static Compiled Kernel Performance):** NVIDIA's C++/TensorRT compiler fuses layers, optimizes FP8/INT4 GEMM kernels, and builds a static execution plan tailored to your exact GPU SKU (e.g., H100 SXM vs. L40S), typically squeezing out the lowest tail latency when model architectures are stable and pinned to NVIDIA silicon.
*   **Triton Inference Server (Fleet Orchestration):** Sits above vLLM or TensorRT-LLM backends to manage multi-model routing, ensemble pipelines (e.g., embedding encoder -> retriever -> reranker -> LLM), dynamic batching, and standardized health telemetry.

<div tabindex="0" role="region" aria-labelledby="llm-opt-table-caption" class="table-wrapper">
  <table>
    <caption id="llm-opt-table-caption" class="visually-hidden">Comparison of LLM inference parallelism strategies, attention architecture, and serving engines</caption>
    <thead>
      <tr>
        <th scope="col">Technique or engine</th>
        <th scope="col">Primary bottleneck solved</th>
        <th scope="col">Key failure mode or constraint</th>
        <th scope="col">Best production fit</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row">Tensor Parallelism (TP)</th>
        <td>Single-GPU VRAM and per-token latency</td>
        <td>2x all-reduce/layer; degrades across nodes without NVLink</td>
        <td>Latency-sensitive 70B+ serving inside an 8-GPU NVLink node</td>
      </tr>
      <tr>
        <th scope="row">Pipeline Parallelism (PP)</th>
        <td>Multi-node capacity for 100B-400B+ models</td>
        <td>Pipeline bubbles unless micro-batch count m &gt;&gt; p</td>
        <td>Cross-node throughput scaling paired with intra-node TP</td>
      </tr>
      <tr>
        <th scope="row">Grouped-Query Attention (GQA)</th>
        <td>KV-cache VRAM bloat on long contexts</td>
        <td>Must be baked into model pre-training or uptraining</td>
        <td>High-concurrency RAG and 32K+ context serving</td>
      </tr>
      <tr>
        <th scope="row">vLLM (PagedAttention)</th>
        <td>50%+ KV-cache fragmentation and static batching</td>
        <td>Slightly higher kernel overhead than static TRT plans</td>
        <td>Fast-moving multi-tenant fleets and mixed prompt workloads</td>
      </tr>
      <tr>
        <th scope="row">TensorRT-LLM + Triton</th>
        <td>Kernel launch overhead and multi-model ensembles</td>
        <td>Longer ahead-of-time engine compile cycle per model/GPU</td>
        <td>Pinned, ultra-low-latency enterprise NVIDIA deployments</td>
      </tr>
    </tbody>
  </table>
</div>

## Conclusion and Architectural Trade-offs

Production LLM serving is a co-design problem across model architecture, interconnect topology, and runtime scheduling. Default to the simplest topology that clears your SLA: keep **Tensor Parallelism strictly within a single NVLink node** (`TP = 2, 4, or 8`), introduce **Pipeline Parallelism only when a checkpoint genuinely exceeds one node's aggregate VRAM**, choose **GQA-native models** (see the [KV-cache byte math breakdown](/kv-cache-silent-killer/)) from Day 1, and start on **vLLM** for operational velocity - graduating hot, stable model endpoints to **TensorRT-LLM** only once [GPU roofline profiling](/gpu-profiling-inference-architect/) confirms kernel overhead is your dominant latency contributor. You can benchmark these exact trade-offs interactively in the [GPU roofline and margin calculator](/labs/gpu-roofline-margin-calculator/) and across the [News Category Dataset](/datasets/news-category-dataset/) powering my Udacity capstone.
