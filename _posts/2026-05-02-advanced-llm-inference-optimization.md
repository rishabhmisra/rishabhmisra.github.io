---
layout: post
type: blog
title: "Advanced LLM Inference Optimization Techniques"
comments: true
mathjax: true
summary: "How Tensor Parallelism vs. Pipeline Parallelism micro-batches, Grouped-Query Attention, and serving engines (vLLM, TensorRT-LLM, Triton) resolve the GPU Memory Wall."
image: "/images/blog/advanced-llm-inference.svg"
show_hero: true
last_modified_at: 2026-12-31
keywords: ["Tensor Parallelism vs Pipeline Parallelism", "vLLM vs TensorRT-LLM vs Triton", "NVLink multi-GPU LLM serving", "Udacity LLM inference optimization", "production GPU cluster sizing"]
---

Fine-tuning an open-weight 70B model now takes under 48 hours and a few thousand dollars of burst compute; serving that same checkpoint at sub-second P99 latency across thousands of concurrent users routinely burns \$15,000-\$18,000 per month *per `8x H100` node* while GPU compute cores sit over 80% idle.

In my Udacity course, *Advanced LLM Inference Optimization Techniques*, I trace production serving from the hardware memory bus up through distributed sharding and runtime orchestration. Because autoregressive token generation is bounded by **High Bandwidth Memory (HBM) transfers** rather than compute FLOPs, scaling a multi-GPU cluster cleanly requires co-designing three distinct layers: **model parallelism**, **attention parameterization**, and **specialized serving engines**.

## Why Single-GPU Serving Hits the Memory Wall

During autoregressive decoding, generating one output token requires streaming the model's entire weight matrix from HBM into on-chip compute cores. For a 70B model, that means reading ~140 GB in `FP16` (or ~70 GB in `FP8`) across the memory bus for *every single token emitted*. An unquantized `FP16` checkpoint exceeds a single 80 GB H100 SXM's physical VRAM capacity before a single prompt arrives, and even in `FP8` one GPU caps memory bandwidth at 3.35 TB/s against 989 TFLOPS (`FP16`) / 1,979 TFLOPS (`FP8`) of dense compute - a ~295 FLOPs/byte roofline ridge point that leaves Tensor Cores 80%-99% idle across typical live decode batch sizes (`B = 1-64`).

Breaking past both single-GPU VRAM capacity and the 3.35 TB/s HBM ceiling requires sharding inference across multiple GPUs, where interconnect topology dictates which parallelism scheme wins.

## Sharding Models Across GPUs: Tensor vs. Pipeline Parallelism

When a model outgrows one accelerator (or requires higher aggregate HBM bandwidth to meet latency SLAs), production clusters combine two complementary sharding dimensions:

### 1. Tensor Parallelism (Intra-Layer Sharding for Low Latency)

**Tensor Parallelism (TP)** splits individual linear weight matrices column-wise and row-wise across $p$ GPUs so every device computes a partial shard of each Transformer layer simultaneously. By pooling the HBM bandwidth of 4 or 8 GPUs on a single decode step, TP directly reduces per-token latency.

The constraint is communication: combining partial matrix products requires synchronous **`all-reduce` collective operations twice per Transformer layer** (once after self-attention and once after the MLP block - 160 `all-reduce` syncs per token on an 80-layer 70B model):

<div>$$T_{\text{decode}}(p) = \frac{M_{\text{weights}} + B \cdot S \cdot M_{\text{KV}}}{p \cdot \text{BW}_{\text{HBM}}} + 2L \left( \alpha_{\text{link}} + 2 \cdot \frac{p - 1}{p} \cdot \frac{B \cdot d_{\text{model}} \cdot b_{\text{act}}}{\text{BW}_{\text{link}}} \right)$$</div>

Inside a single NVSwitch node (`alpha_link ~ 5 us`, `BW_link ~ 450 GB/s` unidirectional), 160 collectives add under 1.5 ms/token; across standard cloud Ethernet (`alpha_link ~ 80 us`, `BW_link ~ 12.5 GB/s`), barrier stalls alone add 13+ ms/token and erase the pooled HBM speedup. TP therefore scales cleanly **only within a single node connected by high-speed NVLink** (~900 GB/s bidirectional on H100 NVSwitch).

### 2. Pipeline Parallelism (Inter-Layer Sharding for Cross-Node Scale)

**Pipeline Parallelism (PP)** assigns contiguous groups of layers sequentially across $p$ GPUs (e.g., layers 1-20 on Node 1, layers 21-40 on Node 2). Because GPUs exchange only compact point-to-point activation tensors at stage boundaries rather than heavy intra-layer `all-reduce` collectives, PP tolerates slower inter-node networking cleanly.

The trade-off is idle **pipeline bubbles**: while Stage 1 processes a request, downstream stages wait. Dividing each batch into $m$ **micro-batches** (e.g., via 1F1B scheduling) shrinks the idle bubble fraction to:

<div>$$\text{Pipeline Bubble Fraction} = \frac{p - 1}{m + p - 1}$$</div>

With $p = 4$ stages and $m = 1$ (no micro-batching), 75% of cluster time sits idle; splitting into $m = 16$ micro-batches drops bubble waste to `3 / 19 ≈ 15.8%`. Crucially, PP improves **aggregate throughput** across giant models but does **not** reduce single-request latency the way TP does.

## Compressing Attention State and Choosing a Serving Engine

Sharding weights solves static capacity, yet dynamic KV-cache state and Python runtime overhead quickly dominate once concurrency rises. Two final layers complete a production stack:

*   **Grouped-Query Attention (GQA):** Standard Multi-Head Attention caches a separate Key and Value vector per Query head. By sharing one KV pair across groups of 4 to 8 Query heads, GQA compresses KV-cache VRAM and decode memory traffic by $4\times$ to $8\times$ with minimal accuracy loss, unlocking larger concurrent batch sizes and longer context windows on identical GPUs.
*   **vLLM and SGLang (Dynamic Open-Source Serving):** Combine **PagedAttention** virtual block tables, Copy-on-Write / **RadixAttention** prefix trees, zero-overhead continuous batching, and chunked prefill - making them the fastest path to high utilization for multi-tenant, rapidly iterating LLM workloads.
*   **TensorRT-LLM (Static Compiled Kernel Performance):** NVIDIA's C++/TensorRT compiler fuses layers, optimizes `FP8` and `INT4` (`W4A16`) GEMM kernels, and builds a static execution plan tailored to the target GPU SKU (e.g., H100 SXM vs. B200 vs. L40S), squeezing out the lowest tail latency when model architectures are stable and pinned to NVIDIA silicon.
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
        <td>2L all-reduce syncs/token (160 on 70B); stalls off-NVLink (&lt; 900 GB/s)</td>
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
        <th scope="row">vLLM / SGLang (Paged + Radix KV)</th>
        <td>50%+ KV-cache fragmentation and static batching</td>
        <td>Slightly higher Python/kernel overhead than static TRT plans</td>
        <td>Fast-moving multi-tenant fleets and prefix-heavy workloads</td>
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

## When NOT to Shard Across GPUs: Negative Crossover &amp; Decision Matrix

Distributed sharding and ahead-of-time engine compilation pay off only after single-GPU memory capacity or HBM bandwidth saturates. Applying multi-GPU Tensor Parallelism to checkpoints that already fit on one accelerator in `FP8`, stretching synchronous `all-reduce` collectives across non-NVLink Ethernet, or enabling Pipeline Parallelism under low live concurrency introduces collective barriers and pipeline bubbles that degrade throughput per dollar - trade-offs quantifiable across hardware SKUs in the [GPU Roofline and Margin Calculator](/labs/gpu-roofline-margin-calculator/).

| Operating Regime | Fragile Default | Production Architecture | Measured Latency / Cost Impact |
| :--- | :--- | :--- | :--- |
| Checkpoint + KV fit on 1 GPU in `FP8` (8B-32B on 80 GB H100, or 70B `FP8` on 141 GB H200) with P99 ITL &gt; 35 ms | `TP = 4` intra-node sharding across 4 GPUs | 4 independent `TP = 1` data-parallel replicas behind KV-aware routing | Eliminates 160 `all-reduce` syncs/token; +25%-35% higher tokens/sec/\$ |
| Multi-node 70B-405B deployment over cloud Ethernet or PCIe (`12.5-25 GB/s`, no NVLink / RDMA) | Cross-node Tensor Parallelism (`TP = 8` or `16` across hosts) | Intra-node `TP <= 8` on NVLink + cross-node `PP` (`m >= 16`) or single-node `W4A16` | Avoids 13-25 ms/token TCP collective stalls; 2.8x-4.0x lower P99 decode latency |
| Low-concurrency serving (`B = 1-4` active streams) on giant checkpoints | 4-stage Pipeline Parallelism (`PP = 4`) without micro-batch saturation | Single-node `TP = 8` in `FP8` / `W4A16` (`m = 1` leaves 75% bubble waste on `PP = 4`) | Reclaims 50%-75% bubble-idled GPU time; ~2x faster single-stream decode |
| Rapidly iterating multi-LoRA fleets or weekly fine-tune rollouts | Static ahead-of-time TensorRT-LLM engine compiles per SKU | vLLM or SGLang with dynamic `FP8` PagedAttention / RadixAttention | Cuts 25-45 min AOT build cycles to 0 min hot-swap for &lt; 8% latency delta |

## Conclusion and Architectural Trade-offs

Production LLM serving is a co-design problem across model architecture, interconnect topology, and runtime scheduling. Default to the simplest topology that clears the target Service-Level Agreement (SLA): keep **Tensor Parallelism strictly within a single NVLink node** (`TP = 2, 4, or 8`), introduce **Pipeline Parallelism only when a checkpoint exceeds one node's aggregate `FP8` VRAM**, choose **GQA-native models** (see the [KV-cache byte math breakdown](/kv-cache-silent-killer/)) from Day 1, and start on **vLLM or SGLang** for operational velocity - graduating stable, latency-pinned endpoints to **TensorRT-LLM** only once [GPU roofline profiling](/gpu-profiling-inference-architect/) confirms CUDA kernel overhead exceeds 15% of step latency. Interactive roofline, batch-size, and GPU margin trade-offs can be stress-tested directly in the [GPU Roofline and Margin Calculator](/labs/gpu-roofline-margin-calculator/).
