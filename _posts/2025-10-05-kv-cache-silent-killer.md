---
layout: post
type: blog
title: "KV Cache: The Silent Killer of LLM Inference Budgets"
description: "Exact LLM KV-cache byte formula & 8K-to-128K context window size table (8B/70B MHA vs. GQA vs. O(1) sliding-window & MLA), PagedAttention fragmentation & interactive VRAM calculator."
comments: true
mathjax: true
summary: "Exact KV-cache byte and HBM-bandwidth math on a 70B LLM: why GQA and MLA shrink KV state 8x-28x, and how contiguous allocation strands over half of GPU VRAM."
image: "/images/blog/kv-cache-budget.svg"
show_hero: true
executable_figure: true
last_modified_at: 2026-12-31
keywords: ["LLM KV cache memory formula", "128k context window in bytes", "O(1) sliding window KV cache", "Grouped-Query Attention GQA vs MHA", "Multi-Head Latent Attention MLA", "70B LLM VRAM sizing calculator"]
---

Nearly every team scaling a Large Language Model (LLM) hits the same wall: a Retrieval-Augmented Generation (RAG) assistant runs smoothly on short demo prompts, then crashes the entire GPU cluster with an Out-Of-Memory (OOM) error the moment concurrent users paste 10-page documents. The culprit is rarely the static model weights. The memory tax exhausting GPU inference budgets under load is the **Key-Value (KV) cache** - consuming up to 42.95 GB per 128K GQA session (343.60 GB under MHA) and saturating HBM memory bandwidth long before compute units reach peak FLOPs.

When we scaled high-throughput ranking and NLP systems at Twitter, managing per-request state cleanly dictated fleet capacity far more than raw model size. In autoregressive LLMs, the KV cache *is* that per-request state - growing linearly with both sequence length and concurrent batch size until it crowds out everything else in High Bandwidth Memory (HBM). In this article, I work through the exact byte and HBM-bandwidth math behind KV-cache growth, show why contiguous memory allocation strands over half of physical VRAM, and compare the architectural levers that govern production capacity.

## Why Autoregressive Decoding Must Cache State

Decoder-only Transformers generate text one token at a time, conditioning each new token on every preceding token in the prompt and generated response. Without caching, producing token $t$ forces the model to recompute the Key and Value projection vectors for tokens $1$ through $t - 1$ from scratch on every single step. Generating each next word without a cache is equivalent to re-reading an entire novel from page one - causing total decoding FLOPs across an $N$-token sequence to scale quadratically ($\mathcal{O}(N^2)$).

To convert quadratic recomputation into linear work per step, inference engines store each token's computed Key and Value tensors in GPU VRAM as soon as the token is processed. Subsequent decode steps simply append the new token's K and V vectors and attend over the cached history. Caching eliminates redundant FLOPs, but trades a compute bottleneck for an unforgiving dynamic memory footprint.

## The Exact KV-Cache Byte Math (MHA vs. GQA on 70B)

Rather than guessing VRAM headroom, calculate the exact memory cost per token directly from the model's architecture. At precision byte-width `b_prec` (`2` bytes for `FP16`/`BF16`, `1` byte for `FP8`), storing Key and Value states across $L$ Transformer layers requires:

<div>$$b_{\mathrm{kv}} = 2 \times L \times H_{\mathrm{kv}} \times d_{\mathrm{head}} \times b_{\mathrm{prec}} \quad (\text{MHA / GQA}), \qquad b_{\mathrm{kv}}^{\mathrm{MLA}} = L \times (d_c + d_R) \times b_{\mathrm{prec}}$$</div>

Simultaneously, maximum sustainable concurrent batch size at context length $S$ is bounded jointly by the **VRAM capacity OOM wall** and the **HBM bandwidth inter-token latency (ITL) wall**:

<div>$$B_{\max}(S) = \left\lfloor \min\!\left( \frac{\alpha \, M_{\mathrm{HBM}} - M_{\mathrm{weights}}}{S \cdot b_{\mathrm{kv}}},\; \frac{\eta \, BW_{\mathrm{HBM}} \, \mathrm{ITL}_{\mathrm{SLA}} - M_{\mathrm{weights}}}{S \cdot b_{\mathrm{kv}}} \right) \right\rfloor$$</div>

On an 80-layer 70B-parameter model (`d_head = 128`, static weights $\approx 140\text{ GB}$ in `BF16` across two `80 GB H100`s, or $\approx 70\text{ GB}$ in `FP8` on Hopper/Blackwell):

*   **Standard Multi-Head Attention (MHA, `H_kv = 64`, `BF16`):** Each token consumes $2 \times 80 \times 64 \times 128 \times 2 = \mathbf{2.62\text{ MB / token}}$. A single 8,192-token RAG request consumes **21.47 GB** of KV cache alone - exhausting remaining headroom on a `2x 80 GB H100` `BF16` deployment with just one user.
*   **Grouped-Query Attention (GQA, `H_kv = 8`, `BF16`):** Sharing 8 KV heads across 64 Query heads (as in Llama-3.3-70B) cuts the cache footprint $8\times$ to **327.7 KB / token** (**2.68 GB** per 8,192-token request, or **1.34 GB** with `FP8` KV cache). Even with GQA, 32 concurrent 8K-token sessions require **85.9 GB** of `BF16` KV state - and on high-VRAM nodes like `2x H200` (`282 GB`), the HBM bandwidth SLA term triggers `> 25 ms/tok` P99 breaches at ~60% memory occupancy long before a single OOM occurs.

{% include executable-figure.html type="kv-cache-math" %}

### Quick Reference: 8K to 128K Context Window KV-Cache Size in Bytes & GB

When sizing long-context RAG or agent sessions (such as calculating a **128K context window in bytes**), multiplying per-token KV state across $131,072$ tokens reveals why naive full-attention caching hits HBM walls long before model weights do - and why architectures requiring bounded **$\mathcal{O}(1)$ KV-cache memory** pair global layers with fixed sliding-window attention (capping cached state at window $W$, e.g., $W = 4{,}096$ tokens regardless of total prompt length) or low-rank **Multi-Head Latent Attention (MLA)**:

<div tabindex="0" role="region" aria-labelledby="kv-byte-ref-caption" class="table-wrapper">
  <table>
    <caption id="kv-byte-ref-caption" class="visually-hidden">Per-request KV-cache size in bytes and gigabytes from 8K to 128K context windows across MHA, GQA, FP8, and O(1) sliding window architectures</caption>
    <thead>
      <tr>
        <th scope="col">Model &amp; KV precision</th>
        <th scope="col">Bytes / token</th>
        <th scope="col">8K context</th>
        <th scope="col">32K context</th>
        <th scope="col">128K context (131,072 tok)</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row">70B MHA (FP16, 64 KV heads)</th>
        <td>2,621,440 B (2.62 MB)</td>
        <td>21.47 GB</td>
        <td>85.90 GB</td>
        <td>343.60 GB (3.44e11 B)</td>
      </tr>
      <tr>
        <th scope="row">70B GQA (FP16, 8 KV heads)</th>
        <td>327,680 B (327.7 KB)</td>
        <td>2.68 GB</td>
        <td>10.74 GB</td>
        <td>42.95 GB (4.29e10 B)</td>
      </tr>
      <tr>
        <th scope="row">70B GQA (FP8 KV cache)</th>
        <td>163,840 B (163.8 KB)</td>
        <td>1.34 GB</td>
        <td>5.37 GB</td>
        <td>21.47 GB (2.15e10 B)</td>
      </tr>
      <tr>
        <th scope="row">8B GQA (FP16, 32 layers, 8 KV heads)</th>
        <td>131,072 B (131.1 KB)</td>
        <td>1.07 GB</td>
        <td>4.29 GB</td>
        <td>17.18 GB (1.72e10 B)</td>
      </tr>
      <tr>
        <th scope="row">80-Layer MLA (BF16, d_c = 512 + d_R = 64)</th>
        <td>92,160 B (92.2 KB)</td>
        <td>0.75 GB</td>
        <td>3.02 GB</td>
        <td>12.08 GB (1.21e10 B)</td>
      </tr>
      <tr>
        <th scope="row">70B Sliding-Window O(1) cap (W = 4,096, GQA FP16)</th>
        <td>327,680 B up to W</td>
        <td>1.34 GB (capped)</td>
        <td>1.34 GB (O(1) capped)</td>
        <td>1.34 GB (O(1) capped)</td>
      </tr>
    </tbody>
  </table>
</div>

## Why Contiguous Allocation Strands Over Half of GPU VRAM

Raw cache math is only half the failure story; the sharper leak in naive serving stacks is memory fragmentation. Early deep learning runtimes expected every sequence's KV cache to occupy one contiguous tensor in physical VRAM. Because an inference server cannot predict ahead of time whether a prompt will terminate after 25 output tokens or 2,048 output tokens, it must reserve a contiguous slice sized for the maximum allowed sequence length upfront.

That worst-case reservation turns an H100's HBM into Swiss cheese. A request that reserves 2 GB for a 4,096-token ceiling and finishes after 150 tokens locks 95% of its reserved slice idle until completion. Across heterogeneous production traffic, contiguous allocation routinely leaves **50% to 60% of physical VRAM technically unallocated to real tokens yet unusable by queued requests**, triggering premature OOM crashes and throttling batch size well below the GPU's compute ceiling.

## Three Complementary Architectural Levers

Solving KV-cache pressure requires combining model-level parameterization, runtime memory management, and kernel-level SRAM tiling - each attacking a distinct layer of the bottleneck.

### 1. Grouped-Query Attention (Model Architecture)

Choosing or training models with **GQA** (or Multi-Head Latent Attention, which compresses KV representations into a low-rank latent vector) reduces the bytes stored *and* read per token by $4\times$ to $8\times$ with minimal degradation in modeling quality. Because decode latency is bounded by HBM bandwidth, shrinking the KV tensor directly improves both maximum batch concurrency and per-token latency.

### 2. Virtualized Paging (PagedAttention)

Borrowed from operating-system virtual memory, **PagedAttention** (pioneered in vLLM) breaks each request's KV cache into small, fixed-size blocks (typically 16 tokens) stored non-contiguously across physical VRAM and stitched together via a lightweight block table. Memory is allocated lazily one block at a time as tokens are generated, collapsing internal fragmentation from 50%+ down to under 4% (strictly the partially filled final block).

### 3. IO-Aware SRAM Tiling (FlashAttention)

While GQA shrinks cache size and PagedAttention eliminates wasted space, **FlashAttention** optimizes how attention kernels move data across the GPU memory hierarchy. By tiling Query, Key, and Value blocks inside fast on-chip SRAM and computing online softmax without materializing the full $N \times N$ attention matrix in slower HBM, FlashAttention cuts HBM traffic dramatically and accelerates long-context prefill without changing mathematical outputs.

<div tabindex="0" role="region" aria-labelledby="kv-cache-table-caption" class="table-wrapper">
  <table>
    <caption id="kv-cache-table-caption" class="visually-hidden">Comparison of KV-cache optimization levers across model architecture, runtime memory, and kernels</caption>
    <thead>
      <tr>
        <th scope="col">Optimization lever</th>
        <th scope="col">Layer targeted</th>
        <th scope="col">Mechanism</th>
        <th scope="col">Primary VRAM and latency impact</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row">Contiguous MHA baseline</th>
        <td>Model + runtime</td>
        <td>Pre-allocates max-length contiguous KV tensors per head</td>
        <td>2.62 MB/tok (70B); 50%+ wasted VRAM to fragmentation</td>
      </tr>
      <tr>
        <th scope="row">Grouped-Query Attention (GQA)</th>
        <td>Model architecture</td>
        <td>Shares 1 KV head across 4-8 Query heads</td>
        <td>4x-8x smaller KV footprint (328 KB/tok on 70B)</td>
      </tr>
      <tr>
        <th scope="row">PagedAttention (vLLM / SGLang)</th>
        <td>Serving runtime</td>
        <td>Non-contiguous 16-token blocks mapped via block table</td>
        <td>&lt; 4% internal fragmentation; 2x-3x higher batch size</td>
      </tr>
      <tr>
        <th scope="row">FlashAttention</th>
        <td>CUDA kernel</td>
        <td>Fuses tiled attention inside on-chip SRAM</td>
        <td>Eliminates N x N HBM writes; accelerates long prefill</td>
      </tr>
    </tbody>
  </table>
</div>

## When NOT to Compress the KV Cache: Negative Crossover &amp; Decision Matrix

Aggressive KV-cache compression (`INT4` quantization, fixed `O(1)` sliding-window eviction, or cross-node tensor parallelism) is counterproductive when static model weights dominate HBM traffic or when downstream tasks depend on exact full-document recall. Verify whether a workload is weight-bound, KV-capacity-bound, or KV-bandwidth-bound in the [GPU Roofline and Margin Simulator](/labs/gpu-roofline-margin-calculator/) before trading precision for memory.

| Operating Regime | Fragile Default | Production Architecture | Measured Latency / Cost Impact |
| :--- | :--- | :--- | :--- |
| Short-context routing or extraction (&le; 2K tokens, Batch &le; 8) | Uncalibrated `INT4` KV quantization or multi-node TP split | Single-node `FP8` weights + standard `BF16` GQA KV cache | Weights drive &gt; 92% of HBM reads; avoids 4-9 pt accuracy drop for &lt; 2% ITL delta |
| Long-document legal/financial RAG (32K-128K exact citation) | Pure `O(1)` sliding-window attention (`W = 4,096`) across all layers | GQA-8 or MLA with per-head calibrated `FP8` KV (`BF16` boundary layers) | Preserves early-document recall (avoids 30%+ citation drop) while halving KV VRAM to 21.5 GB |
| High-concurrency 32K+ serving on H200/B200 (Batch &ge; 32, &lt; 25 ms/tok SLA) | Sizing concurrency purely to 90% VRAM capacity in `BF16` | Bandwidth-capped admission control + `FP8` KV + prefix caching | Prevents &gt; 80 ms/tok HBM bandwidth stall that triggers at 60% VRAM occupancy |
| Ultra-long 128K+ multi-agent sessions on tight GPU budgets | Legacy MHA or unquantized 70B GQA (43-344 GB KV / req) | Low-rank MLA (92.2 KB/tok `BF16`) or hybrid global + sliding-window layers | Shrinks 128K KV state 3.6x-28x (to 6-12 GB), saving \$15,000+/mo per replica fleet |

## Conclusion and Architectural Trade-offs

When sizing an inference cluster, model weights are only the admission ticket; **concurrency times average context length times KV bytes per token** - bounded jointly by HBM capacity and per-token HBM bandwidth - determines the actual hardware bill. Compute both ceilings before committing to a model family or context window SLA.

Keep two additional production trade-offs in mind when pushing past 32K contexts: **`FP8` KV-cache quantization** halves remaining KV VRAM and HBM read traffic on Hopper and Blackwell GPUs, though boundary layers (typically the first two and final two Transformer layers) carry attention-sink outliers that require per-head scaling factors calibrated on real production prompts rather than generic web text. In the companion breakdown on [PagedAttention](/pagedattention-vllm/), I walk through how block tables, hash-addressed prefix caching, and iteration-level scheduling reclaim stranded capacity across existing GPU fleets.
