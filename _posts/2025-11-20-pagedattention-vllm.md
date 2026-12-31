---
layout: post
type: blog
title: "Before Ordering More H100s: Understanding PagedAttention"
description: "How PagedAttention virtualizes GPU KV-cache memory to cut fragmentation from 60% below 4%, enable hash-addressed prefix caching & Copy-on-Write, and scale continuous batching."
comments: true
mathjax: true
summary: "How PagedAttention decouples logical and physical VRAM to cut KV-cache waste from 60% to under 4%, unlock shared prefix caching, and scale continuous batching."
image: "/images/blog/paged-attention.svg"
show_hero: true
executable_figure: true
last_modified_at: 2026-12-31
keywords: ["PagedAttention vLLM architecture", "KV cache fragmentation", "Copy-on-Write prefix caching", "continuous batching LLM serving", "multi-tenant GPU VRAM utilization"]
---

"We are hitting Out-Of-Memory crashes under peak traffic; we need to order more H100s." That reflex routinely commits teams to an extra \$25,000-\$30,000/month per `8x H100` node while existing accelerators sit half-empty. Under naive contiguous allocation, LLM clusters trigger OOM errors with 50% to 60% of physical KV-cache HBM reserved yet holding zero active tokens.

The constraint is rarely total memory capacity; it is treating GPU memory as a rigid physical bucket rather than virtual memory. By borrowing classic operating-system paging, **PagedAttention** (introduced by vLLM) decouples logical token sequences from physical VRAM layout, collapses memory waste below 4%, enables **Copy-on-Write (CoW) prefix sharing**, and unlocks iteration-level **Continuous Batching** for 2x to 4x higher throughput on the exact same hardware.

## Why Contiguous Allocation Causes Premature OOMs

As derived in the companion breakdown on [KV-cache memory math](/kv-cache-silent-killer/), autoregressive decoding stores growing Key and Value tensors for every active request. Early serving stacks (such as vanilla PyTorch and static TensorRT buffers) required each request's KV cache to reside in a single contiguous chunk of physical VRAM. Because output length is unknown before generation finishes, the allocator must over-provision each slot to `max_model_len`.

In real traffic where median answers are 180 tokens against a 4,096-token ceiling, three separate leaks compound at once: **internal fragmentation** (reserved slots inside an active sequence that are never written), **reservation waste** (future slots held exclusively while the response slowly streams out), and **external fragmentation** (gaps between finished sequences too small to fit a new 4,096-token allocation). The cluster triggers OOM errors while more than half of its HBM contains nothing useful.

## Virtualizing KV Memory: Logical Blocks, Physical Blocks, and Block Tables

PagedAttention resolves all three leaks by applying OS virtual memory directly to attention tensors. Instead of allocating one monolithic buffer per sequence, the runtime divides physical GPU KV memory into fixed-size **physical blocks**, each holding the Key and Value vectors for exactly `B` tokens (typically `B = 16`). From the model's perspective, a request's token sequence remains a clean contiguous array of **logical blocks** (`Logical Block 0`, `Logical Block 1`, ...).

A lightweight per-request **Block Table** translates each logical block index to its physical block address in VRAM alongside a fill counter tracking how many of the `B` slots are occupied. Physical blocks can live scattered anywhere across GPU memory, and a new physical block is claimed lazily only when the previous block reaches token `B`. Internal waste occurs strictly in the single trailing block of an active sequence:

<div>$$N_{\mathrm{paged}} = \left\lfloor \frac{M_{\mathrm{kv}} / b_{\mathrm{kv}} - G \left\lceil \frac{S_{\mathrm{pre}}}{B} \right\rceil B}{\bar{S}_{\mathrm{uniq}} + \frac{B - 1}{2}} \right\rfloor, \qquad \varepsilon_{\mathrm{frag}}(B) = \frac{B - 1}{2 \bar{S}_{\mathrm{uniq}} + B - 1}$$</div>

On a `2x H100` node with `48,828` KV token slots (`16 GB` usable KV pool on `70B GQA` `FP16`), contiguous reservation at `max_model_len = 4,096` caps concurrency at `11` requests, whereas PagedAttention (`B = 16`) with one shared `3,072`-token agent prefix ($G = 1$) and `380` mean unique tokens supports `118` concurrent requests (`10.7x` higher batch capacity) at `1.9%` trailing fragmentation.

{% include executable-figure.html type="paged-attention" %}

## Copy-on-Write Prefix Sharing and Continuous Batching

Virtualizing KV blocks unlocks two architectural wins that go far beyond eliminating fragmentation.

### 1. Zero-Copy Prefix Sharing via Reference Counting

Enterprise assistants, RAG pipelines, and agent routers send identical 2,000- to 4,000-token system prompts and tool schemas on every request, while parallel sampling and beam search branch from shared prefixes. Modern paged runtimes (vLLM Automatic Prefix Caching and SGLang RadixAttention) deduplicate full prefix blocks across independent requests via cumulative content hashes (salted by `tenant_id` and ACL epoch in multi-tenant deployments to prevent cache-hit timing leaks) and track shared physical KV blocks via reference counts (`ref_count > 1`). Memory is duplicated lazily via **Copy-on-Write (CoW)** strictly at the trailing block where two branched sequences diverge onto different tokens - reclaiming gigabytes of VRAM and skipping redundant prefill FLOPs simultaneously.

### 2. Iteration-Level Continuous Batching

Under legacy request-level static batching, if 15 requests in a batch finish in 40 tokens while one outlier generates 1,000 tokens, those 15 GPU slots sit idle waiting for the straggler to complete. Because PagedAttention allocates and frees memory at the granularity of individual 16-token blocks, **Continuous Batching** schedules work at every single forward-pass iteration: the instant one sequence emits its end-of-sequence token, its physical blocks return to the free pool immediately and a waiting request enters the active batch on the very next iteration.

<div tabindex="0" role="region" aria-labelledby="paged-table-caption" class="table-wrapper">
  <table>
    <caption id="paged-table-caption" class="visually-hidden">Contiguous static serving compared with PagedAttention, Copy-on-Write sharing, and continuous batching</caption>
    <thead>
      <tr>
        <th scope="col">System dimension</th>
        <th scope="col">Contiguous static allocation</th>
        <th scope="col">PagedAttention + continuous batching</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row">KV-cache memory layout</th>
        <td>Single pre-allocated contiguous buffer sized to max length</td>
        <td>Non-contiguous fixed-size blocks mapped via Block Table</td>
      </tr>
      <tr>
        <th scope="row">Internal and external waste</th>
        <td>50%-60%+ VRAM stranded in reserved-but-empty slots</td>
        <td>Under 4% waste (bounded to final partial block only)</td>
      </tr>
      <tr>
        <th scope="row">Shared prompt handling</th>
        <td>Duplicates system prompt KV tensors per active request</td>
        <td>Copy-on-Write reference counting across shared physical blocks</td>
      </tr>
      <tr>
        <th scope="row">Batch scheduling and yield</th>
        <td>Request-level static batching stalled by longest output</td>
        <td>Iteration-level insertion; 2x-4x higher throughput on identical GPUs</td>
      </tr>
    </tbody>
  </table>
</div>

## When NOT to Use Fine-Grained Paging: Negative Crossover &amp; Decision Matrix

Virtualizing KV memory into 16-token blocks is not free: block-table gather indirection, optimistic over-admission during long reasoning bursts, and unsalted cross-tenant prefix hashes introduce distinct latency and security failure modes that teams can stress-test in the [10M-QPS GPU Serving Simulator](/labs/survive-10m-qps/) and the [ACL-Filtered HNSW and Multi-Tenant KV Prefix-Cache Lab](/labs/acl-rag-hnsw-explorer/).

| Operating Regime | Fragile Default | Production Architecture | Measured Latency / Cost Impact |
| :--- | :--- | :--- | :--- |
| Uniform-length offline batch scoring (fixed &le; 256 tok, saturated GPU) | Fine-grained `B = 16` non-contiguous paging | Static contiguous buffers captured inside CUDA Graphs | Eliminates 5%-12% block-gather kernel overhead when fragmentation is near 0% |
| Multi-tenant enterprise RAG with strict RBAC data isolation | Global unsalted SHA-256 / Radix prefix block sharing | Two-tier global tool prefix + `(tenant_id, acl_epoch)` salted RAG blocks | Closes 49 ms vs. 242 ms TTFT cache-hit timing side-channel across roles |
| Concurrent test-time reasoning bursts (4K-16K thinking tokens) | Optimistic admission up to 100% free physical blocks at prefill | Token-budget admission headroom (20%-25% reserve) + chunked prefill | Prevents mid-decode preemption thrashing over 64 GB/s PCIe swap (52x slower than HBM3) |
| Hopper/Blackwell MLA or hybrid Mamba-Attention models | Legacy `B = 8` or `B = 16` uniform attention block tables | Coalesced `B = 64` TMA page blocks + dedicated recurrent-state slot pools | Improves HBM read coalescing 1.3x-1.6x while avoiding 40%+ SSM state padding waste |

## Conclusion and Architectural Trade-offs

Changing how the serving runtime maps logical sequences onto physical HBM routinely yields a 2x to 4x throughput gain before committing an extra \$1 to additional accelerators.

Three operational trade-offs still require profiling against real production traffic. First, **`block_size` (`B`)** trades memory tightness against kernel coalescing: tiny blocks (`B = 8`) shrink trailing waste but increase block-table gather indirection, whereas `B = 16` or `32` balances standard GQA kernels on H100 and `B = 64` suits compressed MLA latents on Hopper TMA. Second, lazy block allocation can over-admit concurrent reasoning traces that expand to 8K+ output tokens mid-decode, exhausting free blocks and triggering preemption recomputation or slow PCIe swap (`~64 GB/s` vs. `3.35 TB/s` HBM3) unless admission control holds a 20% token reserve. Third, PagedAttention alone does not cure **prefill-induced tail latency**: when a user submits a 2,048-token image or 12K-token document into a shared batch, pair PagedAttention with [Chunked Prefill](/multimodal-vision-tax-chunked-prefill/) so active decodes never stall behind a monolithic prefill step.
