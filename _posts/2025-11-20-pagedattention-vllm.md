---
layout: post
type: blog
title: "You Don't Need More H100s: Understanding PagedAttention"
comments: true
mathjax: false
summary: "How PagedAttention decouples logical and physical VRAM to cut KV-cache waste from 60% to under 4%, unlock Copy-on-Write prefix sharing, and enable continuous batching."
image: "/images/blog/paged-attention.svg"
show_hero: true
executable_figure: true
last_modified_at: 2026-12-26
keywords: ["PagedAttention vLLM architecture", "KV cache fragmentation", "Copy-on-Write prefix caching", "continuous batching LLM serving", "multi-tenant GPU VRAM utilization"]
---

"We are hitting Out-Of-Memory crashes under peak traffic; we need to order more H100s." That reflex is one of the costliest mistakes engineering teams make when scaling Large Language Models (LLMs). Before adding silicon, inspect your actual KV-cache utilization: under naive contiguous allocation, teams routinely leave 50% to 60% of physical GPU VRAM reserved yet empty.

The constraint is rarely total memory capacity; it is treating GPU memory as a rigid physical bucket rather than virtual memory. By borrowing classic operating-system paging, **PagedAttention** (introduced by vLLM) decouples logical token sequences from physical VRAM layout, collapses memory waste below 4%, enables **Copy-on-Write (CoW) prefix sharing**, and unlocks iteration-level **Continuous Batching** for 2x to 4x higher throughput on the exact same hardware.

## Why Contiguous Allocation Causes Premature OOMs

As derived in the companion breakdown on [KV-cache memory math](/kv-cache-silent-killer/), autoregressive decoding stores growing Key and Value tensors for every active request. Early serving stacks (such as vanilla PyTorch and static TensorRT buffers) required each request's KV cache to reside in a single contiguous chunk of physical VRAM. Because output length is unknown before generation finishes, the allocator must over-provision each slot to `max_model_len`.

In real traffic where median answers are 180 tokens against a 4,096-token ceiling, three separate leaks compound at once: **internal fragmentation** (reserved slots inside an active sequence that are never written), **reservation waste** (future slots held exclusively while the response slowly streams out), and **external fragmentation** (gaps between finished sequences too small to fit a new 4,096-token allocation). The cluster triggers OOM errors while more than half of its HBM contains nothing useful.

## Virtualizing KV Memory: Logical Blocks, Physical Blocks, and Block Tables

PagedAttention resolves all three leaks by applying OS virtual memory directly to attention tensors. Instead of allocating one monolithic buffer per sequence, the runtime divides physical GPU KV memory into fixed-size **physical blocks**, each holding the Key and Value vectors for exactly `B` tokens (typically `B = 16`). From the model's perspective, a request's token sequence remains a clean contiguous array of **logical blocks** (`Logical Block 0`, `Logical Block 1`, ...).

A lightweight per-request **Block Table** translates each logical block index to its physical block address in VRAM alongside a fill counter tracking how many of the `B` slots are occupied. Physical blocks can live scattered anywhere across GPU memory, and a new physical block is claimed lazily only when the previous block reaches token `B`. Internal waste can occur strictly in the single trailing block of an active sequence - bounding average memory waste to `B / 2` tokens per request (under 4% in practice).

{% include executable-figure.html type="paged-attention" %}

## Copy-on-Write Prefix Sharing and Continuous Batching

Virtualizing KV blocks unlocks two architectural wins that go far beyond eliminating fragmentation.

### 1. Zero-Copy Prefix Sharing via Reference Counting

Enterprise assistants, RAG pipelines, and agent routers send identical 2,000- to 4,000-token system prompts and tool schemas on every single request, and decoding techniques like parallel sampling or beam search branch from identical prompt prefixes. With block tables, multiple requests simply point their initial logical blocks to the **exact same physical KV blocks** in VRAM, tracked via a reference count (`ref_count > 1`). Memory is duplicated lazily via **Copy-on-Write (CoW)** only at the exact block where two sequences diverge onto different generated tokens - saving gigabytes of VRAM and eliminating redundant prefill compute simultaneously.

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

## Conclusion and Architectural Trade-offs

Changing how software maps logical sequences onto physical HBM routinely yields a 2x to 4x throughput gain before you spend a dollar on additional accelerators.

Two tuning trade-offs still require profiling on your real workload. First, **`block_size` (`B`)** trades memory tightness against kernel efficiency: tiny blocks (e.g., `B = 8`) minimize trailing-block waste further but increase block-table indirection and reduce coalesced HBM read efficiency during attention kernels, whereas oversized blocks (`B = 64` or `128`) re-introduce trailing waste on short outputs (`B = 16` or `32` is the standard H100 sweet spot). Second, PagedAttention alone does not cure **prefill-induced tail latency**: if one user submits a 2,048-token image or 12K-token document into a shared continuous batch, pair PagedAttention with [Chunked Prefill](/multimodal-vision-tax-chunked-prefill/) so active text decodes never stall behind a monolithic prefill step.
