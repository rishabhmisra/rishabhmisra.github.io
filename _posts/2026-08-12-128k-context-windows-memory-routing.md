---
layout: post
type: blog
title: "128K Context Windows Didn't Kill Memory Routing"
comments: true
mathjax: true
summary: "Why stuffing 100K raw tokens into every prompt exhausts multi-tenant KV caches, and how a 3-layer ~700-token memory stack cuts TTFT 30x."
image: "/images/blog/context-memory-routing.svg"
show_hero: true
last_modified_at: 2026-12-31
keywords: ["128K long context vs RAG cost", "tiered agent memory routing", "KV prefix cache invalidation", "Time To First Token TTFT optimization", "context window token economics"]
---

Stuffing 100,000 raw history tokens into every 70B assistant call stretches P95 Time-To-First-Token (TTFT) to ~4.8 seconds and burns ~\$16.50 in dedicated `4x H100` GPU time per 1,000 requests (over \$80-\$120 at commercial API rates) - compared with ~160 ms and ~\$0.20 per 1,000 requests when routing through a ~700-token tiered memory stack. Every 128K-to-2M long-context release revives the claim that Retrieval-Augmented Generation (RAG) and memory routing are dead, yet multi-tenant load tests consistently expose that 80x unit-cost gap within hours.

Supporting a 128,000-token context window in a notebook benchmark does not turn raw prompt stuffing into a viable multi-tenant memory architecture. In this article, I explain why dumping 100K tokens of history per call degrades latency, concurrency, and recall simultaneously; present the **three-layer ~700-token memory stack** that resolves both slow-moving preferences and fast-moving session intent; and highlight the left-to-right prefix-hashing bug that silently drops cache hit rates to zero.

## Why Raw Context Dumping Is a Self-Inflicted KV-Cache DDoS

Under live concurrency, prefill latency and per-request KV footprint for a prompt of total length $S$ with `S_hit` cached static prefix tokens scale as:

<div>$$T_{\text{TTFT}}(S, S_{\text{hit}}) = T_{\text{ret}} + \frac{2 P_{\text{active}} (S - S_{\text{hit}}) + 2 L d_{\text{model}} \left(S^2 - S_{\text{hit}}^2\right)}{p \cdot F_{\text{peak}} \cdot \eta_{\text{MFU}}}, \qquad V_{\text{KV}}(S) = 2 L n_{\text{kv}} d_{\text{head}} b_{\text{kv}} S$$</div>

Pushing unfiltered click logs, issue histories, or document corpora directly into every prompt (`S = 100,000`, `S_hit = 0`) fails along three orthogonal dimensions:

1.  **Latency collapse:** Causal self-attention prefill scales quadratically (`O(S^2)`) once sequence length crosses 16K-32K tokens. On a `4x H100-80GB` (`TP = 4`) 70B replica, expanding an active prompt from ~700 curated tokens (`~106 TFLOPs`) to 100,000 uncached tokens (`~27 PFLOPs`) stretches P95 TTFT from **~160 ms to 4.8 seconds**.
2.  **VRAM exhaustion:** On an 80-layer 70B model with 8-head Grouped-Query Attention (`320 KiB/token` in `FP16`, `160 KiB/token` in `FP8`), a single 100K-token prompt consumes **~32.8 GB of `FP16` KV-cache VRAM** (~16.4 GB in `FP8`). Across a `4x H100` (`320 GB`) node holding checkpoint weights, just five to eight concurrent uncached 100K requests exhaust the entire free KV pool and trigger queue preemption or PCIe swap thrashing.
3.  **Middle-context signal dilution:** Surrounding the 500 tokens that actually answer a query with 99,000 tokens of historical exhaust dilutes softmax attention mass ("lost in the middle"), degrading answer faithfulness while burning over 50x more prefill compute.

The opposite extreme - truncating history down to only the user's last 10 clicks - fails for a different modeling reason. User intent moves at **two distinct clock speeds**: domain affinity, role context, and recurring collaborations evolve over months, whereas immediate task intent pivots in seconds.

## The Three-Layer ~700-Token Production Memory Stack

Across high-scale personalization and enterprise search/assistant systems built at Attentive and Atlassian, the architecture that consistently wins on both recall and unit economics separates context into three explicit layers matched to those clock speeds:

*   **Layer 1 - byte-identical pinned static prefix (0 ms recompute):** System instructions, formatting rules, and tool schemas sit in a strictly immutable top block pinned inside vLLM or SGLang automatic prefix caching. Zero prefill FLOPs are spent recomputing static boilerplate across requests.
*   **Layer 2 - nightly offline user or workspace summary (~200 tokens):** An asynchronous batch pipeline distills months of noisy interaction logs into a compact, structured profile capturing stable domain preferences, key collaborators, and active projects.
*   **Layer 3 - sub-10 ms online top-K HNSW retrieval (~300 tokens):** At request time, a hybrid dense/lexical Approximate Nearest Neighbor (ANN) lookup fetches only the highest-signal chunks or artifacts relevant to the active session query.

Combined with the live user turn, the active dynamic suffix stays around **~700 high-signal tokens**. Replacing raw long-context dumps with this three-layer stack cuts TTFT roughly **30x (~160 ms vs. 4.8 s)**, reduces token compute spend by **~95%**, and lifts answer faithfulness because every token in the prompt earned its seat.

<div tabindex="0" role="region" aria-labelledby="memory-routing-table-caption" class="table-wrapper">
  <table>
    <caption id="memory-routing-table-caption" class="visually-hidden">Comparison of long-context dumping, naive truncation, and three-layer memory routing</caption>
    <thead>
      <tr>
        <th scope="col">Context architecture</th>
        <th scope="col">Active dynamic tokens</th>
        <th scope="col">70B P95 TTFT and KV footprint</th>
        <th scope="col">Recall and personalization quality</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row">Raw 100K context dump (4xH100, 70B)</th>
        <td>100,000+ uncached log tokens</td>
        <td>~4.8 s TTFT, ~32.8 GB FP16 KV (~16.4 GB FP8), ~16.50 USD / 1K req</td>
        <td>Middle-context dilution; caps node at 5-8 concurrent streams</td>
      </tr>
      <tr>
        <th scope="row">Naive last-10 event truncation</th>
        <td>~250 recent tokens</td>
        <td>~90 ms TTFT, &lt; 0.1 GB KV / req, ~0.12 USD / 1K req</td>
        <td>Fast, but blind to multi-month domain taste and recurring work</td>
      </tr>
      <tr>
        <th scope="row">3-layer memory stack (Prefix + Summary + HNSW)</th>
        <td>~700 dynamic tokens (+ 4K cached prefix)</td>
        <td>~160 ms TTFT, ~1.5 GB shared+dyn KV, ~0.20 USD / 1K req</td>
        <td>Captures both stable taste and sub-second session intent</td>
      </tr>
    </tbody>
  </table>
</div>

## Failure Mode to Audit: Prefix-Cache Timestamp Poisoning

When engineering teams enable Layer 1 prefix caching and observe a mysterious 0% cache hit rate, the bug almost always sits in the first five lines of the system prompt.

Injecting `current_timestamp`, `request_id`, or `user_name` near the top of the system template destroys prefix reuse. Automatic KV prefix caches hash fixed-size token blocks strictly **left-to-right**: mutating a single timestamp token at character 50 changes the hash of that block and every single block following it, forcing full recomputation of 4,000+ static tool definitions on every call. Keep the leading prefix 100% byte-identical across all tenants (as derived in [PagedAttention Copy-on-Write prefix sharing](/pagedattention-vllm/) and demonstrated live in the [multi-tenant KV prefix-cache and RBAC HNSW lab](/labs/acl-rag-hnsw-explorer/)), and append dynamic timestamps, nightly summaries, and retrieved HNSW chunks strictly *after* the static prefix boundary.

## When NOT to Use Three-Layer Memory Routing: Negative Crossover &amp; Decision Matrix

A three-layer retrieval stack is engineered for multi-tenant histories that far outgrow single-call prompt budgets, not for small static corpora or exhaustive single-document audits where chunk boundaries sever cross-clause invariants. Conversely, inside the three-layer stack itself, weighting 24-hour batch summaries heavily during rapid intra-session taste shifts or sharing unsalted KV prefixes across permissioned tenants introduces staleness and security defects - regimes benchmarked in [DriftSID-Bench](/datasets/driftsid-bench/) (`arXiv:2612.42339`) and the [Multi-Tenant KV Prefix-Cache and RBAC HNSW Lab](/labs/acl-rag-hnsw-explorer/).

| Operating Regime | Fragile Default | Production Architecture | Measured Latency / Cost Impact |
| :--- | :--- | :--- | :--- |
| Exhaustive single-document audit (&lt; 80K tok, 15+ follow-up queries on one M&amp;A contract or repo) | Top-K ~300-token HNSW chunk retrieval | Pin full document once in Layer 1 KV prefix cache (`S_hit` = full doc; suffix &lt; 500 tok) | Avoids 15%-30% cross-clause chunking recall loss; 1x 4.2 s cold load, then ~180 ms warm TTFT |
| Small bounded workspace corpus (&lt; 6,000 total tokens across tenant artifacts) | Full 3-layer batch summarizer + embedding + HNSW vector DB | Direct Layer 1/2 static prefix pinning without external vector index | Eliminates vector-DB infra and sync lag at &lt; 220 ms TTFT and ~\$0.35 / 1K req |
| Non-stationary intra-session intent pivots or live incident triage | Fixed weighting on Layer 2 nightly batch summary (24 h staleness) | Recency-gated Layer 3 session retrieval + live event window suppressing stale priors | Prevents 24 h stale-profile drift (`arXiv:2612.42339`) for +15-20 ms retrieval cost |
| Multi-tenant enterprise search with per-document RBAC / ACL permissions | Unsalted global KV prefix cache + post-filtered top-K HNSW | Two-tier tool prefix + ACL-salted RAG KV blocks + inline HNSW/SIMD planner | 0 cross-tenant timing/cache leaks and eliminates empty post-filter recall collapse |

## Conclusion and Architectural Trade-offs

Long context windows did not eliminate memory engineering; they raised the ceiling on what an assistant can synthesize once retrieval isolates the right evidence subset. For high-concurrency interactive products serving thousands of tenants over evolving multi-month histories, combining three-layer memory routing with [KV-cache VRAM budgeting](/kv-cache-silent-killer/) and a [15 ms SLM complexity router](/when-not-to-use-an-agent-complexity-router/) remains unmatched on tail latency, GPU unit economics, and signal-to-noise ratio.
