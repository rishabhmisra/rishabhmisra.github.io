---
layout: post
type: blog
title: "128K Context Windows Didn't Kill Memory Routing"
comments: true
mathjax: false
summary: "Why stuffing 100K raw tokens into every prompt DDoSes your own KV cache, and how a 3-layer ~700-token memory stack cuts TTFT 30x."
image: "/images/blog/context-memory-routing.png"
show_hero: true
last_modified_at: 2026-12-23
---

Every few months, a new long-context model release revives the same claim: *"128K and 1M context windows killed RAG and memory routing."*

Whenever I hear that claim from a team preparing to go to production, I ask to see two numbers from load testing: their cluster GPU bill and their P99 Time-To-First-Token (TTFT).

## Why Raw Context Dumping Is a Self-Inflicted KV-Cache DDoS

Just because a model accepts 128,000 tokens in a notebook does not make stuffing months of raw click logs, ticket histories, or unfiltered documents into every request a viable systems architecture. Under real concurrency, raw context dumping breaks along three axes simultaneously:

1.  **Latency Collapse:** Prefill attention scales super-linearly as sequences stretch. Jumping from an assembled 700-token context to a 100,000-token context routinely pushes TTFT from **~160ms to nearly 5 seconds**.
2.  **VRAM Exhaustion:** On a 70B model (even with Grouped-Query Attention), a single 100K-token request can consume roughly **25 GB of KV-cache memory**. Two or three concurrent requests force queue preemption or swap thrashing across an entire 80 GB GPU.
3.  **Middle-Context Signal Dilution:** Dumping 99,000 tokens of noisy historical exhaust around the 500 tokens that actually matter degrades attention sharpness ("lost in the middle"), hurting accuracy at the exact same moment you pay 50x more compute.

At the opposite extreme, naively truncating history down to only the user's last 10 events fails too. User context moves at **two different clock speeds**: core domain preferences and work habits evolve over months, while active session intent shifts in seconds.

## The 3-Layer ~700-Token Production Memory Stack

Across large-scale personalization and enterprise search/assistant systems I have architected at Attentive and Atlassian, the setup that consistently wins on both quality and serving economics separates context into three explicit layers:

*   **Layer 1 - Byte-Identical Pinned Static Prefix (0 ms Recompute):** System instructions, safety boundaries, and tool schemas sit in a strictly static top prefix hashed into vLLM or SGLang automatic prefix caching. Zero FLOPs are spent recomputing static tokens across turns.
*   **Layer 2 - Nightly Offline User / Workspace Summary (~200 Tokens):** An asynchronous batch pipeline compresses months of noisy interaction logs into a compact, structured profile capturing stable domain affinity, collaborators, and recurring workflows.
*   **Layer 3 - Sub-10ms Online Top-K HNSW Retrieval (~300 Tokens):** At request time, a fast dense/hybrid ANN lookup retrieves only the sharpest chunks or artifacts matching the user's immediate session query.

Assembled together with the live user turn, the active dynamic prompt stays around **~700 high-signal tokens**. Replacing raw long-context dumps with this 3-layer stack delivers roughly **30x faster TTFT (~160ms vs. 4.8s)**, cuts token compute spend by **~95%**, and improves recall because every token inside the context window earned its seat.

<div tabindex="0" role="region" aria-labelledby="memory-routing-table-caption" class="table-wrapper">
  <table>
    <caption id="memory-routing-table-caption" class="visually-hidden">Comparison of Long-Context Dumping vs. Truncation vs. 3-Layer Memory Routing</caption>
    <thead>
      <tr>
        <th scope="col">Context Architecture</th>
        <th scope="col">Active Dynamic Tokens</th>
        <th scope="col">70B P95 TTFT &amp; KV Footprint</th>
        <th scope="col">Recall &amp; Personalization Quality</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row">Raw 100K Context Dump</th>
        <td>100,000+ raw log tokens</td>
        <td>~4.8 s TTFT · ~25 GB KV / req</td>
        <td>Suffers middle-context attention dilution &amp; low concurrency</td>
      </tr>
      <tr>
        <th scope="row">Naive Last-10 Event Truncation</th>
        <td>~250 recent tokens</td>
        <td>~90 ms TTFT · &lt; 0.1 GB KV / req</td>
        <td>Fast, but blind to long-term domain taste &amp; recurring projects</td>
      </tr>
      <tr>
        <th scope="row">3-Layer Memory Stack (Prefix + Summary + HNSW)</th>
        <td>~700 curated tokens (+ cached prefix)</td>
        <td>~160 ms TTFT · ~95% lower spend</td>
        <td>Captures both stable taste and sub-second session intent</td>
      </tr>
    </tbody>
  </table>
</div>

## The Classic Prefix-Cache Bug to Audit Today

If you turn on Prefix Caching for Layer 1 and wonder why your cache hit rate is stuck near 0%, check line 3 of your system prompt.

One of the most common production bugs I see in architecture reviews is injecting `current_timestamp`, `request_id`, or `user_name` right at the top of the system template. Because KV-block prefix caches hash token blocks strictly **left-to-right**, mutating a single timestamp token near character 50 invalidates every single cached block after it - forcing full recomputation of 4,000+ static tool definitions on every call.

Keep the top of your prompt 100% deterministic across all users, and push request-specific metadata (timestamps, user summaries, retrieved HNSW chunks) strictly below the static prefix boundary.
