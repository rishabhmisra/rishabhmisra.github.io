---
layout: post
type: blog
title: "When NOT to Use an Agent: The 15ms SLM Complexity Router"
comments: true
mathjax: false
summary: "Why multi-step agent loops decay as 0.90^5 in production, and how a distilled 1B-3B gatekeeper cuts enterprise routing cost by over 90%."
image: "/images/blog/slm-agent-complexity-router.png"
show_hero: true
last_modified_at: 2026-12-23
---

The single most expensive architectural mistake in enterprise AI right now is deploying an autonomous, multi-step 70B+ agent to do the job of a 50-millisecond deterministic workflow.

Speaking on this theme across Europe earlier this year - from Driving AI in Copenhagen to AGNTCon in Amsterdam - and leading post-trained query routing for Rovo and Search at Atlassian reinforced one core systems law: **autonomy is a tax, and every query must earn it**.

## The Compounding Reliability Math of Multi-Step Loops

In an isolated demo notebook, a tool-calling agent that picks the right action and schema 90% of the time feels magical. In production at scale, multi-step autonomy compounds failures multiplicatively:

*   **Reliability Decay:** Over a 5-step reasoning-and-tool loop, 90% per-step accuracy drops end-to-end task completion to `0.90^5 = 59%`.
*   **Token Amplification:** Every intermediate tool payload and retry appends thousands of tokens to the growing scratchpad, inflating prefill compute quadratically across steps.
*   **Tail-Latency Explosion:** What could have been a sub-second answer stretches P95 latency from **400ms past 8+ seconds**, breaking interactive UX.

## The 3-Tier Complexity Gatekeeper (~15ms)

Look closely at real enterprise assistant traffic and you will find that the vast majority of user requests do not want open-ended planning. Instead of waking up a frontier reasoning loop on every keystroke, place a compact, post-trained **1B-3B Small Language Model (SLM) router** (~15ms inference on a quantized GPU slice) at the front door to partition traffic into three strict tiers:

1.  **Tier 1 - Deterministic API / SQL (~50% of Traffic · <50 ms):** Queries like *"Show my open Jira tickets from last week"* or *"Check order #4821 status"* have zero reasoning ambiguity. Extract typed slots and execute deterministic code with 99.9% reliability.
2.  **Tier 2 - Single-Pass Modular RAG (~35% of Traffic · ~600 ms):** Queries like *"Summarize our Q3 search relevance RFCs"* need hybrid retrieval, cross-encoder reranking, and one grounded synthesis pass - with a fixed latency budget and zero autonomous loops.
3.  **Tier 3 - Bounded Multi-Step Agent (~15% of Traffic · Max 3-4 Steps):** Reserve iterative planning strictly for genuinely ambiguous, cross-system investigations (e.g., correlating a latency spike across logs, recent deploys, and incident tickets). Even here, enforce hard step caps (3-4 hops) and deterministic policy interlocks before any state-mutating write tool executes.

<div tabindex="0" role="region" aria-labelledby="agent-router-table-caption" class="table-wrapper">
  <table>
    <caption id="agent-router-table-caption" class="visually-hidden">3-Tier Enterprise Query Routing Matrix Governed by a 15ms SLM Gatekeeper</caption>
    <thead>
      <tr>
        <th scope="col">Execution Tier</th>
        <th scope="col">Typical Traffic Share</th>
        <th scope="col">P95 Latency &amp; Reliability</th>
        <th scope="col">Architectural Control Boundary</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row">Tier 1: Deterministic API / SQL</th>
        <td>~50% of queries</td>
        <td>&lt; 50 ms · 99.9% deterministic</td>
        <td>Typed parameter extraction into compiled API / GraphQL / SQL</td>
      </tr>
      <tr>
        <th scope="row">Tier 2: Single-Pass Modular RAG</th>
        <td>~35% of queries</td>
        <td>~600 ms · Fixed 1-pass budget</td>
        <td>Pre-filtered hybrid retrieve -&gt; cross-encoder rerank -&gt; 1 synthesis</td>
      </tr>
      <tr>
        <th scope="row">Tier 3: Bounded Agent Loop</th>
        <td>~15% of queries</td>
        <td>2.5 - 6.0 s · Multi-hop synthesis</td>
        <td>Capped at 3-4 tool steps + deterministic write-action interlocks</td>
      </tr>
    </tbody>
  </table>
</div>

## How to Distill the 15ms Router Without Hand-Labeling 100K Logs

Teams often stall on tiered routing because they assume training a custom 1B-3B classifier requires months of human annotation. You can bootstrap a high-precision router in days using **cost-aware offline replay**:

1.  Sample **10,000 anonymized historical production queries** across your traffic distribution.
2.  Replay every query offline through all three execution tiers (Tier 1, Tier 2, and Tier 3) and score the outputs against a debiased golden evaluation rubric.
3.  Assign each query a **silver routing label** equal to the *cheapest, lowest-latency tier* that passed the quality bar.
4.  Supervised fine-tune (plus lightweight preference alignment around boundary cases) a 1B-3B open-weight model on those silver labels.

In practice, this offline replay pipeline routinely reaches **~94% routing precision** while cutting routing inference cost by **over 90%** compared to calling a frontier proprietary LLM as your router. Let small models decide how hard the problem is before waking up heavy silicon.
