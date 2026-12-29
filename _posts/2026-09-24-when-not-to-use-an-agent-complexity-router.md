---
layout: post
type: blog
title: "When NOT to Use an Agent: The 15ms SLM Complexity Router"
comments: true
mathjax: true
summary: "Why multi-step agent loops decay as 0.90^5 in production, how a distilled 1B-3B gatekeeper cuts routing cost >90%, and how asymmetric thresholds prevent under-routing failures."
image: "/images/blog/slm-agent-complexity-router.svg"
show_hero: true
last_modified_at: 2026-12-23
keywords: ["when not to use an AI agent", "15ms SLM intent and complexity router", "deterministic workflows vs autonomous agents", "multi-step agent reliability decay", "post-trained open-weight LLM routing"]
---

The costliest architectural anti-pattern in enterprise AI today is invoking an autonomous, multi-step 70B+ agent loop to handle requests that a 50-millisecond deterministic API call or single-pass search pipeline already solves reliably. Speaking on this theme across Europe (at Driving AI in Copenhagen and AGNTCon in Amsterdam) and leading post-trained query routing across Rovo and Search at Atlassian reinforced one systems principle: **autonomy is a latency and reliability tax that every query must earn**.

In this post, I derive why unconstrained multi-step tool loops degrade rapidly at scale, detail how a compact **1B-3B Small Language Model (SLM) complexity router** (~15 ms) partitions traffic into three execution tiers, show how to distill that router from 10K historical logs without manual labeling, and explain why **asymmetric confidence thresholds** prevent silent routing failures in production.

## Why Multi-Step Agent Loops Decay Under Production Load

In an isolated notebook demo, an agent that chooses the right tool, arguments, and stopping condition 90% of the time looks impressive. Across a multi-step reasoning chain in production, independent per-step errors compound multiplicatively:

<div>$$P(\text{end-to-end success}) = p^{k} = 0.90^{5} \approx 59.0\%$$</div>

Even at 90% per-step reliability, a 5-step tool loop fails on roughly two out of every five enterprise requests. Every retry and intermediate tool JSON payload also appends thousands of tokens to the growing context window, driving prefill compute quadratically across steps and stretching P95 latency from **400 ms past 8+ seconds**. Most interactive users abandon search and assistant surfaces well before an autonomous loop finishes reasoning.

## The Three-Tier Complexity Gatekeeper (~15 ms)

Auditing real enterprise assistant traffic reveals that the majority of queries do not require open-ended multi-step planning. Placing a compact, post-trained **1B-3B SLM classifier** (~15 ms inference on a quantized GPU slice) at the entry gate partitions incoming traffic cleanly by actual task complexity:

1.  **Tier 1 - deterministic API or SQL (~50% of traffic · <50 ms):** Requests such as *"Show my open Jira tickets from last week"* or *"Check order #4821 status"* carry zero reasoning ambiguity. Extract typed parameters and run deterministic compiled code with 99.9% reliability.
2.  **Tier 2 - single-pass modular RAG (~35% of traffic · ~600 ms):** Requests such as *"Summarize our Q3 search relevance RFCs"* require permission-filtered hybrid retrieval, cross-encoder reranking, and one grounded synthesis call with a fixed token budget and zero autonomous loops.
3.  **Tier 3 - bounded multi-step agent (~15% of traffic · max 3-4 steps):** Reserve iterative tool planning strictly for genuinely ambiguous, cross-system investigations (e.g., correlating a latency regression across telemetry logs, recent code deploys, and incident tickets). Even inside Tier 3, enforce hard step caps (3 to 4 hops) and deterministic policy interlocks before any state-mutating write tool executes.

<div tabindex="0" role="region" aria-labelledby="agent-router-table-caption" class="table-wrapper">
  <table>
    <caption id="agent-router-table-caption" class="visually-hidden">Three-tier enterprise query routing matrix governed by a 15ms SLM gatekeeper</caption>
    <thead>
      <tr>
        <th scope="col">Execution tier</th>
        <th scope="col">Typical traffic share</th>
        <th scope="col">P95 latency and reliability</th>
        <th scope="col">Control boundary</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row">Tier 1: Deterministic API / SQL</th>
        <td>~50% of queries</td>
        <td>&lt; 50 ms · 99.9% deterministic</td>
        <td>Typed slot extraction into compiled API, GraphQL, or SQL</td>
      </tr>
      <tr>
        <th scope="row">Tier 2: Single-pass modular RAG</th>
        <td>~35% of queries</td>
        <td>~600 ms · Fixed 1-pass budget</td>
        <td>Pre-filtered hybrid retrieve -> rerank -> 1 synthesis pass</td>
      </tr>
      <tr>
        <th scope="row">Tier 3: Bounded agent loop</th>
        <td>~15% of queries</td>
        <td>2.5-6.0 s · Multi-hop synthesis</td>
        <td>Hard 3-4 step cap + external write-action policy interlocks</td>
      </tr>
    </tbody>
  </table>
</div>

## Distilling the Router Without Hand-Labeling 100K Queries

Teams often delay tiered routing because they assume training a custom 1B-3B gatekeeper requires months of human annotation. You can bootstrap a high-precision router in days using **cost-aware offline replay**:

1.  Sample **10,000 anonymized production queries** stratified across product surfaces and query lengths.
2.  Replay every query offline through all three execution tiers (Tier 1, Tier 2, and Tier 3) and score each tier's output against a debiased golden evaluation rubric.
3.  Assign each query a **silver routing label** equal to the *cheapest, lowest-latency tier* that passed the quality threshold.
4.  Apply Supervised Fine-Tuning (SFT) plus lightweight preference alignment around borderline examples to a 1B-3B open-weight model on those silver labels.

In production deployments, this offline replay workflow routinely achieves **~94% routing precision** while cutting routing inference spend by **over 90%** relative to calling a frontier proprietary LLM as an entry router.

## Failure Mode: Asymmetric Routing Errors and Abstention Calibration

A subtle failure mode in complexity routers is optimizing raw 3-class classification accuracy as though all misclassifications cost the same. They do not:

*   **Over-routing (false positive, Tier 1 -> Tier 2):** Sending a simple lookup to single-pass RAG costs roughly `+550 ms` and fractions of a cent, yet still returns a correct answer.
*   **Under-routing (false negative, Tier 3 -> Tier 1):** Routing an ambiguous cross-system investigation into a rigid SQL template returns an empty or wrong result and immediately breaks user trust.

Calibrate **asymmetric probability thresholds** on the SLM's softmax logits: require very high calibrated confidence (e.g., $P(\text{Tier 1}) \ge 0.90$) before short-circuiting to deterministic code, and automatically escalate low-margin borderline queries upward one tier whenever classifier entropy spikes. Monitoring both **escalation rate** and **user follow-up reformulation rate** per tier catches distribution drift as new tools and workflows launch.

## Conclusion and Architectural Trade-offs

Let small, fast models decide how hard a question is before waking up heavy reasoning loops. Tiered routing cuts unit serving costs by 60% to 80%+ while simultaneously improving median latency and answer reliability.

One boundary condition applies: when a product is still in early 0-to-1 discovery with fewer than a few thousand queries and constantly shifting tool schemas, starting with a single bounded frontier model lets you discover real user intents quickly without maintaining a classifier pipeline. Once traffic patterns stabilize and latency or margin matters, replay your logged queries to distill a 15 ms SLM gatekeeper - you can model the exact COGS impact in the [GPU roofline and agent gross-margin simulator](/labs/gpu-roofline-margin-calculator/), stress-test downstream tool timeouts in the [10M-QPS serving simulator](/labs/survive-10m-qps/), and pair your router with [three-layer context memory routing](/128k-context-windows-memory-routing/) and [pre-term-sheet AI unit-economics advisory](/collaborate/#advisory).
