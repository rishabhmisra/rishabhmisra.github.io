---
layout: post
type: blog
title: "When NOT to Use an Agent: The 15ms SLM Complexity Router"
comments: true
mathjax: true
summary: "Why multi-step agent loops decay as 0.90^5 in production, how a distilled 1B-3B gatekeeper cuts routing cost >90%, and how asymmetric thresholds prevent under-routing failures."
image: "/images/blog/slm-agent-complexity-router.svg"
show_hero: true
executable_figure: true
last_modified_at: 2026-12-31
keywords: ["when not to use an AI agent", "15ms SLM intent and complexity router", "deterministic workflows vs autonomous agents", "multi-step agent reliability decay", "post-trained open-weight LLM routing"]
---

Routing routine enterprise assistant traffic through an autonomous frontier reasoning agent burns \$15 to \$40 per 1,000 queries at 8+ second P95 latency on requests that a 50-millisecond deterministic API call or 600-millisecond single-pass search pipeline resolves for under \$0.80. Speaking on this theme across Europe (at Driving AI in Copenhagen and AGNTCon in Amsterdam) and leading post-trained query routing across Rovo and Search at Atlassian reinforced one systems principle: **autonomy is a latency and reliability tax that every query must earn**.

In this post, I derive why unconstrained multi-step tool loops degrade rapidly at scale, detail how a compact **1B-3B Small Language Model (SLM) complexity router** (~15 ms) partitions traffic into three execution tiers, show how to distill that router from 10K historical logs without manual labeling, and explain why **asymmetric confidence thresholds** prevent silent routing failures in production.

## Why Multi-Step Agent Loops Decay Under Production Load

In an isolated notebook demo, an agent that chooses the right tool, arguments, and stopping condition 90% of the time looks impressive. Across a multi-step reasoning chain in production, independent per-step errors compound multiplicatively:

<div>$$P(\text{end-to-end success}) = p^{k} = 0.90^{5} \approx 59.0\%$$</div>

Even at 90% per-step reliability, a 5-step tool loop fails on roughly two out of every five enterprise requests. Every retry and intermediate tool JSON payload also appends thousands of tokens to the growing context window, driving prefill compute quadratically across steps and stretching P95 latency from **400 ms past 8+ seconds**. Most interactive users abandon search and assistant surfaces well before an autonomous loop finishes reasoning.

{% include executable-figure.html type="agent-reliability-router" %}

## The Three-Tier Complexity Gatekeeper (~15 ms)

Auditing stratified enterprise workspace logs (`N = 10,000` production queries across ticket lookup, document synthesis, and incident triage) reveals that ~85% of requests do not require open-ended multi-step planning. Placing a post-trained **1B-3B SLM classifier** (~12-15 ms P95 forward pass in `FP8` on a single NVIDIA L4 or A10G slice at `<= 512` input tokens, costing ~\$0.03 per 1,000 routed queries) at the entry gate partitions incoming traffic by actual task complexity:

1.  **Tier 1 - deterministic API or SQL (~50% of traffic, &lt; 50 ms):** Requests such as *"Show my open Jira tickets from last week"* or *"Check order #4821 status"* carry zero reasoning ambiguity. Extract typed parameters and run deterministic compiled code with 99.9% reliability.
2.  **Tier 2 - single-pass modular RAG (~35% of traffic, ~600 ms):** Requests such as *"Summarize our Q3 search relevance RFCs"* require permission-filtered hybrid retrieval, cross-encoder reranking, and one grounded synthesis call with a fixed token budget and zero autonomous loops.
3.  **Tier 3 - bounded multi-step agent (~15% of traffic, max 3-4 steps):** Reserve iterative tool planning strictly for genuinely ambiguous, cross-system investigations (e.g., correlating a latency regression across telemetry logs, recent code deploys, and incident tickets). Even inside Tier 3, enforce hard step caps (3 to 4 hops) and deterministic policy interlocks before any state-mutating write tool executes.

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
        <td>&lt; 50 ms, 99.9% deterministic</td>
        <td>Typed slot extraction into compiled API, GraphQL, or SQL</td>
      </tr>
      <tr>
        <th scope="row">Tier 2: Single-pass modular RAG</th>
        <td>~35% of queries</td>
        <td>~600 ms, fixed 1-pass budget</td>
        <td>Pre-filtered hybrid retrieve -&gt; rerank -&gt; 1 synthesis pass</td>
      </tr>
      <tr>
        <th scope="row">Tier 3: Bounded agent loop</th>
        <td>~15% of queries</td>
        <td>2.5-6.0 s, multi-hop synthesis</td>
        <td>Hard 3-4 step cap + external write-action policy interlocks</td>
      </tr>
    </tbody>
  </table>
</div>

## Distilling the Router Without Hand-Labeling 100K Queries

Teams often delay tiered routing because they assume training a custom 1B-3B gatekeeper requires months of human annotation. An engineering team can bootstrap a production gatekeeper in under 3 hours for under \$100 total bill-of-materials (~15 minutes of single-H100 SFT over ~15M tokens plus batch teacher-replay API spend) using **cost-aware offline replay**:

1.  Sample **10,000 anonymized production queries** stratified across product surfaces and query lengths.
2.  Replay every query offline through all three execution tiers (Tier 1, Tier 2, and Tier 3) and score each tier's output against a debiased golden evaluation rubric.
3.  Assign each query a **silver routing label** equal to the *cheapest, lowest-latency tier* that passed the quality threshold.
4.  Apply Supervised Fine-Tuning (SFT) plus lightweight preference alignment around borderline examples to a 1B-3B open-weight model on those silver labels.

Evaluated against a locked `N = 2,000` holdout set, this offline replay workflow achieves **94.2% macro routing precision** while cutting entry-classification spend from **\$1.50-\$3.00 down to ~\$0.03 per 1,000 queries** (&gt;98% router cost reduction) relative to calling a frontier proprietary LLM as an entry router.

## Failure Mode: Asymmetric Routing Errors and Abstention Calibration

A subtle failure mode in complexity routers is optimizing raw 3-class classification accuracy as though all misclassifications cost the same. They do not:

*   **Over-routing (false positive, Tier 1 -> Tier 2):** Sending a simple lookup to single-pass RAG costs roughly `+550 ms` and fractions of a cent, yet still returns a correct answer.
*   **Under-routing (false negative, Tier 3 -> Tier 1):** Routing an ambiguous cross-system investigation into a rigid SQL template returns an empty or wrong result and immediately breaks user trust.

Calibrate **asymmetric probability thresholds** on temperature-scaled SLM posteriors $P(y \mid x)$ via minimum-risk Bayes routing rather than naive `argmax`:

<div>$$t^{*}(x) = \arg\min_{t \in \{1,2,3\}} \left[ C(t) + \lambda\,\tau(t) + \sum_{y=1}^{3} P(y \mid x)\,\Lambda(t, y) \right], \qquad \Lambda(1, 3) \gg \Lambda(2, 1)$$</div>

Because the under-routing penalty $\Lambda(1, 3)$ exceeds the over-routing tax $\Lambda(2, 1)$ (`+550 ms` and under `0.1` cents of single-pass RAG compute) by more than `10x`, require high calibrated confidence ($P(\text{Tier 1}) \ge 0.90$) before short-circuiting to deterministic code, and escalate borderline queries upward one tier whenever classifier entropy spikes. Monitoring both **escalation rate** and **user follow-up reformulation rate** per tier catches distribution drift as new tools launch.

## When NOT to Build a Complexity Router: Negative Crossover &amp; Decision Matrix

A custom 1B-3B SLM complexity router is net-negative when query volume sits below `5,000` requests per week under weekly tool-schema churn, when 95%+ of traffic already maps to deterministic UI bindings or compiled grammars, or when regulated write actions forbid probabilistic routing variance. Above `50,000` weekly queries, tiered routing becomes a primary gross-margin lever that teams can size directly in the [GPU Roofline and Agent Gross-Margin Simulator](/labs/gpu-roofline-margin-calculator/).

| Operating Regime | Fragile Default | Production Architecture | Measured Latency / Cost Impact |
| :--- | :--- | :--- | :--- |
| 0-to-1 discovery (&lt; 5K queries/wk, weekly tool churn) | Custom 1B-3B SFT router retrained on every schema edit | Single bounded 3-step frontier model + full trace logging | Saves 15-20 eng hrs/mo; ~\$75/wk API delta beats pipeline upkeep |
| Structured CRUD / SQL workloads (&gt; 95% typed intents) | Probabilistic SLM router + LLM tool-calling wrapper | Direct UI parameter bindings or FSM parser into compiled SQL | Cuts entry overhead from 15 ms GPU hop to &lt; 1 ms CPU with 0% drift |
| Mixed enterprise assistant (50K+ queries/wk, stable schemas) | Uniform multi-step reasoning agent on 100% of queries | 15 ms `FP8` 1B-3B SLM gatekeeper ($P \ge 0.90$ Tier-1 cutoff) | Cuts blended COGS 72%-85% (\$24 -&gt; \$3.60/1K) and P95 from 8.2 s to 620 ms |
| High-stakes mutating actions (payments, prod IAM/DB writes) | Autonomous Tier-3 loop gated only by system-prompt rules | Tier-3 read-only diagnosis + deterministic policy interlock | Prevents autonomous write incidents at &lt; 50 ms external proxy overhead |

## Conclusion and Architectural Trade-offs

Let small, fast models decide how hard a question is before waking up heavy reasoning loops. Tiered routing cuts unit serving costs by 60% to 80%+ while simultaneously improving median latency and answer reliability.

One boundary condition applies: when a product is still in early 0-to-1 discovery with under 5,000 weekly queries and constantly shifting tool schemas, starting with a single bounded frontier model surfaces real user intents quickly without classifier maintenance overhead. Once traffic patterns stabilize and latency or margin matters, replaying logged production queries distills a 15 ms SLM gatekeeper - teams can model the exact COGS impact in the [GPU roofline and agent gross-margin simulator](/labs/gpu-roofline-margin-calculator/), stress-test downstream tool timeouts in the [10M-QPS serving simulator](/labs/survive-10m-qps/), and pair the gatekeeper with [three-layer context memory routing](/128k-context-windows-memory-routing/) and [AI inference and unit-economics advisory](/collaborate/#advisory).
