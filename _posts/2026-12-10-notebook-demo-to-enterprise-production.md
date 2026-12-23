---
layout: post
type: blog
title: "From Notebook Demo to Enterprise Production: Four Systems Gaps"
comments: true
mathjax: false
summary: "Field notes from training engineering teams at Morgan Stanley in NYC and advising 50+ organizations on the four systems gaps that stall GenAI launches."
image: "/images/blog/enterprise-production-gaps.jpg"
show_hero: true
last_modified_at: 2026-12-23
---

Building a convincing GenAI prototype in a Jupyter notebook takes an afternoon. Turning that prototype into a resilient system that an enterprise security team, SRE organization, and real customers trust in production takes months of unglamorous systems engineering.

Recently, through our Afterdays partnership with AI Aspire (founded by Andrew Ng), I spent two weeks in New York working hands-on with engineering teams at Morgan Stanley. Combined with advising more than 50 organizations over the past few years and scaling Search and Rovo AI infrastructure at Atlassian, it is remarkable how consistently the **exact same four architectural gaps** separate flashy prototypes from production launches.

## 1. Data Permissions (ACLs) Are Harder Than Vector Retrieval

In a hackathon demo, every user queries the same 100 clean PDFs via cosine similarity. In a real enterprise, an intern, an external contractor, and a managing director cannot retrieve the same document chunks - even when they type the exact same 6-word query.

The most common trap teams fall into is **post-filtering permissions**: retrieve the global top-20 nearest vector neighbors first, then drop whichever chunks the caller lacks permission to view. Consider what happens when a user only has permission to read 2% of a shared multi-tenant corpus: post-filtering the global top-20 routinely returns **zero surviving chunks**, causing the assistant to hallucinate or claim nothing exists even when dozens of permitted documents match.

**Production fix:** Enforce Access Control List (ACL) bitmasks *inside* the vector index pre-filter during graph traversal, paired with an automatic exact-scan or lexical BM25 fallback whenever a caller's permitted document subset is too selective for HNSW graph connectivity.

## 2. P50 Latency Is a Vanity Metric

One engineer waiting 1.2 seconds for an answer in staging feels snappy. Under 1,000 concurrent enterprise streams, tail physics take over. A single unchunked 12,000-token document paste or an uncalibrated speculative draft loop fragments KV-cache blocks, triggers queue preemption, and pushes P99 latency past 12 to 15 seconds.

**Production fix:** Stop reporting single-user P50 latency to leadership. Benchmark Time-To-First-Token (TTFT) and Inter-Token Latency (ITL) at **P95 and P99 under realistic burst concurrency** with skewed prompt-length distributions, PagedAttention block virtualizing, and chunked prefill enabled from Day 1.

## 3. System Prompts Are Not Security Guardrails

Appending *"Never expose confidential PII or execute destructive actions"* to a system prompt is a polite suggestion, not an engineering control. Any probabilistic token generator exposed to untrusted retrieved documents (indirect prompt injection) will eventually violate purely textual instructions.

**Production fix:** Treat the LLM as an untrusted reasoning component inside a deterministic sandbox. Enforce PII detection and redaction proxies on inputs and outputs, validate every tool call against strict JSON/typed schemas, and require deterministic policy interlocks (or explicit human confirmation) outside the model before any state-changing write API executes.

## 4. Golden Evals Must Precede Fine-Tuning

Whenever early RAG or assistant outputs look rough, stalled teams almost reflexively jump straight to LoRA fine-tuning - before they even own 500 trusted test cases to measure whether weight updates helped target tasks or silently broke core capabilities elsewhere.

**Production fix:** Earn the right to fine-tune. Build a leakage-free, debiased **500+ case golden evaluation harness** (stratified across retrieval recall, citation faithfulness, ACL boundaries, and latency tiers) first. Nine times out of ten, error analysis on those 500 cases reveals that retrieval chunking, metadata routing, or context assembly - not base model weights - was the real bottleneck.

<div tabindex="0" role="region" aria-labelledby="enterprise-gaps-table-caption" class="table-wrapper">
  <table>
    <caption id="enterprise-gaps-table-caption" class="visually-hidden">Four Prototype-to-Production Enterprise AI Architecture Gaps and Systems Fixes</caption>
    <thead>
      <tr>
        <th scope="col">Architecture Gap</th>
        <th scope="col">Notebook Prototype Shortcut</th>
        <th scope="col">Production Failure Under Load</th>
        <th scope="col">Enterprise Systems Fix</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row">1. Multi-Tenant Permissions</th>
        <td>Global top-20 ANN search -&gt; post-filter ACLs</td>
        <td>0 chunks returned for users with &lt;5% corpus access</td>
        <td>In-index HNSW ACL bitmask pre-filtering + BM25/exact fallback</td>
      </tr>
      <tr>
        <th scope="row">2. Concurrency Tail Latency</th>
        <td>Benchmark single-user P50 (~1.2 s)</td>
        <td>One 12K prompt spikes P99 past 12-15 s at 1K concurrency</td>
        <td>PagedAttention + Chunked Prefill + skewed-load P99 SLO gates</td>
      </tr>
      <tr>
        <th scope="row">3. Safety &amp; Action Boundaries</th>
        <td>"Do not leak PII" inside system prompt</td>
        <td>Indirect prompt injection bypasses text instructions</td>
        <td>External PII I/O proxies, schema validators &amp; write interlocks</td>
      </tr>
      <tr>
        <th scope="row">4. Iteration &amp; Model Tuning</th>
        <td>Immediate LoRA SFT on ad-hoc examples</td>
        <td>Silent regressions across unmeasured query cohorts</td>
        <td>500+ case debiased golden eval harness before touching weights</td>
      </tr>
    </tbody>
  </table>
</div>

## The 10 / 90 Split

A clever prompt gets you the first 10% of the way to an executive demo. Data hygiene, pre-filtered permissions, GPU serving physics, and reproducible evaluation harnesses are the other 90% where lasting enterprise moats are actually built.
