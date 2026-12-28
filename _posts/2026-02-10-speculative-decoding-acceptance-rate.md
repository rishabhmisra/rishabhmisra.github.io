---
layout: post
type: blog
title: "Speculative Decoding: The Mathematics of Acceptance Rate"
description: "Derive the speculative decoding acceptance-rate equation (3x lossless speedup vs. 11% slowdown), same-model EAGLE, Medusa & MTP vs. 7B draft models, Batch-32 cutoff & interactive calculator."
comments: true
mathjax: true
summary: "Speculative decoding can accelerate 70B LLMs nearly 3x with lossless outputs - or slow throughput 11% while burning extra VRAM. Derive the acceptance-rate math and batch cutoffs."
image: "/images/blog/speculative-decoding.svg"
show_hero: true
executable_figure: true
last_modified_at: 2026-12-27
keywords: ["speculative decoding acceptance rate", "speculative decoding same model draft and target acceptance rate", "EAGLE and Medusa draft heads", "Multi-Token Prediction MTP", "self-speculative decoding", "speculative decoding batch size cutoff"]
---

A team recently put an off-the-shelf 7B draft model in front of their 70B LLM to enable **Speculative Decoding**. VRAM consumption jumped by 16 GB, engineering complexity doubled, and end-to-end throughput *dropped* by 11% (`0.89x`).

On paper, speculative decoding looks like free speed: mathematically lossless generation running 2x to 3x faster with zero change to the target model's output distribution. In production, whether it cuts your GPU bill in half or makes your fleet slower depends almost entirely on two variables: the **draft token acceptance rate ($\alpha$)** and your **concurrent batch size**. In this article, I work through the expected-token speedup math, show why distribution-aligned draft heads beat separate 7B models, and identify the queue-depth threshold where you should dynamically bypass speculation altogether.

## Why Parallel Verification Beats Serial Decoding

Autoregressive decoding is memory-bandwidth-bound at low-to-moderate batch sizes. Fetching 140 GB of FP16 weights for a 70B target model from HBM takes roughly the same wall-clock time whether the GPU scores **1 token** or verifies **5 tokens in parallel**, because the underutilized Tensor Cores absorb the extra matrix-multiply FLOPs almost for free.

Speculative decoding exploits that asymmetry in a draft-then-verify loop:

1.  **Fast serial draft:** A lightweight draft mechanism proposes $\gamma$ candidate tokens sequentially (commonly $\gamma = 4$ or $5$) at a fraction of the target model's per-token cost.
2.  **Single parallel target verification:** The 70B target model evaluates all $\gamma$ candidate tokens simultaneously in **one forward pass**.
3.  **Lossless rejection sampling:** Each drafted token $x_i$ is accepted with probability $\min(1, p(x_i) / q(x_i))$, where $p$ is the target probability and $q$ is the draft probability. At the first rejected token, the engine resamples from the adjusted residual distribution $\max(0, p - q)$ and discards any trailing drafts. Because the final sample preserves the exact target distribution $p$ mathematically, speculative decoding is **100% lossless**.

## The Acceptance Rate Equation and Break-Even Threshold

The mistake most teams make is picking a large open-source draft model before measuring **$\alpha$**, the average probability that the 70B target agrees with a drafted token. Under independent acceptance rate $\alpha$ and lookahead length $\gamma$, the expected number of tokens emitted per verification cycle (including the guaranteed bonus/corrected token from the target pass) is:

<div>$$E[\text{tokens}] = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}$$</div>

Compare that expected token yield against the cycle's wall-clock cost relative to a single target forward pass: $1 + \gamma \cdot c$, where $c = T_{\text{draft}} / T_{\text{target}}$ is the draft-to-target per-token latency ratio. Net wall-clock speedup is therefore:

<div>$$\text{Speedup} \approx \frac{1 - \alpha^{\gamma + 1}}{(1 - \alpha)(1 + \gamma c)}$$</div>

Plug in real production numbers for $\gamma = 5$:

*   **Off-the-shelf 7B draft on open creative chat ($c \approx 0.14$, $\alpha \approx 0.34$):** Expected tokens per cycle is only $E[\text{tokens}] = (1 - 0.34^6) / 0.66 \approx 1.51$, while cycle time grows by $1 + 5(0.14) = 1.70\times$. Net throughput lands at $1.51 / 1.70 = \mathbf{0.89\times}$ - you are paying 16 GB of extra VRAM and a second KV cache to run **11% slower**.
*   **Break-even cutoff ($\alpha \approx 0.40 - 0.45$):** Below $\alpha \approx 0.45$ with a separate draft model, rejected drafts and dual-model overhead erase the parallel-verification gain. Disable speculation on high-entropy tasks such as open-ended brainstorming and creative prose.
*   **Low-entropy production workloads ($\alpha = 0.75 - 0.85$):** Code generation, SQL synthesis, strict JSON tool schemas, and RAG extraction exhibit highly predictable local syntax. At $\alpha = 0.80$ with a fast draft head ($c \approx 0.04$), expected yield jumps to $3.69$ tokens per cycle against $1.20\times$ step cost - delivering a lossless **2.8x to 3.0x speedup**.

{% include executable-figure.html type="speculative-alpha" %}

## Same-Model vs. Separate Draft Models: EAGLE, Medusa, MTP & Self-Speculation

Many engineers assume a separate 7B or 8B draft model will guess closer to a 70B target than an in-model draft mechanism. In practice, **distribution alignment beats parameter count** every time. A standalone 7B chat checkpoint trained on broad web text disagrees frequently with a domain-adapted 70B production model, can carry subtle tokenizer or chat-template mismatches, and forces your serving engine to allocate and page a completely separate second KV cache.

That is why modern production stacks converge on **same-model draft architectures** where the target model drafts for itself without a second checkpoint:

*   **Self-speculative layer skipping (early-exit drafting):** Draft tokens are generated by skipping intermediate Transformer blocks inside the *same* target model weights (zero extra model VRAM), then verified by a full-depth pass across all layers. While memory-free, skipping too many layers drops $\alpha$ to `0.55-0.68`, capping net speedup around `1.4x-1.7x`.
*   **Medusa & native Multi-Token Prediction (MTP) heads:** Parallel linear/attention heads trained directly atop the target backbone predict tokens $t+1, \dots, t+\gamma$ in one step. Native MTP heads co-trained during pretraining or post-training share 100% of the backbone KV cache and routinely reach $\alpha \approx 0.72 - 0.82$.
*   **100M-300M EAGLE feature-autoregressive draft heads:** Attaching a tiny autoregressive draft head directly onto the target model's penultimate hidden states (trained on ~50,000 anonymized production prompt-completion logs) conditions each draft step on both the target's rich hidden representation and the previously drafted token. Reusing the target backbone's representation eliminates the second KV cache, drives latency ratio $c$ below `0.05`, and pushes $\alpha$ to **`0.78 - 0.86` (`2.5x - 2.9x` lossless speedup)** on code, JSON, SQL, and grounded RAG.

## Failure Mode Under Traffic Spikes: The High-Batch Crossover

Even when your workload hits $\alpha > 0.80$, speculative decoding can still regress P99 latency during sudden traffic surges. Speculative decoding works by **trading surplus Tensor Core FLOPs for fewer HBM weight reads** - a winning trade only while the target model is memory-bound.

Once concurrent batch size crosses roughly **32 to 48 active requests** on an H100, verifying 5 draft tokens per user means the target model is suddenly scoring `160 to 240` tokens per iteration, saturating Tensor Cores and flipping the GPU compute-bound. In that regime, wasted FLOPs spent verifying rejected tokens steal compute directly from active streams. The cleanest production configuration enables **dynamic batch-gated speculation**: keep the draft head active at low-to-moderate queue depths and automatically bypass drafting whenever active batch size crosses your profiled threshold (typically ~32).

<div tabindex="0" role="region" aria-labelledby="spec-decode-table-caption" class="table-wrapper">
  <table>
    <caption id="spec-decode-table-caption" class="visually-hidden">Speculative decoding acceptance rate, latency ratio, and production deployment matrix</caption>
    <thead>
      <tr>
        <th scope="col">Draft strategy and workload</th>
        <th scope="col">Typical acceptance rate (α)</th>
        <th scope="col">Observed speedup (low batch)</th>
        <th scope="col">Production recommendation</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row">Generic 7B draft on open creative chat</th>
        <td>0.30 - 0.35</td>
        <td>0.85x - 0.95x (slower)</td>
        <td>Disable; dual-model overhead exceeds token yield</td>
      </tr>
      <tr>
        <th scope="row">Generic 7B draft on mixed enterprise Q&amp;A</th>
        <td>0.45 - 0.55</td>
        <td>1.1x - 1.3x</td>
        <td>Marginal ROI given extra VRAM and KV cache</td>
      </tr>
      <tr>
        <th scope="row">Same-model layer-skipping (self-speculative)</th>
        <td>0.55 - 0.68</td>
        <td>1.4x - 1.7x (lossless)</td>
        <td>Zero extra model VRAM; good fallback when memory-constrained</td>
      </tr>
      <tr>
        <th scope="row">150M EAGLE / native MTP head on code, JSON, SQL, RAG</th>
        <td>0.75 - 0.86</td>
        <td>2.5x - 2.9x (lossless)</td>
        <td>Deploy with auto-bypass above batch size ~32</td>
      </tr>
    </tbody>
  </table>
</div>

## Conclusion and Architectural Trade-offs

Speculative decoding is neither magic nor universally beneficial; it is a sharp roofline trade-off governed by $\alpha$, $c$, and batch concurrency. Profile your traffic's domain entropy first by logging $\alpha$ on 1,000 representative requests (or toggling the EAGLE draft switch across entropy waves in the [10M-QPS GPU serving simulator](/labs/survive-10m-qps/)). If your traffic is structured (code, tool calls, extraction, grounded RAG) and latency-sensitive at low-to-medium concurrency, a lightweight production-aligned draft head delivers lossless 2.5x+ speedups without sacrificing modeling accuracy. If your fleet already runs compute-bound at high batch sizes (see [GPU roofline profiling](/gpu-profiling-inference-architect/)), skip speculation and invest in [native FP8 quantization](/quantization-tradeoffs-unpacking-tax/) and [chunked prefill](/multimodal-vision-tax-chunked-prefill/) instead.
