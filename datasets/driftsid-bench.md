---
layout: dataset
dataset_slug: driftsid-bench
title: "DriftSID-Bench: Longitudinal Semantic-ID & Generative Recommendation Benchmark"
description: "Open-source 3-domain, 12-window causal benchmark (400K interactions, 23K users, 12.3K items, 57% catalog churn) for Semantic-ID codebook drift and cold-start generative recommendation."
permalink: /datasets/driftsid-bench/
last_modified_at: 2026-12-25
---

<div class="dataset-adoptions-card" style="margin-block-end: 1.5rem; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.85rem 1.5rem;">
  <div style="flex: 1 1 30rem; min-inline-size: 0;">
    <span class="dataset-card-kicker" style="margin-block-end: 0.25rem;">Interactive 3D &amp; Prefix-Trie Companion</span>
    <p style="margin: 0; font-size: 0.875rem; line-height: 1.58; color: var(--ink-secondary);">Orbit the 3D embedding manifold, synthesize Day-0 cold arrivals, scrub T4 &rarr; T12 catalog churn, and inspect T8 token-ID mutation directly in your browser.</p>
  </div>
  <a href="{{ site.baseurl }}/labs/semantic-id-explainer/" class="btn-solid" style="white-space: nowrap;">Open Interactive Explorer</a>
</div>

<div class="section-heading-row dataset-spec-heading">
  <h2 id="empiricalHeading" class="section-kicker">Reference Empirical Benchmarks (3-Seed Mean &plusmn; Std, Apple M2 Pro MPS)</h2>
  <span class="dataset-spec-badge">4 Tokenizers · 6 Models · Zero Leakage</span>
</div>

<div class="dataset-schema-card">
  <div class="dataset-card-toolbar">
    <div class="dataset-toolbar-left">
      <h3 class="dataset-toolbar-title">1. Longitudinal Codebook Collision Drift (T4 Freeze vs. Periodic T8 Refit)</h3>
      <span class="dataset-toolbar-meta">K &isin; {16, 24}, L = 3 · Load factor N / K&sup3; &approx; 0.39</span>
    </div>
  </div>
  <figure class="dataset-figure-panel">
    <img src="{{ site.baseurl }}/images/datasets/driftsid-bench/fig1_codebook_drift.svg" alt="Cumulative Semantic-ID codebook collision drift from T4 to T12 across Fashion, Media, and Knowledge domains" width="1520" height="435" loading="lazy" decoding="async">
    <figcaption>Scale-aware orthogonal quantization (<code>SRQ-VAE / SIGER</code>) maintains the lowest cumulative collision trajectory across all three domains and remains close to a periodic <code>T8</code> refit, whereas static collaborative Level-3 codes (<code>Hybrid Collab-SID</code>) require periodic refitting to avoid cold-item clustering.</figcaption>
  </figure>
  <div tabindex="0" role="region" aria-label="Tokenizer drift metrics across Fashion, Media, and Knowledge" class="dataset-table-wrap">
    <table class="dataset-empirical-table">
      <caption class="visually-hidden">Tokenizer codebook collision drift, residual coupling, and OOD reconstruction MSE across Fashion, Media, and Knowledge domains</caption>
      <thead>
        <tr>
          <th scope="col">Domain</th>
          <th scope="col">Tokenizer</th>
          <th scope="col">T4 coll.</th>
          <th scope="col">T12 frozen</th>
          <th scope="col">Drift (&Delta; pp)</th>
          <th scope="col">T12 refit T8</th>
          <th scope="col">|cos(e<sub>l</sub>, r<sub>l+1</sub>)|</th>
          <th scope="col">OOD MSE</th>
        </tr>
      </thead>
      <tbody>
        <tr><th scope="row"><code>fashion</code> (K=24)</th><td>RQ-KMeans</td><td>68.47%</td><td>82.99%</td><td><strong>+14.52</strong></td><td>83.25%</td><td>0.1332</td><td><strong>1.02x</strong></td></tr>
        <tr><th scope="row"></th><td>RQ-VAE (λ=1)</td><td>51.69%</td><td>69.41%</td><td>+17.72</td><td>70.63%</td><td>0.1809</td><td>1.10x</td></tr>
        <tr><th scope="row"></th><td>SRQ-VAE (SIGER)</td><td>49.04%</td><td><strong>66.02%</strong></td><td>+16.98</td><td>66.99%</td><td><strong>0.0940</strong></td><td>1.14x</td></tr>
        <tr class="domain-group-end"><th scope="row"></th><td>Hybrid Collab-SID</td><td><strong>30.90%</strong></td><td>67.64%</td><td>+36.74</td><td><strong>58.38%</strong></td><td>N/A</td><td>N/A</td></tr>
        <tr><th scope="row"><code>media</code> (K=16)</th><td>RQ-KMeans</td><td>23.38%</td><td>32.17%</td><td>+8.79</td><td>27.52%</td><td>0.0721</td><td><strong>1.19x</strong></td></tr>
        <tr><th scope="row"></th><td>RQ-VAE (λ=1)</td><td>18.38%</td><td>25.99%</td><td><strong>+7.61</strong></td><td>24.01%</td><td>0.0834</td><td>1.29x</td></tr>
        <tr><th scope="row"></th><td>SRQ-VAE (SIGER)</td><td><strong>14.49%</strong></td><td><strong>22.10%</strong></td><td><strong>+7.61</strong></td><td><strong>21.72%</strong></td><td><strong>0.0125</strong></td><td>1.32x</td></tr>
        <tr class="domain-group-end"><th scope="row"></th><td>Hybrid Collab-SID</td><td>18.68%</td><td>33.38%</td><td>+14.70</td><td>27.90%</td><td>N/A</td><td>N/A</td></tr>
        <tr><th scope="row"><code>knowledge</code> (K=24)</th><td>RQ-KMeans</td><td>34.01%</td><td>52.03%</td><td>+18.02</td><td>51.84%</td><td>0.0888</td><td><strong>1.23x</strong></td></tr>
        <tr><th scope="row"></th><td>RQ-VAE (λ=1)</td><td>26.40%</td><td>41.03%</td><td><strong>+14.63</strong></td><td>38.55%</td><td>0.0847</td><td>1.34x</td></tr>
        <tr><th scope="row"></th><td>SRQ-VAE (SIGER)</td><td><strong>22.64%</strong></td><td><strong>38.64%</strong></td><td>+16.00</td><td><strong>36.14%</strong></td><td><strong>0.0127</strong></td><td>1.39x</td></tr>
        <tr class="domain-group-end"><th scope="row"></th><td>Hybrid Collab-SID</td><td>44.43%</td><td>63.59%</td><td>+19.16</td><td>58.31%</td><td>N/A</td><td>N/A</td></tr>
      </tbody>
    </table>
  </div>
</div>

<div class="dataset-schema-card">
  <div class="dataset-card-toolbar">
    <div class="dataset-toolbar-left">
      <h3 class="dataset-toolbar-title">2. Head-Memorization vs. Day-0 Cold-Start Pareto Frontier (T5..T12, &times;100)</h3>
      <span class="dataset-toolbar-meta">d_model = 128 · 2 layers · Beam B = 16 · 3 seeds (42, 43, 44)</span>
    </div>
  </div>
  <figure class="dataset-figure-panel">
    <img src="{{ site.baseurl }}/images/datasets/driftsid-bench/fig2_head_vs_cold_pareto.svg" alt="Head-repeat NDCG@10 versus Day-0 cold Recall@10 Pareto frontier across six reference recommenders" width="1540" height="435" loading="lazy" decoding="async">
    <figcaption>Three-seed Pareto frontier comparing atomic IDs (<code>SASRec</code>), continuous semantic retrieval (<code>Dense-SASRec</code>), 3-step GPU Trie Beam Search (<code>TIGER-RQ</code>, <code>SIGER-SRQ</code>, <code>Hybrid-CollabSID</code>), and 1-pass parallel Multi-Token Prediction (<code>MTP-Rank</code>).</figcaption>
  </figure>
  <figure class="dataset-figure-panel">
    <img src="{{ site.baseurl }}/images/datasets/driftsid-bench/fig3_orthogonality_and_latency.svg" alt="Residual coupling reduction, T8 codebook-mutation breakage versus joint refresh, and warmed-up single-query P99 decode latency" width="1540" height="425" loading="lazy" decoding="async">
    <figcaption>(a) Scale-aware projection eliminates inter-level residual coupling; (b) refitting a codebook at <code>T8</code> without retraining the downstream recommender collapses accuracy due to token-ID mutation; (c) warmed-up single-query P99 decode latency on Apple M2 Pro <code>MPS</code>.</figcaption>
  </figure>
  <div tabindex="0" role="region" aria-label="Sequential recommender results across Fashion, Media, and Knowledge" class="dataset-table-wrap">
    <table class="dataset-empirical-table">
      <caption class="visually-hidden">Three-seed stratified sequential recommender metrics (x100) and P99 decode latency across Fashion, Media, and Knowledge domains</caption>
      <thead>
        <tr>
          <th scope="col">Domain</th>
          <th scope="col">Model</th>
          <th scope="col">All N@10 (&times;100)</th>
          <th scope="col">Head N@10</th>
          <th scope="col">Warm N@10</th>
          <th scope="col">Day-0 R@10 (&times;100)</th>
          <th scope="col">Day-0 leaf</th>
          <th scope="col">P99 latency</th>
        </tr>
      </thead>
      <tbody>
        <tr><th scope="row"><code>fashion</code></th><td>SASRec</td><td>0.15 &plusmn; 0.02</td><td>1.84</td><td>0.00</td><td>0.00 &plusmn; 0.00</td><td>0.00</td><td>4.34 ms</td></tr>
        <tr><th scope="row"></th><td>Dense-SASRec</td><td><strong>0.28 &plusmn; 0.03</strong></td><td>1.44</td><td><strong>0.18</strong></td><td><strong>0.60 &plusmn; 0.11</strong></td><td>0.60</td><td><strong>2.67 ms</strong></td></tr>
        <tr><th scope="row"></th><td>TIGER-RQ</td><td>0.22 &plusmn; 0.01</td><td><strong>3.06</strong></td><td>0.01</td><td>0.02 &plusmn; 0.02</td><td><strong>23.06</strong></td><td>7.09 ms</td></tr>
        <tr><th scope="row"></th><td>SIGER-SRQ</td><td>0.20 &plusmn; 0.02</td><td>2.75</td><td>0.01</td><td>0.01 &plusmn; 0.01</td><td>22.47</td><td>7.00 ms</td></tr>
        <tr><th scope="row"></th><td>MTP-Rank</td><td>0.19 &plusmn; 0.01</td><td>1.50</td><td>0.05</td><td>0.08 &plusmn; 0.01</td><td>11.04</td><td>3.12 ms</td></tr>
        <tr class="domain-group-end"><th scope="row"></th><td>Hybrid-CollabSID</td><td>0.27 &plusmn; 0.02</td><td>2.06</td><td>0.05</td><td>0.09 &plusmn; 0.03</td><td>4.63</td><td>7.04 ms</td></tr>
        <tr><th scope="row"><code>media</code></th><td>SASRec</td><td>0.63 &plusmn; 0.02</td><td><strong>3.52</strong></td><td>0.00</td><td>0.00 &plusmn; 0.00</td><td>0.00</td><td>4.45 ms</td></tr>
        <tr><th scope="row"></th><td>Dense-SASRec</td><td><strong>1.20 &plusmn; 0.04</strong></td><td>2.77</td><td><strong>1.36</strong></td><td><strong>2.95 &plusmn; 0.17</strong></td><td><strong>2.95</strong></td><td>3.75 ms</td></tr>
        <tr><th scope="row"></th><td>TIGER-RQ</td><td>0.57 &plusmn; 0.01</td><td>3.06</td><td>0.12</td><td>0.52 &plusmn; 0.06</td><td>1.09</td><td>7.00 ms</td></tr>
        <tr><th scope="row"></th><td>SIGER-SRQ</td><td>0.50 &plusmn; 0.05</td><td>3.01</td><td>0.14</td><td>0.40 &plusmn; 0.04</td><td>0.94</td><td>4.73 ms</td></tr>
        <tr><th scope="row"></th><td>MTP-Rank</td><td>0.61 &plusmn; 0.04</td><td>1.23</td><td>0.46</td><td>1.23 &plusmn; 0.11</td><td>1.80</td><td><strong>2.98 ms</strong></td></tr>
        <tr class="domain-group-end"><th scope="row"></th><td>Hybrid-CollabSID</td><td>0.61 &plusmn; 0.01</td><td>2.00</td><td>0.28</td><td>0.45 &plusmn; 0.10</td><td>1.87</td><td>6.70 ms</td></tr>
        <tr><th scope="row"><code>knowledge</code></th><td>SASRec</td><td>1.04 &plusmn; 0.04</td><td><strong>5.06</strong></td><td>0.00</td><td>0.00 &plusmn; 0.00</td><td>0.00</td><td>4.45 ms</td></tr>
        <tr><th scope="row"></th><td>Dense-SASRec</td><td><strong>1.18 &plusmn; 0.06</strong></td><td>3.86</td><td><strong>0.43</strong></td><td><strong>1.74 &plusmn; 0.03</strong></td><td>1.74</td><td><strong>3.78 ms</strong></td></tr>
        <tr><th scope="row"></th><td>TIGER-RQ</td><td>1.05 &plusmn; 0.03</td><td>3.69</td><td>0.23</td><td>0.78 &plusmn; 0.12</td><td>1.85</td><td>5.21 ms</td></tr>
        <tr><th scope="row"></th><td>SIGER-SRQ</td><td>1.09 &plusmn; 0.04</td><td>4.31</td><td>0.11</td><td>0.50 &plusmn; 0.08</td><td>1.11</td><td>4.74 ms</td></tr>
        <tr><th scope="row"></th><td>MTP-Rank</td><td>0.52 &plusmn; 0.01</td><td>0.81</td><td>0.30</td><td>0.92 &plusmn; 0.17</td><td>1.84</td><td>3.98 ms</td></tr>
        <tr class="domain-group-end"><th scope="row"></th><td>Hybrid-CollabSID</td><td>1.00 &plusmn; 0.05</td><td>3.07</td><td>0.26</td><td>0.56 &plusmn; 0.19</td><td><strong>6.87</strong></td><td>4.53 ms</td></tr>
      </tbody>
    </table>
  </div>
</div>
