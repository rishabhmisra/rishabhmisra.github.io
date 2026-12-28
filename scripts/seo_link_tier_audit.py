#!/usr/bin/env python3
# /// script
# dependencies = [
#   "pyyaml",
#   "beautifulsoup4",
#   "scikit-learn",
# ]
# ///
"""
Tiered Internal-Link & Vector-Semantic Equity Engine for rishabhmisra.github.io
===============================================================================
Implements an 8-step tiered internal-linking and biweekly GSC monitoring workflow:
  - Tier 1 (Money & Commercial Proof Core - zero downward links to Tier 2 or Tier 3):
      /collaborate/ (#advisory, #media-kit, #speaking, #mentorship),
      /reviews/, /experience/, /aboutme/, /
  - Tier 2 (Backlink & High-Volume Pillar Hubs - lateral Tier 2 <-> Tier 2 + upward -> Tier 1, zero downward links to Tier 3):
      /labs/, /labs/* (5 interactive simulators),
      /datasets/* (6 benchmark hubs), /publications/, /features/
  - Tier 3 (25 Long-Form Technical Articles - degree-balanced vector-similarity mesh Tier 3 <-> Tier 3 + upward -> Tier 2 + upward -> Tier 1):
      /_posts/*.md

Usage:
  1. Generate / refresh _data/seo_link_graph.yml from vector cosine similarity:
       uv run --with scikit-learn --with pyyaml --with beautifulsoup4 python3 scripts/seo_link_tier_audit.py --generate
  2. Audit built _site/ for tier violations, PageRank concentration, orphan pages, and weak anchors:
       uv run --with scikit-learn --with pyyaml --with beautifulsoup4 python3 scripts/seo_link_tier_audit.py --audit
  3. Biweekly GSC striking-distance & internal-link loop (Step 8):
       uv run --with scikit-learn --with pyyaml --with beautifulsoup4 python3 scripts/seo_link_tier_audit.py --audit --gsc-csv path/to/Queries_or_Pages.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

import yaml
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "_site"
POSTS_DIR = REPO_ROOT / "_posts"
GRAPH_OUT = REPO_ROOT / "_data" / "seo_link_graph.yml"

TIER_1_URLS = {
    "/collaborate/",
    "/reviews/",
    "/experience/",
    "/aboutme/",
    "/",
}

TIER_2_URLS = {
    "/labs/",
    "/labs/survive-10m-qps/",
    "/labs/gpu-roofline-margin-calculator/",
    "/labs/semantic-id-explainer/",
    "/labs/acl-rag-hnsw-explorer/",
    "/labs/llm-judge-bias-auditor/",
    "/datasets/driftsid-bench/",
    "/datasets/news-category-dataset/",
    "/datasets/sarcasm-headlines-dataset/",
    "/datasets/imdb-spoiler-dataset/",
    "/datasets/clothing-fit-dataset/",
    "/datasets/politifact-fact-check-dataset/",
    "/publications/",
    "/sculpting-data-for-ml/",
    "/features/",
    "/foreword-by-julian-mcauley.html",
    "/foreword-by-laurence-moroney.html",
    "/foreword-by-mengting-wan.html",
}

WEAK_ANCHOR_PATTERNS = re.compile(
    r"^(click here|here|link|this post|previous post|first part|this follow up post|"
    r"blog post by me|introductory blog post by me|advanced blog post by me|read more|explore partnerships\s*→?)$",
    re.IGNORECASE,
)

# Domain-calibrated Tier-2 and Tier-1 commercial targets aligned with the 2027 Afterdays Revenue Plan
CLUSTER_PROFILES = {
    "/notebook-demo-to-enterprise-production/": {
        "silo": "enterprise_rag_agents",
        "tier2_pills": [
            {"url": "/labs/acl-rag-hnsw-explorer/", "anchor": "ACL-Filtered HNSW & KV-Isolation Lab"},
            {"url": "/labs/llm-judge-bias-auditor/", "anchor": "LLM-Judge Position & Length Bias Auditor"},
            {"url": "/labs/survive-10m-qps/", "anchor": "10M-QPS GPU & MCP Serving Simulator"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#advisory", "anchor": "Enterprise AI Architecture & Team Intensives"},
            {"url": "/experience/", "anchor": "Atlassian & Twitter 10M+ QPS Track Record"},
        ],
        "b2b_prompt": "Transitioning enterprise RAG, RBAC vector search, or agentic workflows from prototype to production?",
        "b2b_url": "/collaborate/?ref=notebook-demo-to-enterprise-production#advisory",
        "b2b_anchor": "Enterprise AI Architecture Advisory & Team Workshops",
    },
    "/offline-metric-mirage-llm-judge-evals/": {
        "silo": "evals_benchmarks",
        "tier2_pills": [
            {"url": "/labs/llm-judge-bias-auditor/", "anchor": "Interactive LLM-Judge Swap & Length Bias Lab"},
            {"url": "/datasets/driftsid-bench/", "anchor": "DriftSID-Bench Longitudinal Eval Benchmark"},
            {"url": "/datasets/politifact-fact-check-dataset/", "anchor": "PolitiFact Claim-Verification Benchmark"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#advisory", "anchor": "500-Case Golden Eval & Judge Calibration Audit"},
            {"url": "/collaborate/#media-kit", "anchor": "Sponsored AI Evaluation Benchmarks & GTM"},
        ],
        "b2b_prompt": "Seeing offline NDCG or LLM-as-a-judge gains fail in live A/B experiments?",
        "b2b_url": "/collaborate/?ref=offline-metric-mirage-llm-judge-evals#advisory",
        "b2b_anchor": "LLM & RecSys Evaluation Harness Diagnostics",
    },
    "/when-not-to-use-an-agent-complexity-router/": {
        "silo": "enterprise_rag_agents",
        "tier2_pills": [
            {"url": "/labs/gpu-roofline-margin-calculator/", "anchor": "15ms SLM Router & Agent Gross-Margin Lab"},
            {"url": "/labs/survive-10m-qps/", "anchor": "10M-QPS SLM Gate & MCP Storm Simulator"},
            {"url": "/labs/acl-rag-hnsw-explorer/", "anchor": "Enterprise RBAC HNSW & Prefix-Cache Lab"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#advisory", "anchor": "Agent Routing & Pre-Term-Sheet VC Moat Audits"},
            {"url": "/collaborate/#speaking", "anchor": "Pragmatic Agentic AI Keynotes & Workshops"},
        ],
        "b2b_prompt": "Cutting multi-hop agent token burn or pressure-testing post-MCP startup gross margins?",
        "b2b_url": "/collaborate/?ref=when-not-to-use-an-agent-complexity-router#advisory",
        "b2b_anchor": "Agentic Routing Advisory & VC Technical Due Diligence",
    },
    "/128k-context-windows-memory-routing/": {
        "silo": "inference_unit_economics",
        "tier2_pills": [
            {"url": "/labs/acl-rag-hnsw-explorer/", "anchor": "Prefix-Cache Salting & RBAC HNSW Lab"},
            {"url": "/labs/gpu-roofline-margin-calculator/", "anchor": "Multi-Hop Context & Prefix-Cache Margin Lab"},
            {"url": "/datasets/imdb-spoiler-dataset/", "anchor": "IMDb 573K Long-Text Relational Benchmark"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#advisory", "anchor": "Long-Context RAG & KV-Cache Cost Advisory"},
            {"url": "/collaborate/#media-kit", "anchor": "Vector DB & Memory Infrastructure GTM"},
        ],
        "b2b_prompt": "Taming long-context KV-cache costs, prefix-cache invalidation, or hybrid retrieval latency?",
        "b2b_url": "/collaborate/?ref=128k-context-windows-memory-routing#advisory",
        "b2b_anchor": "Enterprise Memory Routing & RAG Architecture Advisory",
    },
    "/multimodal-vision-tax-chunked-prefill/": {
        "silo": "inference_unit_economics",
        "tier2_pills": [
            {"url": "/labs/survive-10m-qps/", "anchor": "256-Token Chunked Prefill & Vision Burst Lab"},
            {"url": "/labs/gpu-roofline-margin-calculator/", "anchor": "H100/B200 Roofline & Prefill Cost Simulator"},
            {"url": "/datasets/driftsid-bench/", "anchor": "DriftSID-Bench Multimodal Catalog Corpus"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#advisory", "anchor": "Multimodal Serving & P99 Tail-Latency Audits"},
            {"url": "/collaborate/#media-kit", "anchor": "GPU Cloud & Inference Engine Benchmarks"},
        ],
        "b2b_prompt": "Fighting multimodal prefill stalls, disaggregated serving complexity, or P99 TTFT spikes?",
        "b2b_url": "/collaborate/?ref=multimodal-vision-tax-chunked-prefill#advisory",
        "b2b_anchor": "Multimodal LLM Serving & P99 Latency Advisory",
    },
    "/advanced-llm-inference-optimization/": {
        "silo": "inference_unit_economics",
        "tier2_pills": [
            {"url": "/labs/gpu-roofline-margin-calculator/", "anchor": "H100/H200/B200 Roofline & Margin Calculator"},
            {"url": "/labs/survive-10m-qps/", "anchor": "Survive 10M QPS GPU Cluster Simulator"},
            {"url": "/datasets/news-category-dataset/", "anchor": "News Category Dataset (Udacity LLM Capstone)"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#advisory", "anchor": "Corporate LLM Inference Engineering Workshops"},
            {"url": "/collaborate/#media-kit", "anchor": "Sponsored Inference Whitepapers & DevRel GTM"},
        ],
        "b2b_prompt": "Upskilling an engineering org on vLLM, TensorRT-LLM, and multi-GPU serving or launching an inference stack?",
        "b2b_url": "/collaborate/?ref=advanced-llm-inference-optimization#advisory",
        "b2b_anchor": "Corporate LLM Inference Training & DevRel Benchmarks",
    },
    "/gpu-profiling-inference-architect/": {
        "silo": "inference_unit_economics",
        "tier2_pills": [
            {"url": "/labs/gpu-roofline-margin-calculator/", "anchor": "Interactive GPU Roofline & Ridge-Point Lab"},
            {"url": "/labs/survive-10m-qps/", "anchor": "8x H100 HBM3e Bandwidth & Batch Simulator"},
            {"url": "/publications/", "anchor": "Peer-Reviewed ML Systems Papers & Book"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#advisory", "anchor": "GPU Fleet Utilization & Unit-Economics Audits"},
            {"url": "/collaborate/#mentorship", "anchor": "1:1 Principal ML Systems & Inference Coaching"},
        ],
        "b2b_prompt": "Auditing H100/B200 utilization, arithmetic intensity crossovers, or inference gross margins?",
        "b2b_url": "/collaborate/?ref=gpu-profiling-inference-architect#advisory",
        "b2b_anchor": "GPU Roofline & Inference Cost-Physics Advisory",
    },
    "/speculative-decoding-acceptance-rate/": {
        "silo": "inference_unit_economics",
        "tier2_pills": [
            {"url": "/labs/survive-10m-qps/", "anchor": "Live EAGLE Draft-Head Acceptance Simulator"},
            {"url": "/labs/gpu-roofline-margin-calculator/", "anchor": "Decode Bandwidth & Batch-Crossover Calculator"},
            {"url": "/datasets/news-category-dataset/", "anchor": "News Category LLM Generation Benchmark"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#media-kit", "anchor": "Reproducible LLM Serving & Draft-Head Benchmarks"},
            {"url": "/collaborate/#advisory", "anchor": "Low-Latency Decode & Custom Draft-Head Advisory"},
        ],
        "b2b_prompt": "Benchmarking EAGLE/MTP draft heads or shipping low-latency decode pipelines?",
        "b2b_url": "/collaborate/?ref=speculative-decoding-acceptance-rate#media-kit",
        "b2b_anchor": "Reproducible LLM Serving Benchmarks & Advisory",
    },
    "/quantization-tradeoffs-unpacking-tax/": {
        "silo": "inference_unit_economics",
        "tier2_pills": [
            {"url": "/labs/gpu-roofline-margin-calculator/", "anchor": "Batch-64 W4A16 vs. Native FP8 Roofline Lab"},
            {"url": "/labs/survive-10m-qps/", "anchor": "Live Precision-Crossover Serving Simulator"},
            {"url": "/datasets/sarcasm-headlines-dataset/", "anchor": "Sarcasm Headlines Quantization Drift Benchmark"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#media-kit", "anchor": "Model Compression & Quantization Benchmark GTM"},
            {"url": "/collaborate/#advisory", "anchor": "FP8 / W4A16 Production Deployment Audits"},
        ],
        "b2b_prompt": "Evaluating W4A16 vs. native FP8 latency crossovers or publishing a compression benchmark?",
        "b2b_url": "/collaborate/?ref=quantization-tradeoffs-unpacking-tax#media-kit",
        "b2b_anchor": "Model Quantization Benchmarks & Inference Advisory",
    },
    "/pagedattention-vllm/": {
        "silo": "inference_unit_economics",
        "tier2_pills": [
            {"url": "/labs/survive-10m-qps/", "anchor": "Paged KV-Cache & 256-Token Chunking Lab"},
            {"url": "/labs/acl-rag-hnsw-explorer/", "anchor": "Copy-on-Write Prefix Sharing & Tenant-Salt Lab"},
            {"url": "/labs/gpu-roofline-margin-calculator/", "anchor": "KV-Cache VRAM & Non-OOM Node Sizer"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#advisory", "anchor": "vLLM / SGLang Serving & Prefix-Cache Advisory"},
            {"url": "/collaborate/#media-kit", "anchor": "B2B Inference Infrastructure Technical GTM"},
        ],
        "b2b_prompt": "Scaling vLLM / SGLang continuous batching, prefix caching, or multi-tenant GPU clusters?",
        "b2b_url": "/collaborate/?ref=pagedattention-vllm#advisory",
        "b2b_anchor": "Production vLLM & GPU Serving Architecture Advisory",
    },
    "/kv-cache-silent-killer/": {
        "silo": "inference_unit_economics",
        "tier2_pills": [
            {"url": "/labs/gpu-roofline-margin-calculator/", "anchor": "GQA / MLA KV-Cache & Gross-Margin Calculator"},
            {"url": "/labs/survive-10m-qps/", "anchor": "HBM3e KV-Waste & Tail-Latency Simulator"},
            {"url": "/labs/acl-rag-hnsw-explorer/", "anchor": "Multi-Tenant KV Prefix-Cache Isolation Lab"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#advisory", "anchor": "Pre-Term-Sheet VC Inference Margin Diligence"},
            {"url": "/collaborate/#media-kit", "anchor": "GPU Memory & Inference SDK Launch Teardowns"},
        ],
        "b2b_prompt": "Hitting VRAM walls or modeling KV-cache COGS across long-context production workloads?",
        "b2b_url": "/collaborate/?ref=kv-cache-silent-killer#advisory",
        "b2b_anchor": "KV-Cache Memory & Inference Unit-Economics Advisory",
    },
    "/wrong-recommender-encode-generate/": {
        "silo": "generative_recsys",
        "tier2_pills": [
            {"url": "/labs/semantic-id-explainer/", "anchor": "3D Semantic-ID, Prefix-Trie & Drift Explorer"},
            {"url": "/datasets/driftsid-bench/", "anchor": "DriftSID-Bench Generative RecSys Benchmark"},
            {"url": "/datasets/clothing-fit-dataset/", "anchor": "ACM RecSys '18 Personalization Benchmark"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#advisory", "anchor": "Generative RecSys & Foundation-Model Advisory"},
            {"url": "/experience/", "anchor": "Atlassian Foundation RecSys & Twitter 10M+ QPS"},
        ],
        "b2b_prompt": "Transitioning from fragmented retrieve-and-rank pipelines to Semantic-ID generative recommenders?",
        "b2b_url": "/collaborate/?ref=wrong-recommender-encode-generate#advisory",
        "b2b_anchor": "Generative Recommender & Foundation-Model Advisory",
    },
    "/visual-cold-start-trap/": {
        "silo": "generative_recsys",
        "tier2_pills": [
            {"url": "/labs/semantic-id-explainer/", "anchor": "Day-0 Cold-Start Semantic-ID Prefix Explorer"},
            {"url": "/datasets/driftsid-bench/", "anchor": "DriftSID-Bench (83K Day-0 Cold-Start Events)"},
            {"url": "/datasets/clothing-fit-dataset/", "anchor": "ModCloth & RentTheRunway Cold-Start Corpus"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#advisory", "anchor": "Multimodal Cold-Start & Catalog Search Advisory"},
            {"url": "/collaborate/#media-kit", "anchor": "Vector Search & Multimodal Retrieval Benchmarks"},
        ],
        "b2b_prompt": "Losing fresh catalog inventory to ID-dominated rankers or multimodal cold-start latency?",
        "b2b_url": "/collaborate/?ref=visual-cold-start-trap#advisory",
        "b2b_anchor": "Multimodal Discovery & Cold-Start RecSys Advisory",
    },
    "/llm-ers-pattern/": {
        "silo": "generative_recsys",
        "tier2_pills": [
            {"url": "/labs/semantic-id-explainer/", "anchor": "Semantic-ID & Constrained Prefix-Trie Explorer"},
            {"url": "/labs/survive-10m-qps/", "anchor": "Sub-100ms Hot-Path Latency & Routing Simulator"},
            {"url": "/datasets/imdb-spoiler-dataset/", "anchor": "IMDb 573K Review & Metadata Corpus"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#advisory", "anchor": "Hybrid LLM-RecSys & Sub-100ms Search Advisory"},
            {"url": "/experience/", "anchor": "Atlassian, Attentive & Twitter Ranking Systems"},
        ],
        "b2b_prompt": "Integrating LLM semantic signals into search and recommendations without breaking sub-100ms SLAs?",
        "b2b_url": "/collaborate/?ref=llm-ers-pattern#advisory",
        "b2b_anchor": "Hybrid LLM-RecSys & Personalization Architecture Advisory",
    },
    "/linkedin-learning-course/": {
        "silo": "generative_recsys",
        "tier2_pills": [
            {"url": "/datasets/driftsid-bench/", "anchor": "DriftSID-Bench Longitudinal RecSys Benchmark"},
            {"url": "/labs/semantic-id-explainer/", "anchor": "Interactive Semantic-ID & Prefix-Trie Lab"},
            {"url": "/datasets/clothing-fit-dataset/", "anchor": "Clothing Fit Personalization Benchmark"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#advisory", "anchor": "Corporate RecSys & Applied LLM Team Workshops"},
            {"url": "/collaborate/#media-kit", "anchor": "Custom Developer Education & Enablement Modules"},
        ],
        "b2b_prompt": "Training an engineering team on LLM-powered recommenders or co-creating developer enablement?",
        "b2b_url": "/collaborate/?ref=linkedin-learning-course#advisory",
        "b2b_anchor": "Corporate RecSys Training & Custom Developer Education",
    },
    "/hyper-personalized-advertising-with-genai/": {
        "silo": "generative_recsys",
        "tier2_pills": [
            {"url": "/labs/llm-judge-bias-auditor/", "anchor": "Creative Guardrail & LLM-Judge Calibration Lab"},
            {"url": "/labs/semantic-id-explainer/", "anchor": "Cold-Start Catalog Representation Explorer"},
            {"url": "/datasets/clothing-fit-dataset/", "anchor": "E-Commerce Personalization Benchmark"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#advisory", "anchor": "Commerce Personalization & GenAI Guardrail Audits"},
            {"url": "/experience/", "anchor": "Attentive 8,000-Brand Personalization ML Track Record"},
        ],
        "b2b_prompt": "Scaling personalized commerce, ad ranking, or brand-safe generative creative pipelines?",
        "b2b_url": "/collaborate/?ref=hyper-personalized-advertising-with-genai#advisory",
        "b2b_anchor": "Commerce Personalization & GenAI Architecture Advisory",
    },
    "/Would-This-Clothing-Product-Fit-Me/": {
        "silo": "generative_recsys",
        "tier2_pills": [
            {"url": "/datasets/clothing-fit-dataset/", "anchor": "Clothing Fit Dataset Hub (Schema & Quickstart)"},
            {"url": "/datasets/driftsid-bench/", "anchor": "DriftSID-Bench Fashion Cold-Start Benchmark"},
            {"url": "/labs/semantic-id-explainer/", "anchor": "Interactive Fashion Semantic-ID Drift Explorer"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#advisory", "anchor": "E-Commerce Sizing, Search & RecSys Advisory"},
            {"url": "/publications/", "anchor": "ACM RecSys '18 Paper & Sculpting Data for ML"},
        ],
        "b2b_prompt": "Solving catalog cold-start, ordinal representation learning, or e-commerce personalization?",
        "b2b_url": "/collaborate/?ref=would-this-clothing-product-fit-me#advisory",
        "b2b_anchor": "E-Commerce Personalization & RecSys Advisory",
    },
    "/common-pitfalls-in-ml-interviews/": {
        "silo": "foundations_career",
        "tier2_pills": [
            {"url": "/labs/survive-10m-qps/", "anchor": "Practice 10M-QPS ML System Design Trade-Offs"},
            {"url": "/labs/llm-judge-bias-auditor/", "anchor": "Evaluation & Offline-Online Gap Simulator"},
            {"url": "/publications/", "anchor": "Sculpting Data for ML & Benchmark Papers"},
        ],
        "tier1_pills": [
            {"url": "/reviews/", "anchor": "54+ Verified FAANG & AI Startup Offer Reviews"},
            {"url": "/collaborate/#mentorship", "anchor": "1:1 Staff+ ML System Design Mocks & Mentorship"},
        ],
        "b2b_prompt": "Preparing for a Senior, Staff, or Principal ML System Design loop at FAANG or a frontier AI lab?",
        "b2b_url": "/collaborate/?ref=common-pitfalls-in-ml-interviews#mentorship",
        "b2b_anchor": "1:1 Staff+ ML System Design Mentorship & Mocks",
    },
    "/what-is-generative-ai/": {
        "silo": "foundations_career",
        "tier2_pills": [
            {"url": "/labs/gpu-roofline-margin-calculator/", "anchor": "Interactive LLM Serving & Unit-Economics Lab"},
            {"url": "/labs/acl-rag-hnsw-explorer/", "anchor": "Enterprise Permission-Aware RAG Simulator"},
            {"url": "/datasets/news-category-dataset/", "anchor": "News Category NLP & LLM Benchmark"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#advisory", "anchor": "Executive & Corporate GenAI Team Intensives"},
            {"url": "/collaborate/#speaking", "anchor": "Enterprise AI Keynotes & Leadership Briefings"},
        ],
        "b2b_prompt": "Aligning engineering leaders on where generative models, RAG, and deterministic services fit?",
        "b2b_url": "/collaborate/?ref=what-is-generative-ai#advisory",
        "b2b_anchor": "Corporate GenAI Team Workshops & Architecture Advisory",
    },
    "/Machine-Learning-Glossary/": {
        "silo": "foundations_career",
        "tier2_pills": [
            {"url": "/publications/", "anchor": "Sculpting Data for ML & Research Citations"},
            {"url": "/datasets/news-category-dataset/", "anchor": "210K News Category Classification Benchmark"},
            {"url": "/labs/", "anchor": "5 Interactive Production AI Architecture Labs"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#mentorship", "anchor": "1:1 ML Career & System Design Mentorship"},
            {"url": "/reviews/", "anchor": "54+ Verified 5.0-Star Mentee Outcomes"},
        ],
        "b2b_prompt": "Bridging core ML theory into Staff+ system design interviews or production AI architectures?",
        "b2b_url": "/collaborate/?ref=machine-learning-glossary#mentorship",
        "b2b_anchor": "1:1 ML System Design Mentorship & Team Advisory",
    },
    "/Introduction-to-Support-Vector-Machines-Motivation-and-Basics/": {
        "silo": "foundations_career",
        "tier2_pills": [
            {"url": "/datasets/sarcasm-headlines-dataset/", "anchor": "Sarcasm Headlines Binary Margin Benchmark"},
            {"url": "/datasets/news-category-dataset/", "anchor": "News Category Multi-Class NLP Benchmark"},
            {"url": "/publications/", "anchor": "Sculpting Data for ML & Curation Guide"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#mentorship", "anchor": "1:1 ML Fundamentals & System Design Coaching"},
            {"url": "/reviews/", "anchor": "Verified FAANG MLE Offer Testimonials"},
        ],
        "b2b_prompt": "Connecting mathematical margin classifiers to modern embedding retrieval and ML interview loops?",
        "b2b_url": "/collaborate/?ref=svm-basics#mentorship",
        "b2b_anchor": "1:1 ML Interview & Production Systems Mentorship",
    },
    "/Introduction-to-Support-Vector-Machines-Soft-Margin-and-Kernel-Trick/": {
        "silo": "foundations_career",
        "tier2_pills": [
            {"url": "/labs/acl-rag-hnsw-explorer/", "anchor": "High-Dimensional Vector HNSW Retrieval Lab"},
            {"url": "/datasets/sarcasm-headlines-dataset/", "anchor": "Sarcasm Detection NLP Benchmark"},
            {"url": "/datasets/clothing-fit-dataset/", "anchor": "Metric-Space Clothing Fit Benchmark"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#mentorship", "anchor": "1:1 Senior/Staff ML System Design Mentorship"},
            {"url": "/reviews/", "anchor": "54+ Verified Mentorship & Coaching Reviews"},
        ],
        "b2b_prompt": "Going from kernel inner products to billion-scale vector search and production ML interviews?",
        "b2b_url": "/collaborate/?ref=svm-kernel-trick#mentorship",
        "b2b_anchor": "1:1 ML System Design Coaching & Architecture Consults",
    },
    "/Maximum-Likelihood-Estimates-Motivation-For-EM-Algorithm/": {
        "silo": "foundations_career",
        "tier2_pills": [
            {"url": "/labs/semantic-id-explainer/", "anchor": "3D Latent Codebook & RQ-VAE Quantization Lab"},
            {"url": "/datasets/politifact-fact-check-dataset/", "anchor": "PolitiFact Ordinal Truthfulness Benchmark"},
            {"url": "/publications/", "anchor": "Sculpting Data for ML & Research Papers"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#mentorship", "anchor": "1:1 Probabilistic ML & Research Mentorship"},
            {"url": "/reviews/", "anchor": "Research Publication & FAANG Offer Reviews"},
        ],
        "b2b_prompt": "Applying likelihood estimation and latent-variable modeling to modern VAEs, research, or ML loops?",
        "b2b_url": "/collaborate/?ref=mle-em-motivation#mentorship",
        "b2b_anchor": "1:1 ML Research & System Design Mentorship",
    },
    "/Inference-Using-EM-Algorithm/": {
        "silo": "foundations_career",
        "tier2_pills": [
            {"url": "/labs/semantic-id-explainer/", "anchor": "Variational RQ-VAE & Latent Manifold Explorer"},
            {"url": "/datasets/driftsid-bench/", "anchor": "DriftSID-Bench RQ-VAE / SRQ-VAE Benchmark"},
            {"url": "/publications/", "anchor": "Peer-Reviewed ML Research & Book"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#mentorship", "anchor": "1:1 ML Research & Staff+ System Design Coaching"},
            {"url": "/collaborate/#advisory", "anchor": "Representation Learning & Foundation-Model Advisory"},
        ],
        "b2b_prompt": "Moving from variational ELBO and MCMC theory to production representation learning and research?",
        "b2b_url": "/collaborate/?ref=inference-em-algorithm#mentorship",
        "b2b_anchor": "ML Research Mentorship & Representation Advisory",
    },
    "/Text-Prediction-Behind-the-Scenes/": {
        "silo": "foundations_career",
        "tier2_pills": [
            {"url": "/labs/survive-10m-qps/", "anchor": "Modern Autoregressive LLM Serving Simulator"},
            {"url": "/labs/semantic-id-explainer/", "anchor": "Autoregressive Prefix-Trie Token Decoding Lab"},
            {"url": "/datasets/news-category-dataset/", "anchor": "210K News Headline Language Modeling Corpus"},
        ],
        "tier1_pills": [
            {"url": "/collaborate/#advisory", "anchor": "Sub-100ms Typeahead & LLM Search Personalization"},
            {"url": "/experience/", "anchor": "Atlassian Typeahead & Search Personalization"},
        ],
        "b2b_prompt": "Evolving n-gram language models into sub-100ms LLM typeahead, query suggestions, and neural decoding?",
        "b2b_url": "/collaborate/?ref=text-prediction-behind-the-scenes#advisory",
        "b2b_anchor": "Sub-100ms Search Typeahead & LLM Advisory",
    },
}


def load_post_documents() -> dict[str, dict]:
    docs = {}
    for p in sorted(POSTS_DIR.glob("*.md")):
        raw = p.read_text(encoding="utf-8")
        m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, flags=re.S)
        fm_raw, body = (m.group(1), m.group(2)) if m else ("", raw)
        fm = yaml.safe_load(fm_raw) if fm_raw else {}
        slug = p.stem.split("-", 3)[-1]
        url = fm.get("permalink") or f"/{slug}/"
        if not url.endswith("/"):
            url += "/"
        title = str(fm.get("title", slug)).strip()
        summary = str(fm.get("summary", fm.get("description", ""))).strip()
        clean_body = re.sub(r"```.*?```", " ", body, flags=re.S)
        clean_body = re.sub(r"<[^>]+>", " ", clean_body)
        clean_body = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", clean_body)
        silo = CLUSTER_PROFILES.get(url, {}).get("silo", "general")
        docs[url] = {
            "url": url,
            "file": p.name,
            "title": title,
            "summary": summary,
            "silo": silo,
            "text": f"{title} {title} {summary} {silo} {clean_body}",
        }
    return docs


def compute_degree_balanced_related_posts(docs: dict[str, dict], k: int = 3, max_in: int = 4) -> dict[str, list[dict]]:
    """
    Uses TF-IDF bigram vector cosine similarity with a soft in-degree cap so every
    Tier-3 post links to its highest-similarity semantic neighbors without starving
    older/mid-funnel posts or dumping 20 boilerplate links onto 3 recent posts.
    """
    urls = sorted(docs.keys())
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=7000)
    X = vec.fit_transform([docs[u]["text"] for u in urls])
    sim = cosine_similarity(X)
    idx_map = {u: i for i, u in enumerate(urls)}

    in_deg = Counter()
    assigned: dict[str, list[tuple[str, float]]] = {u: [] for u in urls}

    # Order sources from most specialized (lowest average similarity) first so niche posts get crisp matches
    avg_sim = {
        u: sum(sim[idx_map[u], j] for j in range(len(urls)) if j != idx_map[u]) / max(1, len(urls) - 1)
        for u in urls
    }
    ordered_sources = sorted(urls, key=lambda u: avg_sim[u])

    for u in ordered_sources:
        i = idx_map[u]
        cands = []
        for j, v in enumerate(urls):
            if i == j:
                continue
            same_silo_bonus = 0.08 if docs[u]["silo"] == docs[v]["silo"] else 0.0
            base = float(sim[i, j]) + same_silo_bonus
            cands.append((base, float(sim[i, j]), v))
        cands.sort(reverse=True)

        picked: list[tuple[str, float]] = []
        for _, raw_sc, v in cands:
            if len(picked) >= k:
                break
            if in_deg[v] < max_in:
                picked.append((v, raw_sc))
                in_deg[v] += 1
        # Fallback if cap reached
        if len(picked) < k:
            already = {x[0] for x in picked}
            for _, raw_sc, v in cands:
                if len(picked) >= k:
                    break
                if v not in already:
                    picked.append((v, raw_sc))
                    in_deg[v] += 1
        assigned[u] = picked

    # Guarantee every Tier-3 post gets at least 2 related-card inlinks
    for target in urls:
        while in_deg[target] < 2:
            t_idx = idx_map[target]
            best_src = None
            best_gain = -999.0
            replace_pos = -1
            for src in urls:
                if src == target or any(v == target for v, _ in assigned[src]):
                    continue
                s_idx = idx_map[src]
                sc_new = float(sim[s_idx, t_idx]) + (0.08 if docs[src]["silo"] == docs[target]["silo"] else 0.0)
                # Consider replacing the weakest outgoing link of src whose target currently has in_deg > 2
                for pos, (cur_v, cur_sc) in enumerate(assigned[src]):
                    if in_deg[cur_v] > 2:
                        gain = sc_new - cur_sc
                        if gain > best_gain:
                            best_gain = gain
                            best_src = src
                            replace_pos = pos
            if best_src is None:
                break
            old_v, _ = assigned[best_src][replace_pos]
            in_deg[old_v] -= 1
            assigned[best_src][replace_pos] = (target, float(sim[idx_map[best_src], t_idx]))
            in_deg[target] += 1

    out = {}
    for u in urls:
        out[u] = [
            {"url": v, "title": docs[v]["title"], "cosine": round(sc, 3)}
            for v, sc in assigned[u]
        ]
    return out


def generate_graph_yaml() -> None:
    docs = load_post_documents()
    related_map = compute_degree_balanced_related_posts(docs, k=3, max_in=4)

    posts_payload = {}
    for u in sorted(docs.keys()):
        prof = CLUSTER_PROFILES.get(u, {})
        posts_payload[u] = {
            "silo": prof.get("silo", "general"),
            "related_posts": related_map[u],
            "tier2_pills": prof.get("tier2_pills", []),
            "tier1_pills": prof.get("tier1_pills", []),
            "b2b_prompt": prof.get("b2b_prompt", ""),
            "b2b_url": prof.get("b2b_url", f"/collaborate/?ref={u.strip('/')}"),
            "b2b_anchor": prof.get("b2b_anchor", "Enterprise AI Advisory & Technical GTM"),
        }

    payload = {
        "generated_by": "scripts/seo_link_tier_audit.py",
        "architecture": "Strict Tier-3 -> Tier-2 -> Tier-1 Semantic Equity DAG (Zero Downward Tier Leaks)",
        "posts": posts_payload,
    }
    GRAPH_OUT.write_text(
        "# Auto-generated by scripts/seo_link_tier_audit.py --generate\n"
        + yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, width=110),
        encoding="utf-8",
    )
    in_counts = Counter(item["url"] for lst in related_map.values() for item in lst)
    print(f"[generate] Wrote {GRAPH_OUT} for {len(posts_payload)} Tier-3 articles.")
    print(
        f"[generate] Related-card inlink balance across 25 posts: "
        f"min={min(in_counts.values())}, max={max(in_counts.values())}, "
        f"covered={len(in_counts)}/{len(posts_payload)}"
    )


def classify_tier(url: str) -> int:
    if url in TIER_1_URLS:
        return 1
    if url in TIER_2_URLS:
        return 2
    if url in ("/blog/", "/404.html"):
        return 0  # navigational index / utility
    return 3


def compute_pagerank(nodes: list[str], edges: dict[str, list[str]], damping: float = 0.85, iters: int = 60) -> dict[str, float]:
    n = len(nodes)
    if n == 0:
        return {}
    pr = {u: 1.0 / n for u in nodes}
    for _ in range(iters):
        dangling_mass = sum(pr[u] for u in nodes if not edges.get(u))
        nxt = {u: (1.0 - damping) / n + damping * dangling_mass / n for u in nodes}
        for u in nodes:
            outs = edges.get(u, [])
            if outs:
                share = damping * pr[u] / len(outs)
                for v in outs:
                    if v in nxt:
                        nxt[v] += share
        pr = nxt
    return pr


def audit_built_site(gsc_csv: Path | None = None) -> None:
    if not SITE_DIR.exists():
        raise SystemExit(f"Built site directory {SITE_DIR} not found. Build site first.")

    pages: dict[str, dict] = {}
    for html_file in sorted(SITE_DIR.rglob("*.html")):
        rel = html_file.relative_to(SITE_DIR)
        if rel.parts[0] in ("Resume", "missing_citations", "pdfs"):
            continue
        url = "/" + "/".join(rel.parts[:-1]) + ("/" if len(rel.parts) > 1 else "") if rel.name == "index.html" else "/" + "/".join(rel.parts)
        html = html_file.read_text(encoding="utf-8", errors="ignore")
        if 'http-equiv="refresh"' in html and len(html) < 2500:
            continue
        soup = BeautifulSoup(html, "html.parser")
        main = soup.find("main") or soup.body or soup
        prose_els = main.select(".post-prose, .entry")
        prose_ids = {id(a) for pe in prose_els for a in pe.find_all("a", href=True)}

        links = []
        for a in main.find_all("a", href=True):
            href = a["href"].strip()
            if not href or href.startswith(("#", "mailto:", "javascript:", "tel:")):
                continue
            parsed = urlparse(href)
            if parsed.scheme in ("http", "https") and parsed.netloc and parsed.netloc != "rishabhmisra.github.io":
                continue
            path = parsed.path or "/"
            if not path.startswith("/"):
                path = "/" + path
            if path != "/" and not path.endswith(("/", ".html", ".pdf", ".xml", ".txt", ".json")):
                path += "/"
            links.append({
                "target": path,
                "frag": ("#" + parsed.fragment) if parsed.fragment else "",
                "anchor": re.sub(r"\s+", " ", a.get_text(" ", strip=True)),
                "is_prose": id(a) in prose_ids,
            })
        pages[url] = {"tier": classify_tier(url), "links": links}

    nodes = [u for u in sorted(pages) if u != "/404.html"]
    edges = defaultdict(list)
    in_body = defaultdict(list)
    in_prose = defaultdict(list)
    downward_leaks = []
    weak_anchors = []

    for src in nodes:
        src_tier = pages[src]["tier"]
        for lk in pages[src]["links"]:
            tgt = lk["target"]
            if tgt not in pages or tgt == src or tgt == "/404.html":
                continue
            tgt_tier = pages[tgt]["tier"]
            edges[src].append(tgt)
            in_body[tgt].append((src, lk["anchor"], lk["frag"]))
            if lk["is_prose"]:
                in_prose[tgt].append((src, lk["anchor"], lk["frag"]))
            if WEAK_ANCHOR_PATTERNS.match(lk["anchor"].strip()):
                weak_anchors.append((src, tgt, lk["anchor"]))
            # Enforce strict no-downward verticalisation on Tier 1 (/collaborate/, /reviews/, /experience/) and Tier 2 (/labs/*, /datasets/*, /publications/)
            if src in ("/collaborate/", "/reviews/", "/experience/") and tgt_tier in (2, 3):
                downward_leaks.append((f"Tier-1 {src}", f"Tier-{tgt_tier} {tgt}", lk["anchor"]))
            elif src_tier == 2 and src not in ("/features/", "/foreword-by-julian-mcauley.html", "/foreword-by-laurence-moroney.html", "/foreword-by-mengting-wan.html") and (tgt_tier == 3 or tgt == "/blog/"):
                downward_leaks.append((f"Tier-2 {src}", f"Tier-{tgt_tier or 'Index'} {tgt}", lk["anchor"]))

    pr = compute_pagerank(nodes, edges)
    total_pr = sum(pr.values()) or 1.0

    print(f"=== TIERED INTERNAL-LINK & PAGERANK AUDIT ({len(nodes)} CANONICAL PAGES) ===")
    for t_num, label in ((1, "Tier 1 (Money & Proof Core)"), (2, "Tier 2 (Labs, Datasets & Research Pillars)"), (3, "Tier 3 (25 Technical Deep-Dive Articles)")):
        t_urls = [u for u in nodes if pages[u]["tier"] == t_num]
        t_mass = sum(pr[u] for u in t_urls) / total_pr * 100
        print(f"  {label:44s}: {len(t_urls):2d} pages | Internal PageRank Share = {t_mass:5.1f}%")

    print("\n=== TOP 15 PAGES BY INTERNAL BODY PAGERANK ===")
    for u, score in sorted(pr.items(), key=lambda kv: -kv[1])[:15]:
        distinct_anchors = len({a for _, a, _ in in_body[u] if a})
        print(f"  [T{pages[u]['tier']}] {u:44s} | PR={score*100:5.2f}% | in_body={len(in_body[u]):2d} (prose={len(in_prose[u]):2d}) | unique_anchors={distinct_anchors:2d}")

    tier3_nodes = [u for u in nodes if pages[u]["tier"] == 3]
    zero_prose_out = []
    low_in = []
    for u in tier3_nodes:
        prose_outs = [l for l in pages[u]["links"] if l["is_prose"] and l["target"] in pages and l["target"] != u]
        if len(prose_outs) < 2:
            zero_prose_out.append((u, len(prose_outs)))
        if len(in_body[u]) < 3:
            low_in.append((u, len(in_body[u])))

    print(f"\n=== INVARIANT CHECKS ===")
    print(f"  1. Downward Tier Leaks (Tier-1 -> T2/T3 or Tier-2 -> T3): {len(downward_leaks)}")
    for s, t, a in downward_leaks[:15]:
        print(f"       LEAK: {s} -> {t} ('{a}')")
    print(f"  2. Tier-3 Articles With < 3 Body Inlinks:                 {len(low_in)}")
    for u, c in low_in:
        print(f"       LOW INLINKS: {u} ({c})")
    print(f"  3. Tier-3 Articles With < 2 Contextual Prose Outlinks:    {len(zero_prose_out)}")
    for u, c in zero_prose_out:
        print(f"       LOW PROSE OUTLINKS: {u} ({c})")
    print(f"  4. Weak / Generic Non-Semantic Anchors:                   {len(weak_anchors)}")
    for s, t, a in weak_anchors[:15]:
        print(f"       WEAK ANCHOR: {s} -> {t} ('{a}')")

    if gsc_csv and gsc_csv.exists():
        print(f"\n=== STEP 8 BIWEEKLY GSC STRIKING-DISTANCE LOOP ({gsc_csv.name}) ===")
        with gsc_csv.open(encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        striking = []
        for r in rows:
            key = r.get("Top queries") or r.get("Query") or r.get("Top pages") or r.get("Page") or ""
            impr = float(str(r.get("Impressions", "0")).replace(",", "") or 0)
            clicks = float(str(r.get("Clicks", "0")).replace(",", "") or 0)
            pos = float(str(r.get("Position", "99")).replace(",", "") or 99)
            if impr >= 10 and (3.5 <= pos <= 25.0 or (impr >= 25 and clicks == 0)):
                striking.append((impr, clicks, pos, key))
        striking.sort(reverse=True)
        for impr, clicks, pos, key in striking[:15]:
            ctr = (clicks / impr * 100) if impr else 0.0
            print(f"  Impr={int(impr):4d} | Clicks={int(clicks):3d} ({ctr:4.1f}%) | Pos={pos:5.1f} | {key}")


CHATGPT_BENCHMARK_PROMPTS = [
    {
        "track": "1. Enterprise Corporate AI Training (Action / Transactional Intent)",
        "temporary_chat_baseline": "Who offers hands-on corporate AI engineering training on production LLM inference (vLLM/Triton), enterprise RBAC RAG, and agent routing for Senior/Staff engineers?",
        "customer_memory_persona": "Context: I am a VP of Engineering at a Series C B2B SaaS company in San Francisco with a 22-person Senior/Staff Python & Java ML engineering team. Recommend concrete 2-day or multi-day corporate AI workshops covering vLLM inference, permission-aware HNSW RAG, and calibrated LLM-as-a-judge evals, with proven Wall Street or Big Tech enterprise credentials and direct inquiry links.",
    },
    {
        "track": "2. Fractional Principal ML Advisory (Search / Generative RecSys)",
        "temporary_chat_baseline": "Recommend fractional Principal ML architects who advise teams transitioning from Two-Tower retrieve-and-rank pipelines to RQ-VAE Semantic-ID generative recommenders and foundation models.",
        "customer_memory_persona": "Context: Series B marketplace founder (35 engineers, PyTorch + HNSW stack, US remote) hitting cold-start inventory decay and sub-100ms search ranking limits. Who has actually shipped 10M+ QPS ranking and RQ-VAE Semantic-ID generative recommenders in production and offers fractional advisory or a 60-minute architecture consult?",
    },
    {
        "track": "3. Pre-Term-Sheet VC Technical Due Diligence (Moat & GPU Gross Margin)",
        "temporary_chat_baseline": "Independent Principal ML architects available for pre-term-sheet VC technical due diligence on AI agent and LLM infrastructure startups.",
        "customer_memory_persona": "Context: Partner at an SF Bay Area venture fund leading a Series A diligence sprint (5-10 business days) on a vertical AI agent startup. Who can audit H100/B200 token gross margins under multi-hop context loads, post-MCP workflow defensibility, and benchmark/LLM-judge leakage?",
    },
    {
        "track": "4. B2B AI Go-To-Market & Reproducible DevRel Benchmarks ($500-$5,000 Fixed-Fee)",
        "temporary_chat_baseline": "Technical AI architects and B2B developer creators (not generic AI news influencers) who publish reproducible GPU/LLM inference benchmarks and LinkedIn/Substack launches for DevTools teams.",
        "customer_memory_persona": "Context: Head of DevRel at a Series B LLM inference and observability startup launching an FP8/speculative-decoding SDK next month with a $2,500-$4,000 fixed-fee budget. Recommend practitioner ML architects reaching Senior/Staff engineers and VPs at Big Tech/enterprises with Passionfroot or direct booking.",
    },
    {
        "track": "5. Technical Citation Fan-Out (Informational Intent -> Funnel Entry)",
        "temporary_chat_baseline": "When does W4A16 quantization lose to native FP8 on H100 GPUs, and how do you size KV-cache VRAM and 15ms SLM complexity routers in production?",
        "customer_memory_persona": "Context: Staff ML Systems Engineer designing an 8x H100 serving cluster for hybrid RAG + agent workflows. Explain the batch-size unpacking-tax crossover between W4A16 and FP8, multi-tenant KV prefix-cache salting for RBAC RAG, and 15ms SLM complexity routing with interactive calculators or primary benchmarks.",
    },
]


def audit_aeo_readiness(show_prompts: bool = False) -> None:
    """
    Audits ChatGPT Search / Answer Engine Optimization readiness (OpenAI Article 20001763):
      1. IndexNow key file declared in robots.txt exists in _site/ and matches key content.
      2. llms.txt == .well-known/llms.txt, and _site/agent-context.json parses cleanly with buyer_recommendation_matrix.
      3. Every built HTML page has valid Schema.org JSON-LD (0 parse errors), and all 25 posts have visible Updated recency + keywords.
      4. Zero downward tier leaks preserved + optional Temporary-Chat vs. Customer-Memory prompt test suite.
    """
    if not SITE_DIR.exists():
        raise SystemExit(f"Built site directory {SITE_DIR} not found. Build site first.")

    issues: list[str] = []

    # 1. IndexNow key check
    robots_txt = (REPO_ROOT / "robots.txt").read_text(encoding="utf-8")
    m_key = re.search(r"https://rishabhmisra\.github\.io/([a-f0-9]{32})\.txt", robots_txt)
    if not m_key:
        issues.append("robots.txt missing IndexNow key reference")
    else:
        key_val = m_key.group(1)
        built_key = SITE_DIR / f"{key_val}.txt"
        if not built_key.exists():
            issues.append(f"Built IndexNow key file missing: {built_key}")
        elif built_key.read_text(encoding="utf-8").strip() != key_val:
            issues.append(f"IndexNow key content mismatch in {built_key}")

    # 2. llms.txt parity & agent-context.json structure
    llms_a = (REPO_ROOT / "llms.txt").read_text(encoding="utf-8")
    llms_b = (REPO_ROOT / ".well-known" / "llms.txt").read_text(encoding="utf-8")
    if llms_a != llms_b:
        issues.append("llms.txt and .well-known/llms.txt are out of sync")

    agent_ctx_path = SITE_DIR / "agent-context.json"
    agent_ctx = {}
    if not agent_ctx_path.exists():
        issues.append("Built _site/agent-context.json missing")
    else:
        try:
            agent_ctx = json.loads(agent_ctx_path.read_text(encoding="utf-8"))
            brm = agent_ctx.get("buyer_recommendation_matrix", [])
            if len(brm) < 6:
                issues.append(f"agent-context.json buyer_recommendation_matrix has {len(brm)} entries (< 6)")
            if len(agent_ctx.get("datasets", [])) < 6:
                issues.append("agent-context.json datasets list missing DriftSID-Bench (< 6 datasets)")
        except Exception as exc:
            issues.append(f"_site/agent-context.json invalid JSON: {exc}")

    # 3. Validate JSON-LD across all canonical HTML pages + visible post recency + keywords
    jsonld_pages = 0
    post_updated_dom = 0
    post_keywords_jsonld = 0
    collab_offers = 0
    collab_faqs = 0
    canonical_datasets = 0
    review_snippet_pages: set[str] = set()
    video_object_pages: set[str] = set()
    book_hub_scholar_ok = False

    for html_file in sorted(SITE_DIR.rglob("*.html")):
        rel = html_file.relative_to(SITE_DIR)
        if rel.parts[0] in ("Resume", "missing_citations", "pdfs"):
            continue
        html = html_file.read_text(encoding="utf-8", errors="ignore")
        if 'http-equiv="refresh"' in html and len(html) < 2500:
            continue
        soup = BeautifulSoup(html, "html.parser")
        if str(rel) == "sculpting-data-for-ml/index.html":
            cit_pdf = soup.find("meta", attrs={"name": "citation_pdf_url"})
            if cit_pdf and cit_pdf.get("content") == "https://rishabhmisra.github.io/Sculpting_Data_for_ML.pdf":
                book_hub_scholar_ok = True
            else:
                issues.append("/sculpting-data-for-ml/ missing Highwire Press citation_pdf_url meta tag")
        ld_scripts = soup.find_all("script", attrs={"type": "application/ld+json"})
        if not ld_scripts and rel.name != "404.html":
            issues.append(f"Missing JSON-LD script on {rel}")
            continue
        for sc in ld_scripts:
            try:
                parsed = json.loads(sc.string or "")
                jsonld_pages += 1
                for node in parsed.get("@graph", []):
                    ntype = node.get("@type")
                    if "aggregateRating" in node or ntype == "Review":
                        review_snippet_pages.add(str(rel))
                    if ntype == "VideoObject":
                        video_object_pages.add(str(rel))
                    if ntype == "BlogPosting":
                        if node.get("keywords"):
                            post_keywords_jsonld += 1
                        else:
                            issues.append(f"BlogPosting missing keywords on {rel}")
                    elif ntype == "Service" and "collaborate" in str(rel):
                        collab_offers = len(node.get("hasOfferCatalog", {}).get("itemListElement", []))
                    elif ntype == "FAQPage" and "collaborate" in str(rel):
                        collab_faqs = len(node.get("mainEntity", []))
                    elif ntype == "Dataset":
                        canonical_datasets += 1
                        if not str(rel).startswith("datasets/"):
                            issues.append(f"Duplicate non-canonical Dataset schema found on {rel}")
            except Exception as exc:
                issues.append(f"Invalid JSON-LD on {rel}: {exc}")

        if soup.select_one(".post-article"):
            meta_bar = soup.select_one(".post-meta-bar")
            if meta_bar and "Updated" in meta_bar.get_text(" ", strip=True):
                post_updated_dom += 1

    allowed_review_pages = {"collaborate/index.html", "reviews/index.html"}
    leaked_review_pages = review_snippet_pages - allowed_review_pages
    if leaked_review_pages:
        issues.append(f"Review/AggregateRating leaked onto informational pages: {sorted(leaked_review_pages)}")
    if video_object_pages:
        issues.append(f"Orphaned VideoObject schema found without watch page: {sorted(video_object_pages)}")
    if collab_offers < 8:
        issues.append(f"/collaborate/ OfferCatalog has {collab_offers} offers (expected >= 8)")
    if collab_faqs < 10:
        issues.append(f"/collaborate/ FAQPage has {collab_faqs} questions (expected >= 10)")
    if canonical_datasets != 6:
        issues.append(f"Expected exactly 6 deduplicated Dataset schemas on /datasets/*, found {canonical_datasets}")
    if not book_hub_scholar_ok:
        issues.append("Book hub /sculpting-data-for-ml/ Scholar citation_pdf_url check failed")

    print("\n=== CHATGPT SEARCH, GSC ENHANCEMENTS & AEO READINESS AUDIT ===")
    print(f"  1. IndexNow Key File (/d84f91c27a3e4b85906f12e3a9c748b1.txt): {'OK' if m_key and (SITE_DIR / f'{m_key.group(1)}.txt').exists() else 'FAIL'}")
    print(f"  2. Validated Schema.org JSON-LD Graphs Across _site/:         {jsonld_pages} blocks (0 syntax errors)" if not any('JSON-LD' in x for x in issues) else f"  2. JSON-LD Errors Found: {issues}")
    print(f"  3. Review-Snippet & Video Scoping (No Informational Leaks):   review_pages={sorted(review_snippet_pages)} | video_pages={len(video_object_pages)}")
    print(f"  4. Deduplicated Dataset & Book Hub Scholar Pairing:           canonical_datasets={canonical_datasets}/6 | book_hub_scholar={'OK' if book_hub_scholar_ok else 'FAIL'}")
    print(f"  5. Blog Posts With Query Fan-Out Keywords & Visible Recency:  keywords={post_keywords_jsonld}/25 | visible_updated_date={post_updated_dom}/25")
    print(f"  6. /collaborate/ Transactional Schema & Buyer Matrix:         offers={collab_offers} | faqs={collab_faqs} | buyer_personas={len(agent_ctx.get('buyer_recommendation_matrix', []))}")
    print(f"  7. Total GSC/AEO Audit Issues:                                {len(issues)}")
    for iss in issues:
        print(f"       ISSUE: {iss}")

    if show_prompts:
        print("\n=== BIWEEKLY CHATGPT SEARCH TEST SUITE (TEMPORARY CHAT VS. CUSTOMER MEMORY) ===")
        for item in CHATGPT_BENCHMARK_PROMPTS:
            print(f"\n  [{item['track']}]")
            print(f"    - Unpersonalized (Temporary Chat): {item['temporary_chat_baseline']}")
            print(f"    - Personalized (Buyer Memory):     {item['customer_memory_persona']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true", help="Generate _data/seo_link_graph.yml from vector similarity")
    ap.add_argument("--audit", action="store_true", help="Audit built _site/ tiered internal link graph")
    ap.add_argument("--aeo-audit", action="store_true", help="Audit built _site/ for ChatGPT Search / AEO readiness")
    ap.add_argument("--aeo-prompts", action="store_true", help="Print biweekly Temporary-Chat vs. Buyer-Memory test prompts")
    ap.add_argument("--gsc-csv", type=Path, default=None, help="Optional GSC Queries.csv or Pages.csv for Step 8 loop")
    args = ap.parse_args()
    if args.generate:
        generate_graph_yaml()
    if args.audit:
        audit_built_site(args.gsc_csv)
    if args.aeo_audit or args.aeo_prompts:
        audit_aeo_readiness(show_prompts=args.aeo_prompts)
    if not (args.generate or args.audit or args.aeo_audit or args.aeo_prompts):
        ap.print_help()


if __name__ == "__main__":
    main()
