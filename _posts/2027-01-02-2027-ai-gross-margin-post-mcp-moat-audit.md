---
layout: post
type: blog
title: "The 2027 AI Gross-Margin and Post-MCP Moat Audit: 20 Production Architecture Checks"
comments: true
mathjax: true
summary: "Why a 10x drop in per-token API prices still leaves flat $40/month seats gross-margin negative, why a 95% KV cache hit rate still stalls 19.6 seconds in GPU queues, and 20 production checks separating durable AI systems from fragile MCP wrappers."
image: "/images/blog/vc-2027-margin-physics.svg"
image_alt: "Architectural comparison of fragile 2027 MCP agent wrappers (-305% gross margin) versus production systems above the MCP Line (+81% gross margin) with negative crossovers"
show_hero: true
last_modified_at: 2027-01-02
keywords: ["2027 AI gross margin", "agentic COGS", "post-MCP defensibility", "prompt caching 21.7% breakeven", "sticky KV prefix cache queue latency", "multi-tenant ACL HNSW retrieval", "production AI architecture scorecard"]
---

Over the past twenty-four months, frontier LLM API prices per million tokens dropped nearly tenfold, convincing many builders and investors that AI gross margins would naturally converge toward 80% SaaS benchmarks. Production income statements entering 2027 tell the opposite story: across multi-step agent products priced on flat \$20-\$60/month seats, realized gross margins routinely stall between 42% and 58%, and several teams see cost of goods sold (COGS) grow faster than net new ARR as power-user adoption scales.

The culprit is multiplicative token inflation. Per-token prices fell linearly, while tokens billed per resolved user action exploded quadratically. In 2024, an AI feature meant a single-turn prompt reading 1,500 tokens and emitting 250 output tokens. In 2027, an autonomous agentic workflow mounts dozens of Model Context Protocol (MCP) tool schemas, appends raw JSON tool observations inline across `S = 4` to `8` sequential turns, emits `2,000-8,000` reasoning tokens per step, and retries failed trajectories.

Two late-December 2026 empirical benchmarks quantified the exact magnitude of **the Agentic COGS Trap** and **the Sticky-Queue Paradox**:

- **Upfront MCP Schema Token Tax (`Corsair`, `N = 15` MCP servers / `274` tools):** A standard 6-server developer MCP stack loads **`79,652` upfront schema tokens** before the user types a single word. Serialized JSON schemas tokenize at **`2.2-2.9` UTF-8 bytes/token** (`~66%` denser than the naive `chars/4` folk heuristic), and **`47.4%` (`130/274`) of audited production tools lacked `readOnlyHint`** metadata.
- **The Sticky-Queue Paradox (`vLLM-Router AgentX 256k`, `N = 68,266` multi-turn calls):** Maximizing prompt-cache hits alone does not rescue bloated MCP stacks. Across `393` multi-turn sessions where `79.3%` of tool rebounds arrived inside `10` seconds, **`~95%` sticky prefix-cache hit rates still stalled `19.58` seconds in GPU engine queues (`21.23s` P99 TTFT)** because giant upfront prefixes pinned bursty sessions onto hot replicas.

## Reconciled Prompt-Cache Unit Economics

Write out the exact realized inference COGS of one verified user outcome (`C_blended`) across an `S`-step frontier loop under real prompt-cache billing (`m_read P_in` on cache hits, `m_write P_in` on cache writes/misses, persistent context `N_ctx`, 0-indexed cumulative tool observations `(s - 1) N_obs`, subagent summarization cost `(S - 1) C_sub`, and first-pass completion probability `p_step^S`):

<div>
$$
\begin{aligned}
&C_{\text{frontier}}(S) = \frac{1}{p_{\text{step}}(K_{\text{tools}})^{S}} \Bigg[ \sum_{s=1}^{S} \Big( N_{\text{pre}} P_{\text{in}} \big(m_{\text{read}}\, r_{\text{cache}} + m_{\text{write}}(1 - r_{\text{cache}})\big) \\
&\qquad + \big(N_{\text{ctx}} + (s - 1) N_{\text{obs}}\big) P_{\text{in}} + (N_{\text{think}} + N_{\text{out}}) P_{\text{out}} \Big) + (S - 1) C_{\text{sub}} \Bigg]
\end{aligned}
$$
</div>

<div>
$$
C_{\text{blended}} = C_{\text{router}} + \alpha_{\text{fast}}\, C_{\text{SLM}} + (1 - \alpha_{\text{fast}})\, C_{\text{frontier}}(S_{\text{opt}})
$$
</div>

<figure class="post-inline-figure">
  <img src="{{ site.baseurl }}/images/blog/vc-2027-fig1-cogs-seat-cliff.svg" width="920" height="355" alt="Two-panel quantitative chart showing super-linear COGS per task across agent step depth S=1 to S=8 and monthly gross profit collapse on a $40/month seat past 3.7 workflows per workday" loading="lazy" decoding="async">
  <figcaption class="tex2jax_ignore"><strong>Figure 1:</strong> (a) Realized inference COGS per resolved task scales super-linearly with reasoning depth <code>S</code> as cumulative tool JSON observations compound with retry multiplier <code>1 / p^S</code>. (b) On a flat $40/month seat, an unrouted 6-step loop ($0.54/task) crosses $0 gross profit at 3.7 workflows/workday and loses $121/month (-305% gross margin) at 15 workflows/workday, whereas routing 80% of routine intents through a &lt;15 ms compact gatekeeper with lazy top-5 MCP discovery and 85% immutable prefix caching restores +81.3% gross margin ($0.025/task).</figcaption>
</figure>

Evaluating that equation across two frontier API pricing tiers exposes two sharp economic cliffs:

1. **Primary Frontier Tier (`P_in = $1.25/1M`, `P_out = $10.00/1M`, `m_read = 0.10`, `m_write = 1.00`):**
   - *Unrouted 6-step loop* (`S = 6`, `N_pre = 18,000` tokens across `50` mounted MCP schemas, `N_ctx = 2,500`, `N_obs = 4,000` -> `60,000` cumulative observation tokens across steps `2..6`, `N_think + N_out = 2,500`, `r_cache = 0.25` from dynamic timestamps injected at Byte 0, `C_sub = $0`, `p_step^6 = 0.65`): one resolved workflow burns `158,700` effective input tokens and `15,000` output tokens, costing **`$0.536 ~= $0.54/task`**. On a **\$40/month seat**, a power user running `15` workflows per workday (`300/month`) burns **\$161-\$162/month in raw inference COGS**, driving **-\$121 to -\$122/month gross profit (`-305%` gross margin)** and crossing \$0 gross profit at **`3.7` workflows/workday**.
   - *Routed above-the-line stack* (`C_router = $0.0005` amortized across a `3.0M` calls/mo `2x L4` HA router pair, `alpha_fast = 0.80` handled by a compact `1.5B-4B` fast path at `C_SLM = $0.0005`, `20%` slow path capped at `S_opt = 4` with lazy top-`5` schema mounting `N_pre = 1,800`, `K = 1` ephemeral subagent summaries compressing `N_obs` from `4,000 -> 250` tokens at `3 * C_sub = $0.00274`, immutable Byte-0 prefix `r_cache = 0.85`, and `p_step^4 = 0.89`): blended unit cost drops **`95.4%`** to **`$0.0250/task`** (\$7.50/month COGS -> **+\$32.50/month gross profit, `81.25%` gross margin**).
2. **Cache-Write Surcharge Tier (`P_in = $3.00/1M`, `P_out = $15.00/1M`, `m_read = 0.10`, `m_write = 1.25` -> `21.74%` Hit-Rate Breakeven):**
   - Whenever dynamic timestamps, session UUIDs, or unstable tool-schema ordering drop `r_cache` below `0.25 / 1.15 = 21.74%`, `1.25x` cache-write surcharges exceed `0.10x` read discounts and *raise* prefill spend by up to `+25%`. At `r_cache = 0.15`, the exact same 6-step loop jumps to **`$1.23/task`** on `18K` schemas and **`$3.07/task`** on an unpruned `79,652`-token 6-server MCP stack.

## Crossing the MCP Line: Defensibility and Multi-Tenant Security

If token inflation erodes gross margins, Model Context Protocol (MCP) standardization erodes shallow workflow moats. Once first-party SaaS vendors ship native MCP endpoints, mounting 40 connectors takes twenty minutes and creates zero terminal defensibility. Production systems entering 2027 split sharply across **the MCP Line**:

<figure class="post-inline-figure">
  <img src="{{ site.baseurl }}/images/blog/vc-2027-post-mcp-architecture.svg" width="920" height="358" alt="Two-panel architectural diagram showing proprietary layers above the MCP Line and authorized Top-10 retrieval recall across RBAC selectivity down to 0.1%" loading="lazy" decoding="async">
  <figcaption class="tex2jax_ignore"><strong>Figure 2:</strong> (a) Public SaaS MCP connectors and frontier model APIs below the MCP Line commoditize within weeks; durable defensibility lives above the line in &lt;5-second human artifact edit-diff flywheels, out-of-band AST/WAL execution contracts, and ACL-salted routing state. (b) Across a 20M-chunk multi-tenant index, global Top-50 ANN post-filtering collapses to 2% recall at 0.5% RBAC selectivity and unpartitioned HNSW pre-filtering stalls at 37%, whereas switching dynamically to Roaring-Bitmap exact SIMD scan below 2% selectivity preserves 96% authorized recall.</figcaption>
</figure>

1. **Proprietary post-training and human edit-diff flywheels (`SFT / DPO` before `RLVR`):** Passive thumbs-up/down clicks yield `<1%` usable signal, and terminal-outcome `RLVR` over a `15,000`-token trajectory supplies `<= 6.7e-5` bits of reward per token. A durable flywheel designs the product UI so domain experts can verify or edit an agent's artifact (SQL plan, code diff, legal clause, procurement ledger) in **`<5 seconds`**, converting dense human diffs into `SFT / DPO` and step-verified `RLVR / GRPO` updates. *Monday-Morning Frontier-Swap Test:* If a rival mounts next quarter's frontier API over the exact same public MCP servers on Monday morning, does accumulated post-training state still win blind domain evals by `>15%`?
2. **Out-of-band deterministic execution contracts:** Enterprise buyers block deployments when agents confuse an `HTTP 200` text claim with a committed business state, omit `readOnlyHint` guards, or double-execute writes after a gateway `HTTP 504` timeout. Q4 2026 deployments at ByteDance (`Pacta` contract-guided data agents) and Alibaba Cloud (`DMS` governing `12,000+` database agents) confirm that the operational moat lives in **compiled domain contracts**: out-of-band AST/DSL blast-radius validators, explicit middleware auth enforcement on exported MCP routes, entity-keyed write-ahead idempotency keys, and deterministic post-write readbacks outside the LLM token stream.
3. **Low-latency domain representations and `<2%` ACL-safe retrieval:** Two multi-tenant security blockers routinely stall enterprise deals for nine months:
   - *Cross-role KV and semantic cache leakage:* Every cache key, memory entry, and subagent handoff must bind cryptographically to `SHA256(ACL_user intersect ACL_agent)`.
   - *High-selectivity HNSW graph disconnection:* In a `20M`-document enterprise index where a contractor holds read access to `0.4%` of chunks, global Top-50 post-filtering returns near-zero surviving chunks (`2%` recall), while flat unpartitioned HNSW pre-filtering severs navigable small-world edges (`37%` Top-10 recall at `8x` P99 latency). Production systems compute Roaring-Bitmap authorized cardinality in `<0.1 ms` and switch dynamically from filtered HNSW to exact SIMD bitmap scan whenever selectivity drops below `2%` (`>95%` Top-10 recall down to `0.1%`).

## The 5-Stage Progressive ROI Ladder and Negative Crossovers

Before walking through all 20 checks, sequence remediation in strict **return-on-engineering-hour order**:

1. **Stage 1 (Zero-Infra Hygiene):** Lock static Byte-0 prefixes (`r_cache >= 80%`, cleanly above the `21.74%` write-penalty cliff), prune mounted MCP schemas to top-`5` per turn (`N_pre <= 2,500` tokens), isolate verbose tool logs inside `K = 1` ephemeral subagents (`<300`-token structured summaries), and switch sticky prefix routing to load-aware queue shedding so P99 TTFT stays `<= 1.5s` under `<= 10s` tool rebounds.
2. **Stage 2 (Wire-Level Governance):** Wrap `100%` of `readOnlyHint=false` write tools in out-of-band AST/WAL idempotency proxies, enforce explicit middleware auth on every exported MCP route, salt KV/semantic caches with `SHA256(ACL)`, and switch HNSW to Roaring-Bitmap exact scan below `2%` selectivity.
3. **Stage 3 (Locked Trace-First Evals):** Pin a read-only eval harness (`SHA-256` immutable split), Open->Axial code `30-100` raw production traces into `4-7` failure modes, calibrate `30-50` binary Critique Shadowing anchors (`20/40/40` split), and gate releases on `Test TPR/TNR >= 85%` with Rogan-Gladen prevalence adjustment, pairwise human-vs-judge agreement (`kappa >= 0.70`), and post-call threshold recalibration (`ReCal-Route`, `arXiv:2612.49041`).
4. **Stage 4 (Compact Complexity Router - Volume-Gated):** Deploy a self-hosted `<15 ms` `1.5B-4B` router strictly above `1.5M-3.0M` calls/month where a `~$1,500/month` `2x L4` HA pair beats cached serverless flash APIs.
5. **Stage 5 (Human Edit-Diff Post-Training - Eval-Gated):** Harvest `<5s` human artifact edit diffs into `SFT / DPO` or step-verified `RLVR` strictly after missing-context retrieval errors drop below `30%` and `N >= 500` debiased traces prove a genuine behavior gap.

### When NOT to Deploy Self-Hosted Routers, Prompt Caching, Sticky Pinning, or RLVR

<div tabindex="0" role="region" aria-labelledby="vc-moat-crossover-caption" class="table-wrapper tex2jax_ignore">
  <table>
    <caption id="vc-moat-crossover-caption" class="visually-hidden">Negative crossover decision matrix for self-hosted SLM routers, paid prompt caching, sticky KV replica pinning, and weight post-training</caption>
    <thead>
      <tr>
        <th scope="col">Architectural lever</th>
        <th scope="col">Minimum break-even regime</th>
        <th scope="col">When NOT to use (negative-ROI regime)</th>
        <th scope="col">Simpler winning alternative</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row">Self-hosted <code>1.5B-4B</code> SLM GPU router (<code>2x L4</code> HA ~ $1,500/mo)</th>
        <td>&gt;= 1.5M - 3.0M routed calls/month (&lt;$0.0005/call) with calibrated abstain gate</td>
        <td>&lt;500K calls/month or spiky &lt;30% duty-cycle B2B traffic (idle HA GPUs + SRE overhead exceed API savings)</td>
        <td>Byte-0 prefix-cached serverless flash/mini tier + deterministic lexical/regex fast-paths</td>
      </tr>
      <tr>
        <th scope="row">Prompt caching with write fees (<code>0.10x</code> read / <code>1.25x</code> write)</th>
        <td>Static Byte-0 system + tool prefix achieving <code>r_cache &gt;= 21.8%</code> (&gt;= 80% target)</td>
        <td>Dynamic Byte-0 timestamps, un-bucketed RBAC headers, or &gt;5-min TTL gaps (<code>r_cache &lt; 21.74%</code>)</td>
        <td>Move volatile tokens to prompt tail first; disable paid cache writes on one-shot batch jobs</td>
      </tr>
      <tr>
        <th scope="row">Sticky KV-prefix replica pinning (<code>r_cache &gt;= 90%</code>)</th>
        <td>Pruned prefix <code>N_pre &lt;= 2,500</code> tokens with load-aware queue shedding</td>
        <td>Unpruned &gt;15K-80K MCP schemas under &lt;= 10s tool rebounds (95% cache hit still stalls 19.58s in hot-replica queues)</td>
        <td>Lazy top-5 MCP tool discovery + &lt;15 ms compact model offload for routine sub-calls</td>
      </tr>
      <tr>
        <th scope="row"><code>SFT / DPO / RLVR</code> weight post-training</th>
        <td><code>N &gt;= 500</code> debiased traces (<code>TPR/TNR &gt;= 85%</code>) proving a Behavior Gap + &lt;5s edit-diff UI</td>
        <td>&gt;= 70% of failures stem from missing/stale RAG context (Information Gap) or terminal-only <code>RLVR</code> over 15K-token loops</td>
        <td>Fix hybrid <code>BM25 + dense</code> recall, &lt;2% ACL bitmap scan, and <code>K = 1</code> subagent isolation first</td>
      </tr>
    </tbody>
  </table>
</div>

## Zero-PII 15-Second MCP Manifest Self-Audit (`mcp_margin_audit.py`)

Before touching any prompt log or PII, pipe any MCP `tools/list` JSON manifest (`npx @modelcontextprotocol/inspector --cli <server> --method tools/list > tools.json`) into this local checker (`uv run --with tiktoken python mcp_margin_audit.py tools.json`) or drop `tools.json` directly into the zero-egress [GPU Roofline and Seat-Margin Calculator](/labs/gpu-roofline-margin-calculator/?preset=post-mcp-40-seat):

```python
import hashlib, json, sys

try:
    import tiktoken
    enc = tiktoken.get_encoding("o200k_base")
    count_toks = lambda s: len(enc.encode(s))
except Exception:
    # Calibrated JSON-schema density fallback (~2.5 UTF-8 bytes/tok vs naive chars/4)
    count_toks = lambda s: max(1, round(len(s.encode("utf-8")) / 2.5))

raw = json.load(open(sys.argv[1]))
tools = raw.get("tools", raw if isinstance(raw, list) else [])
payload = json.dumps(tools, separators=(",", ":"), ensure_ascii=False)
n_pre = count_toks(payload)
missing_ro = sum(1 for t in tools if not (t.get("annotations") or {}).get("readOnlyHint"))
fp = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

# Reconciled baseline ($1.25/$10, S=6, N_obs=4000, r=0.25, p^6=0.65) vs Sonnet ($3/$15, 0.10x/1.25x, r=0.15)
base_c = ((6 * n_pre * 0.775 + 15000 + 60000) * 1.25e-6 + 15000 * 10e-6) / 0.65
sonnet_c = ((6 * n_pre * 1.0775 + 15000 + 60000) * 3.0e-6 + 15000 * 15e-6) / 0.65
print(f"Manifest SHA256: {fp} | Tools: {len(tools)} | Upfront tokens: {n_pre:,} | Missing readOnlyHint: {missing_ro}")
print(f"Est. 6-step unrouted COGS/task -> $1.25/$10 tier: ${base_c:.2f} (${300*base_c:.0f}/mo @ 15/day) | $3/$15 write-trap: ${sonnet_c:.2f}")
print(f"Sticky-KV queue risk: {'HIGH (>15K schema pinning)' if n_pre > 15000 else 'MODERATE' if n_pre > 2500 else 'LOW (<=2.5K pruned)'}")
```

## The 20-Point Production AI Architecture Scorecard

Use the four-pillar checklist below during architecture reviews, board prep, or portfolio technical audits. Landing in the middle column on five or more checks predicts a 6-to-9 month security or gross-margin rebuild before enterprise scale.

### Pillar A: Unit Economics, Schema Tax and Serving Physics

<div tabindex="0" role="region" aria-labelledby="pillar-a-scorecard-caption" class="table-wrapper tex2jax_ignore">
  <table>
    <caption id="pillar-a-scorecard-caption" class="visually-hidden">Pillar A production scorecard checks 1 through 5 covering unit economics, schema tax, and serving physics</caption>
    <thead>
      <tr>
        <th scope="col">Check</th>
        <th scope="col">Fragile demo / margin trap</th>
        <th scope="col">Production architecture above the MCP Line</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row">1. Unit metric accounting</th>
        <td>Tracks cost per 1K tokens or monthly API bill only.</td>
        <td>Tracks fully loaded <code>C_blended</code> per verified user outcome (including retries, subagents, and P95 skew).</td>
      </tr>
      <tr>
        <th scope="row">2. Power-user tail exposure</th>
        <td>Flat-rate unlimited seat pricing over unconstrained reasoning loops.</td>
        <td>Top-5% usage cohort gross profit modeled explicitly with step budgets (<code>S &lt;= 4</code>) and outcome metering where uncapped.</td>
      </tr>
      <tr>
        <th scope="row">3. Query-complexity routing</th>
        <td>Sends 100% of traffic (including routine lookups) to a frontier model.</td>
        <td>Post-trained <code>1.5B-4B</code> complexity router (&lt;15 ms) deflects 75-85% of routine intents above 1.5M calls/mo (&gt;90% cost cut).</td>
      </tr>
      <tr>
        <th scope="row">4. Prefix and KV-cache topology</th>
        <td>Injects dynamic timestamps or user state above static tool schemas (<code>r_cache &lt; 21.74%</code> write trap).</td>
        <td>Immutable byte-exact Byte-0 prefix -&gt; append-only tail achieving <code>r_cache &gt;= 80%</code> with load-aware queue shedding.</td>
      </tr>
      <tr>
        <th scope="row">5. Tool-schema and log bloat</th>
        <td>Mounts 40-50+ verbose MCP schemas (18K-80K upfront tokens) and appends 4K-tok raw logs inline.</td>
        <td>Lazy top-5 MCP discovery (<code>N_pre &lt;= 2,500</code> tokens) + <code>K = 1</code> ephemeral subagent summaries (&lt;300 tokens/hop).</td>
      </tr>
    </tbody>
  </table>
</div>

### Pillar B: Post-MCP Defensibility and Data Flywheels

<div tabindex="0" role="region" aria-labelledby="pillar-b-scorecard-caption" class="table-wrapper tex2jax_ignore">
  <table>
    <caption id="pillar-b-scorecard-caption" class="visually-hidden">Pillar B production scorecard checks 6 through 10 covering post-MCP defensibility and data flywheels</caption>
    <thead>
      <tr>
        <th scope="col">Check</th>
        <th scope="col">Fragile demo / margin trap</th>
        <th scope="col">Production architecture above the MCP Line</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row">6. Post-MCP workflow moat</th>
        <td>Primary pitch is connecting to Jira, Slack, Salesforce, and Snowflake.</td>
        <td>Owns domain state machine, execution contracts, or proprietary representation layer independent of MCP plumbing.</td>
      </tr>
      <tr>
        <th scope="row">7. Proprietary data flywheel</th>
        <td>Collects passive chat logs or sparse thumbs-up/down clicks (&lt;1% signal) or runs blind terminal <code>RLVR</code> on 15K-tok loops.</td>
        <td>Captures &lt;5s human artifact edit diffs into automated <code>SFT / DPO</code> and step-verified <code>RLVR / GRPO</code> loops (&gt;15% blind lift).</td>
      </tr>
      <tr>
        <th scope="row">8. Model-swap resilience</th>
        <td>Hard-coded prompts tuned to quirks of a single model checkpoint.</td>
        <td>Model-agnostic eval harness and modular router enabling backbone upgrades in &lt;48 hours with regression diffs.</td>
      </tr>
      <tr>
        <th scope="row">9. Fault and timeout safety</th>
        <td>Retries failed tool calls blindly, omits <code>readOnlyHint</code> annotations, or trusts LLM prose claims of success.</td>
        <td>100% <code>readOnlyHint</code> tagging, entity-keyed WAL idempotency keys on writes, and post-write readbacks tested under <code>429</code>/<code>504</code>.</td>
      </tr>
      <tr>
        <th scope="row">10. Incumbent bundling defense</th>
        <td>Thin copilot sidebar inside an incumbent UI with zero independent data gravity.</td>
        <td>Cross-system execution contracts or specialized domain representation/latency SLA incumbents cannot bundle free.</td>
      </tr>
    </tbody>
  </table>
</div>

### Pillar C: Multi-Tenant Security, Governance and Tail Latency

<div tabindex="0" role="region" aria-labelledby="pillar-c-scorecard-caption" class="table-wrapper tex2jax_ignore">
  <table>
    <caption id="pillar-c-scorecard-caption" class="visually-hidden">Pillar C production scorecard checks 11 through 15 covering multi-tenant security, governance, and tail latency</caption>
    <thead>
      <tr>
        <th scope="col">Check</th>
        <th scope="col">Fragile demo / margin trap</th>
        <th scope="col">Production architecture above the MCP Line</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row">11. Guardrail enforcement</th>
        <td>Relies on system-prompt instructions ("Never expose PII or run DELETE") or unauthenticated auto-wrapped MCP routes.</td>
        <td>Deterministic out-of-band proxy enforcing middleware route auth, AST/DSL blast-radius caps, and PII tokenization.</td>
      </tr>
      <tr>
        <th scope="row">12. RBAC/ABAC retrieval</th>
        <td>Post-filters Top-K vector hits or assumes flat workspace read access.</td>
        <td>Authorization-first retrieval switching from HNSW to Roaring-Bitmap exact SIMD scan below 2% selectivity + <code>SHA256(ACL)</code> caches.</td>
      </tr>
      <tr>
        <th scope="row">13. Tail latency under load</th>
        <td>Reports single-user P50 latency ("1.4s in our demo") or pins &gt;15K-token sticky KV sessions (19.6s queue stalls).</td>
        <td>Benchmarks P95/P99 TTFT under concurrent skewed prompts and &lt;= 10s tool rebounds with chunked prefill and load-aware routing.</td>
      </tr>
      <tr>
        <th scope="row">14. Context memory economics</th>
        <td>Appends full 128K raw conversation or log history on every turn.</td>
        <td>Tiered working-set plus structured entity memory keeping active prompts under 2K-4K tokens.</td>
      </tr>
      <tr>
        <th scope="row">15. Gross-margin glidepath</th>
        <td>Assumes next year's API price cuts will fix a 45% gross margin.</td>
        <td>Concrete architectural bill-of-materials proving 75%+ gross margin at 10x volume under today's pricing.</td>
      </tr>
    </tbody>
  </table>
</div>

### Pillar D: Evaluation Hygiene and Drift Resilience

<div tabindex="0" role="region" aria-labelledby="pillar-d-scorecard-caption" class="table-wrapper tex2jax_ignore">
  <table>
    <caption id="pillar-d-scorecard-caption" class="visually-hidden">Pillar D production scorecard checks 16 through 20 covering evaluation hygiene and drift resilience</caption>
    <thead>
      <tr>
        <th scope="col">Check</th>
        <th scope="col">Fragile demo / margin trap</th>
        <th scope="col">Production architecture above the MCP Line</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row">16. Offline evaluation splits</th>
        <td>Random train/test splits leaking future entities or popularity priors.</td>
        <td>Strict point-in-time causal replay (<code>SHA-256</code> read-only harness lock) reporting Day-0 cold-start, torso, and head cohorts separately.</td>
      </tr>
      <tr>
        <th scope="row">17. LLM-as-a-judge calibration</th>
        <td>Single-pass 1-5 star judge scores or pooled Fleiss' kappa (invariant under divergence, <code>arXiv:2612.50085</code>).</td>
        <td>30-100 trace Open-&gt;Axial coding + 30-50 binary Critique Shadowing anchors (<code>TPR/TNR &gt;= 85%</code>), Rogan-Gladen prevalence fix and <code>ReCal-Route</code> threshold calibration.</td>
      </tr>
      <tr>
        <th scope="row">18. Trajectory vs. outcome evals</th>
        <td>Grades agents strictly on final answer match in clean mock sandboxes.</td>
        <td>Audits intermediate trajectory efficiency: redundant calls, unauthorized reads, token bloat, and fault recovery.</td>
      </tr>
      <tr>
        <th scope="row">19. Cold-start and drift handling</th>
        <td>Static embeddings or codebooks rebuilt manually once a quarter.</td>
        <td>Automated Day-0 content cold-start path plus monitored embedding/codebook drift and zero-spike index refresh.</td>
      </tr>
      <tr>
        <th scope="row">20. Fine-tuning ROI discipline</th>
        <td>Spent $100K fine-tuning weights before building a 500-query eval suite.</td>
        <td>Exhausted retrieval, routing, and context hygiene first; fine-tunes compact weights only where <code>N &gt;= 500</code> evals prove a behavior gap.</td>
      </tr>
    </tbody>
  </table>
</div>

## Conclusion

The first wave of generative AI rewarded speed of wrapping; the 2027 wave rewards systems physics, wire-level governance, and margin discipline. Audit realized token math under retries and sticky-queue rebounds, strip away commoditized MCP plumbing, and verify whether daily human edits make the underlying system measurably harder to displace each quarter.

Stress-test seat pricing or drop a zero-PII MCP `tools/list` JSON manifest locally in the [GPU Roofline and Seat-Margin Calculator](/labs/gpu-roofline-margin-calculator/?preset=post-mcp-40-seat), or explore the multi-tenant `<2%` selectivity switch in the [ACL-Filtered HNSW and KV Prefix-Cache Lab](/labs/acl-rag-hnsw-explorer/). Through **Afterdays**, I partner with engineering teams and venture portfolio platforms on post-investment AI architecture bootcamps (`2`-half-day virtual Engineer+PM intensives) and zero-PII fixed-scope Principal Architecture Diagnostics - [explore ways to work together](/collaborate/?ref=vc-moat-audit).
