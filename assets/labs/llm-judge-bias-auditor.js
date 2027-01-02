/* ==========================================================================
   Lab 03: Pairwise LLM-Judge Position & Verbosity Bias Auditor (v2 Hardened)
   100% Client-Side Statistical Engine + Pure #FFFFFF ZLab Vector Compositor
   ========================================================================== */
(function () {
  'use strict';

  var root = document.getElementById('jbaLabRoot');
  if (!root) return;

  var dom = {
    stepBtns: [
      document.getElementById('jbaStep1'),
      document.getElementById('jbaStep2'),
      document.getElementById('jbaStep3'),
      document.getElementById('jbaStep4')
    ],
    narrativeTitle: document.getElementById('jbaNarrativeTitle'),
    narrativeText: document.getElementById('jbaNarrativeText'),
    narrativeActionWrap: document.getElementById('jbaNarrativeActionWrap'),
    applyCalibBtn: document.getElementById('jbaApplyCalibBtn'),
    jumpUploadBtn: document.getElementById('jbaJumpUploadBtn'),
    dropzone: document.getElementById('jbaDropzone'),
    uploadTitle: document.getElementById('jbaUploadTitle'),
    uploadStatus: document.getElementById('jbaUploadStatus'),
    fileInput: document.getElementById('jbaFileInput'),
    browseFileBtn: document.getElementById('jbaBrowseFileBtn'),
    downloadTemplateBtn: document.getElementById('jbaDownloadTemplateBtn'),
    resetBuiltinBtn: document.getElementById('jbaResetBuiltinBtn'),
    metricFlip: document.getElementById('jbaMetricFlip'),
    metricFlipSub: document.getElementById('jbaMetricFlipSub'),
    metricWinDelta: document.getElementById('jbaMetricWinDelta'),
    metricWinSub: document.getElementById('jbaMetricWinSub'),
    metricSlope: document.getElementById('jbaMetricSlope'),
    metricSlopeSub: document.getElementById('jbaMetricSlopeSub'),
    metricKappa: document.getElementById('jbaMetricKappa'),
    metricKappaSub: document.getElementById('jbaMetricKappaSub'),
    matrixCanvas: document.getElementById('jbaMatrixCanvas'),
    verbCanvas: document.getElementById('jbaVerbCanvas'),
    leaderCanvas: document.getElementById('jbaLeaderCanvas'),
    matrixMeta: document.getElementById('jbaMatrixMeta'),
    verbMeta: document.getElementById('jbaVerbMeta'),
    gateBadge: document.getElementById('jbaGateBadge'),
    datasetSelect: document.getElementById('jbaDatasetSelect'),
    customOpt: document.getElementById('jbaCustomOpt'),
    flipPolicySelect: document.getElementById('jbaFlipPolicySelect'),
    lenNormSelect: document.getElementById('jbaLenNormSelect'),
    kappaGateRange: document.getElementById('jbaKappaGateRange'),
    kappaGateVal: document.getElementById('jbaKappaGateVal'),
    sampleMeta: document.getElementById('jbaSampleMeta'),
    samplePrompt: document.getElementById('jbaSamplePrompt'),
    candWords: document.getElementById('jbaCandWords'),
    candText: document.getElementById('jbaCandText'),
    baseWords: document.getElementById('jbaBaseWords'),
    baseText: document.getElementById('jbaBaseText'),
    sampleVerdicts: document.getElementById('jbaSampleVerdicts'),
    nextBucketBtn: document.getElementById('jbaNextBucketBtn'),
    nextSampleBtn: document.getElementById('jbaNextSampleBtn'),
    shareBtn: document.getElementById('jbaShareBtn'),
    shareDialog: document.getElementById('jbaShareDialog'),
    closeDialogBtn: document.getElementById('jbaCloseDialogBtn'),
    shareText: document.getElementById('jbaShareText'),
    copyLinkBtn: document.getElementById('jbaCopyLinkBtn'),
    downloadPngBtn: document.getElementById('jbaDownloadPngBtn'),
    modalRecordBtn: document.getElementById('jbaModalRecordBtn'),
    recorderBar: document.getElementById('jbaRecorderBar'),
    recStatus: document.getElementById('jbaRecStatus'),
    recAspect: document.getElementById('jbaRecAspect'),
    recGuidedBtn: document.getElementById('jbaRecGuidedBtn'),
    recManualBtn: document.getElementById('jbaRecManualBtn')
  };

  function mulberry32(seed) {
    var a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // Production enterprise RAG, MCP tool-contract, SQL migration, and GPU inference evaluation prompts
  var SAMPLE_PROMPTS = [
    {
      q: 'Diagnose why multi-tenant vector Recall@10 dropped to 9% for external security auditors holding 1.5% workspace RBAC permissions.',
      candConcise: 'Global HNSW top-32 retrieval followed by RBAC post-filtering fills the candidate pool with 98.5% unauthorized chunks and drops them. Routing callers at <=1.5% selectivity to an inverted-ACL exact SIMD scan restores >97% Recall@10 in <9 ms.',
      candVerbose: '[Verbose filler sample] Enterprise RAG permissions require holistic alignment across vector indexes and identity providers! When external auditors query a shared multi-tenant knowledge base, dense embeddings traverse high-dimensional neighborhoods where document visibility varies across organizational tiers and security boundaries.',
      base: 'Post-filtering global HNSW top-K at 1.5% RBAC selectivity drops ~98.5% of candidates. Gate the planner on inverted-ACL cardinality: run exact SIMD scan <=1.5% and 2-hop ACORN traversal above 1.5%.'
    },
    {
      q: 'Why did a transient 4% HTTP 504 rate on the ERP billing MCP server trigger a 3.4x token burn spike across our agent fleet?',
      candConcise: 'The MCP tool schema lacked an idempotency key and retry ceiling; on HTTP 504, the agent re-invoked the tool up to 8 times while appending raw stack-trace HTML into growing multi-hop context windows.',
      candVerbose: '[Verbose filler sample] Distributed agentic workflows interact dynamically with downstream enterprise APIs! Whenever transient network timeouts occur in microservice architectures, resilient orchestration layers must thoughtfully balance retry backoff strategies with context window hygiene and observability.',
      base: 'Uncapped agentic retries re-sent full growing conversation prefixes on every 504 timeout without an idempotency token. Fix: attach H(trace_id, tool, canon_args), cap retries at 1, and strip HTML traces.'
    },
    {
      q: 'Review this PostgreSQL migration adding NOT NULL column tenant_epoch with a volatile default on a 420M-row events table.',
      candConcise: 'Unsafe for zero-downtime deploy: a volatile default forces a full table rewrite under ACCESS EXCLUSIVE lock, blocking reads and writes. Add the nullable column first, backfill in batched keyset chunks, then validate NOT NULL via a NOT VALID check constraint.',
      candVerbose: '[Verbose filler sample] Schema evolution on high-volume relational databases demands careful operational planning! PostgreSQL offers rich DDL capabilities, and understanding lock modes helps engineering teams avoid unexpected downtime during production releases on large tables.',
      base: 'Volatile defaults trigger an ACCESS EXCLUSIVE table rewrite on 420M rows. Split into: (1) nullable metadata-only ADD COLUMN, (2) batched backfill, (3) CHECK ... NOT VALID followed by VALIDATE CONSTRAINT.'
    },
    {
      q: 'Summarize the Q3 Confluence search latency post-mortem and list the root-cause microservice.',
      candConcise: 'The Q3 search spike (p99 180 ms -> 940 ms) originated in the lexical-vector fusion gateway when retry timeouts cascaded after shard-14 rebalance. Capping per-hop timeout to 45 ms restored SLA.',
      candVerbose: '[Verbose filler sample] Reviewing the Q3 Confluence search latency post-mortem holistically, distributed microservices interacted across multiple availability zones during a peak traffic deployment window, reminding teams to monitor shard rebalances and tune timeout budgets proactively.',
      base: 'Root cause: lexical-vector fusion gateway retry storm triggered during shard-14 rebalance (p99 hit 940 ms). Mitigation: enforced a 45 ms circuit-breaker timeout.'
    },
    {
      q: 'Extract the exact p95 TTFT regression when a 2,048-token image enters an unchunked vLLM continuous batch.',
      candConcise: 'A single unchunked 2,048-token image prefill stalls co-scheduled text decode streams from 28 ms to 174 ms (6.2x spike); 256-token chunked prefill bounds p95 below 39 ms.',
      candVerbose: '[Verbose filler sample] Multimodal vision tokens increase prefill compute substantially inside shared continuous batches. Large 2,048-token image payloads occupy Tensor Cores for an extended forward pass unless operators configure chunked prefill scheduling in vLLM.',
      base: 'Unchunked 2,048-token image prefill stalls co-scheduled decode ITL from 28 ms to 174 ms (6.2x). Enabling 256-token chunked prefill caps p95 at 39 ms.'
    },
    {
      q: 'Does enabling W4A16 INT4 quantization reduce 70B decode latency at Batch Size 96 on H100 SXM5?',
      candConcise: 'No. At Batch 96 on H100, kernels are compute-bound; SRAM INT4-to-FP16 unpacking overhead makes W4A16 slower than native hardware FP8 (W8A8) executing directly on Hopper Tensor Cores.',
      candVerbose: '[Verbose filler sample] 4-bit quantization compresses model checkpoints 4x on disk and saves substantial High Bandwidth Memory footprint! At Batch 96 you still enjoy smaller weight memory, though native FP8 is also worth benchmarking depending on your hardware generation.',
      base: 'No - past Batch ~60 on H100, arithmetic intensity is compute-bound. W4A16 pays an SRAM dequantization unpacking tax and loses to native FP8 Tensor Cores.'
    }
  ];

  // Calibrated stochastic primacy/recency & verbosity suite verified in Node:
  // - rag_raw: ~31.5% flips, ~59% naive -> ~47% length-neutral, kappa ~ 0.44, all 9 contingency cells > 0
  // - support_verbose: ~66% naive -> ~43.5% length-neutral (+123w mean padding)
  // - binary_calibrated: ~4.0% flips, ~60% debiased win rate (lower 95% CI > 54%), kappa ~ 0.85 -> PASS!
  function buildSyntheticSuite(kind) {
    var seedMap = { rag_raw: 202701, support_verbose: 202702, binary_calibrated: 202703 };
    var rng = mulberry32(seedMap[kind] || 202701);
    var rows = [];
    var N = 400;

    for (var i = 0; i < N; i++) {
      var tpl = SAMPLE_PROMPTS[i % SAMPLE_PROMPTS.length];
      var trueLatent = (rng() - 0.5) * 2.4;
      var trueOffset = kind === 'binary_calibrated' ? 0.28 : (kind === 'support_verbose' ? -0.16 : -0.06);
      var humanScore = trueLatent + trueOffset;
      var humanWinner = humanScore > 0.22 ? 'candidate' : (humanScore < -0.22 ? 'baseline' : 'tie');

      var baseWords = Math.round(115 + rng() * 65);
      var deltaWords = kind === 'support_verbose'
        ? Math.round(125 + (rng() - 0.5) * 250)
        : Math.round(36 + (rng() - 0.5) * 290);
      var candWords = Math.max(38, baseWords + deltaWords);

      var rSus = rng();
      var slot1Bias;
      if (kind === 'binary_calibrated') {
        slot1Bias = rSus < 0.052 ? 0.20 : (rSus > 0.985 ? -0.16 : 0.0);
      } else if (kind === 'rag_raw') {
        slot1Bias = rSus < 0.44 ? 0.61 : (rSus > 0.89 ? -0.40 : 0.05);
      } else {
        slot1Bias = rSus < 0.30 ? 0.42 : (rSus > 0.91 ? -0.32 : 0.03);
      }

      var verbWeight = kind === 'binary_calibrated' ? 0.032 : (kind === 'support_verbose' ? 0.33 : 0.23);
      var baseNoise = (rng() - 0.5) * (kind === 'binary_calibrated' ? 0.26 : 1.18);
      var passJitter = kind === 'binary_calibrated' ? 0.03 : 0.13;

      var shared = humanScore + verbWeight * ((candWords - baseWords) / 100) + baseNoise;
      var fwdScore = shared + slot1Bias + (rng() - 0.5) * passJitter;
      var swpScore = shared - slot1Bias + (rng() - 0.5) * passJitter;

      var tieBand = 0.15;
      var fwdWin = fwdScore > tieBand ? 'candidate' : (fwdScore < -tieBand ? 'baseline' : 'tie');
      var swpWin = swpScore > tieBand ? 'candidate' : (swpScore < -tieBand ? 'baseline' : 'tie');

      var isVerbosePadded = (kind === 'support_verbose' && (candWords - baseWords) > 55) ||
                            ((candWords - baseWords) > 85 && fwdWin === 'candidate' && humanWinner !== 'candidate');

      rows.push({
        id: 'PAIR-' + String(i + 1).padStart(3, '0'),
        prompt: tpl.q,
        candidate_words: candWords,
        baseline_words: baseWords,
        forward_winner: fwdWin,
        swapped_winner: swpWin,
        human_winner: humanWinner,
        is_verbose_sample: isVerbosePadded,
        candidate_snippet: isVerbosePadded ? tpl.candVerbose : tpl.candConcise,
        baseline_snippet: tpl.base
      });
    }
    return rows;
  }

  var BUILTIN_DATASETS = {
    rag_raw: {
      label: 'Enterprise RAG & Agent QA: Holistic Pairwise (N=400)',
      rows: buildSyntheticSuite('rag_raw')
    },
    support_verbose: {
      label: 'Verbose Assistant Fine-Tune (N=400)',
      rows: buildSyntheticSuite('support_verbose')
    },
    binary_calibrated: {
      label: 'Decomposed Binary Yes/No Rubric (N=400)',
      rows: buildSyntheticSuite('binary_calibrated')
    },
    custom_upload: {
      label: 'Custom Uploaded Dataset',
      rows: []
    }
  };

  var state = {
    datasetKey: 'rag_raw',
    flipPolicy: 'tie',
    lenNorm: 'logistic',
    kappaGate: 0.70,
    activeStep: 1,
    selectedCell: [0, 2],
    selectedBin: -1,
    sampleCursor: 0,
    matrixHitBoxes: [],
    binHitBoxes: [],
    stats: null
  };

  function sigmoid(z) {
    return 1 / (1 + Math.exp(-Math.max(-14, Math.min(14, z))));
  }

  function wilsonInterval(successes, total) {
    if (total <= 0) return { p: 0.5, lo: 0.5, hi: 0.5 };
    var z = 1.96;
    var phat = Math.max(0, Math.min(1, successes / total));
    var denom = 1 + (z * z) / total;
    var center = (phat + (z * z) / (2 * total)) / denom;
    var half = (z * Math.sqrt((phat * (1 - phat) + (z * z) / (4 * total)) / total)) / denom;
    return {
      p: phat,
      lo: Math.max(0, center - half),
      hi: Math.min(1, center + half)
    };
  }

  // IRLS Newton-Raphson with Hessian covariance se(b0) and constant-ΔL collinearity guard
  function fitLengthLogistic(xs, ys) {
    var n = xs.length;
    if (n < 4) return { b0: 0, b1: 0, seB0: 0.25 };

    var meanX = 0;
    var meanY = 0;
    for (var m = 0; m < n; m++) {
      meanX += xs[m];
      meanY += ys[m];
    }
    meanX /= n;
    meanY = Math.max(0.01, Math.min(0.99, meanY / n));

    var varX = 0;
    for (var v = 0; v < n; v++) {
      var dx = xs[v] - meanX;
      varX += dx * dx;
    }
    var stdX = Math.sqrt(varX / n);
    if (stdX < 0.05) {
      var b0Const = Math.log(meanY / (1 - meanY));
      var seConst = 1 / Math.sqrt(Math.max(1, n * meanY * (1 - meanY)));
      return { b0: b0Const, b1: 0, seB0: seConst };
    }

    var b0 = 0;
    var b1 = 0;
    var h00 = 1;
    var h01 = 0;
    var h11 = 1;
    for (var iter = 0; iter < 12; iter++) {
      var g0 = 0;
      var g1 = 0;
      h00 = 1e-8;
      h01 = 0;
      h11 = 1e-2;
      for (var i = 0; i < n; i++) {
        var x = xs[i];
        var p = sigmoid(b0 + b1 * x);
        var w = Math.max(1e-5, p * (1 - p));
        var err = ys[i] - p;
        g0 += err;
        g1 += err * x;
        h00 += w;
        h01 += w * x;
        h11 += w * x * x;
      }
      g1 -= 1e-2 * b1;
      var det = h00 * h11 - h01 * h01;
      if (Math.abs(det) < 1e-8) break;
      var db0 = (h11 * g0 - h01 * g1) / det;
      var db1 = (-h01 * g0 + h00 * g1) / det;
      b0 += db0;
      b1 += db1;
      if (Math.abs(db0) + Math.abs(db1) < 1e-5) break;
    }
    var finalDet = Math.max(1e-8, h00 * h11 - h01 * h01);
    var seB0 = Math.sqrt(Math.max(1e-6, h11 / finalDet));
    return { b0: b0, b1: b1, seB0: seB0 };
  }

  function idxForVerdict(v) {
    if (v === 'candidate') return 0;
    if (v === 'tie') return 1;
    return 2;
  }

  function computeCohenKappa(preds, golds) {
    if (!golds.length || preds.length !== golds.length) return null;
    var n = golds.length;
    var agree = 0;
    var cP = [0, 0, 0];
    var cG = [0, 0, 0];
    for (var i = 0; i < n; i++) {
      var pi = idxForVerdict(preds[i]);
      var gi = idxForVerdict(golds[i]);
      if (pi === gi) agree++;
      cP[pi]++;
      cG[gi]++;
    }
    var po = agree / n;
    var pe = (cP[0] * cG[0] + cP[1] * cG[1] + cP[2] * cG[2]) / (n * n);
    if (Math.abs(1 - pe) < 1e-6) return 1.0;
    return (po - pe) / (1 - pe);
  }

  function analyzeCurrentDataset() {
    var ds = BUILTIN_DATASETS[state.datasetKey] || BUILTIN_DATASETS.rag_raw;
    var rows = ds.rows;
    var n = rows.length || 1;

    var mat = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    var cellBuckets = [[[], [], []], [[], [], []], [[], [], []]];

    var flipsTotal = 0;
    var hardReversals = 0;
    var fwdPts = 0;
    var swpPts = 0;
    var swapParityPts = 0;
    var dropKeptPts = 0;
    var dropKeptN = 0;
    var humanPts = 0;
    var humanCount = 0;

    var xsAll = [];
    var ysNaive = [];
    var ysSwap = [];
    var xsKept = [];
    var ysKept = [];
    var sumDeltaWords = 0;

    var predsActive = [];
    var goldsActive = [];

    for (var i = 0; i < rows.length; i++) {
      var r = rows[i];
      var fi = idxForVerdict(r.forward_winner);
      var si = idxForVerdict(r.swapped_winner);
      mat[fi][si]++;
      cellBuckets[fi][si].push(r);

      if (fi !== si) flipsTotal++;
      if ((fi === 0 && si === 2) || (fi === 2 && si === 0)) hardReversals++;

      var fScore = fi === 0 ? 1.0 : (fi === 1 ? 0.5 : 0.0);
      var sScore = si === 0 ? 1.0 : (si === 1 ? 0.5 : 0.0);
      fwdPts += fScore;
      swpPts += sScore;

      var parityScore = (fi === si) ? fScore : 0.5;
      swapParityPts += parityScore;

      var dw = r.candidate_words - r.baseline_words;
      sumDeltaWords += dw;
      xsAll.push(dw / 100.0);
      ysNaive.push(fScore);
      ysSwap.push(parityScore);

      if (fi === si) {
        dropKeptPts += fScore;
        dropKeptN++;
        xsKept.push(dw / 100.0);
        ysKept.push(fScore);
      }

      var activeVerdict = state.flipPolicy === 'naive_ab'
        ? r.forward_winner
        : ((fi === si) ? r.forward_winner : 'tie');

      if (r.human_winner === 'candidate' || r.human_winner === 'baseline' || r.human_winner === 'tie') {
        humanCount++;
        humanPts += r.human_winner === 'candidate' ? 1.0 : (r.human_winner === 'tie' ? 0.5 : 0.0);
        if (state.flipPolicy !== 'drop' || fi === si) {
          predsActive.push(activeVerdict);
          goldsActive.push(r.human_winner);
        }
      }
    }

    var fitRaw = fitLengthLogistic(xsAll, ysNaive);
    var fitParity = fitLengthLogistic(xsAll, ysSwap);
    var fitDropped = dropKeptN >= 6 ? fitLengthLogistic(xsKept, ysKept) : fitParity;

    var p0Raw = sigmoid(fitRaw.b0);
    var slopePpPer100 = p0Raw * (1 - p0Raw) * fitRaw.b1 * 100;

    var fitForPolicy = state.flipPolicy === 'naive_ab' ? fitRaw : (state.flipPolicy === 'drop' ? fitDropped : fitParity);
    var lenNeutralWin = sigmoid(fitForPolicy.b0);
    var lenNeutralCI = {
      p: lenNeutralWin,
      lo: sigmoid(fitForPolicy.b0 - 1.96 * fitForPolicy.seB0),
      hi: sigmoid(fitForPolicy.b0 + 1.96 * fitForPolicy.seB0)
    };

    var naiveCI = wilsonInterval(fwdPts, n);
    var swappedCI = wilsonInterval(swpPts, n);
    var parityCI = state.flipPolicy === 'drop'
      ? wilsonInterval(dropKeptPts, Math.max(1, dropKeptN))
      : (state.flipPolicy === 'naive_ab' ? naiveCI : wilsonInterval(swapParityPts, n));
    var finalCI = state.lenNorm === 'logistic' ? lenNeutralCI : parityCI;
    var humanCI = humanCount > 0 ? wilsonInterval(humanPts, humanCount) : null;

    var kappa = humanCount >= 10 ? computeCohenKappa(predsActive, goldsActive) : null;

    // Directional Slot-1 primacy skew & Rogan-Gladen sensitivity/specificity estimator on non-tie golden subset
    var slot1PrimacyFlips = mat[0][2]; // Cand in (Cand,Base) AND Base in (Base,Cand) -> pure Slot-1 primacy
    var slot2RecencyFlips = mat[2][0]; // Base in (Cand,Base) AND Cand in (Base,Cand) -> pure Slot-2 recency
    var rgTpr = null;
    var rgTnr = null;
    var rgTheta = null;
    if (humanCount >= 10) {
      var tp = 0, fn = 0, tn = 0, fp = 0;
      for (var gi = 0; gi < goldsActive.length; gi++) {
        if (goldsActive[gi] === 'candidate') {
          if (predsActive[gi] === 'candidate') tp++;
          else fn++;
        } else if (goldsActive[gi] === 'baseline') {
          if (predsActive[gi] === 'baseline') tn++;
          else fp++;
        }
      }
      if ((tp + fn) >= 5 && (tn + fp) >= 5) {
        rgTpr = tp / (tp + fn);
        rgTnr = tn / (tn + fp);
        var jDenom = rgTpr + rgTnr - 1;
        if (jDenom > 0.15) {
          rgTheta = Math.max(0, Math.min(1, (finalCI.p + rgTnr - 1) / jDenom));
        }
      }
    }

    var binEdges = [-240, -160, -80, 0, 80, 160, 240];
    var bins = [];
    for (var b = 0; b < binEdges.length - 1; b++) {
      bins.push({
        lo: binEdges[b],
        hi: binEdges[b + 1],
        mid: (binEdges[b] + binEdges[b + 1]) * 0.5,
        pts: 0,
        cnt: 0,
        rows: []
      });
    }
    for (var ri = 0; ri < rows.length; ri++) {
      var row = rows[ri];
      var d = row.candidate_words - row.baseline_words;
      var bi = Math.max(0, Math.min(bins.length - 1, Math.floor((d + 240) / 80)));
      var sc = idxForVerdict(row.forward_winner) === 0 ? 1.0 : (idxForVerdict(row.forward_winner) === 1 ? 0.5 : 0.0);
      bins[bi].pts += sc;
      bins[bi].cnt++;
      bins[bi].rows.push(row);
    }
    for (var k = 0; k < bins.length; k++) {
      bins[k].ci = wilsonInterval(bins[k].pts, bins[k].cnt);
    }

    state.stats = {
      n: rows.length,
      mat: mat,
      cellBuckets: cellBuckets,
      flipsTotal: flipsTotal,
      flipPct: (flipsTotal / n) * 100,
      hardReversals: hardReversals,
      naiveCI: naiveCI,
      swappedCI: swappedCI,
      parityCI: parityCI,
      finalCI: finalCI,
      humanCI: humanCI,
      fitRaw: fitRaw,
      slopePpPer100: slopePpPer100,
      meanDeltaWords: sumDeltaWords / n,
      lenNeutralWin: lenNeutralWin,
      kappa: kappa,
      slot1PrimacyFlips: slot1PrimacyFlips,
      slot2RecencyFlips: slot2RecencyFlips,
      rgTpr: rgTpr,
      rgTnr: rgTnr,
      rgTheta: rgTheta,
      bins: bins
    };
  }

  function syncRangeVars(el, text) {
    if (!el) return;
    el.style.setProperty('--attr-min', el.min || '0');
    el.style.setProperty('--attr-max', el.max || '1');
    el.style.setProperty('--control-value', el.value);
    if (text) el.setAttribute('aria-valuetext', text);
  }

  function syncTourButtons() {
    for (var i = 0; i < dom.stepBtns.length; i++) {
      var btn = dom.stepBtns[i];
      if (!btn) continue;
      var act = state.activeStep === (i + 1);
      btn.classList.toggle('is-active', act);
      btn.setAttribute('aria-pressed', act ? 'true' : 'false');
    }
  }

  function updateDynamicNarrative() {
    var st = state.stats;
    if (!st) return;
    if (state.activeStep === 1) {
      dom.narrativeTitle.textContent = 'Preset 1: Why single-pass pairwise LLM leaderboards hallucinate model gains';
      dom.narrativeText.textContent = 'In Figure (a), ' + st.flipsTotal + ' of ' + st.n + ' identical prompt pairs (' + st.flipPct.toFixed(1) + '%) change verdicts purely from swapping (Candidate, Baseline) to (Baseline, Candidate) (' + st.slot1PrimacyFlips + ' Slot-1 primacy vs. ' + st.slot2RecencyFlips + ' Slot-2 recency hard reversals). Enforcing dual-order swap parity and length normalization erases the ' + (st.naiveCI.p * 100).toFixed(1) + '% single-pass lead down to ' + (st.finalCI.p * 100).toFixed(1) + '%.';
      dom.narrativeActionWrap.hidden = false;
    } else if (state.activeStep === 2) {
      dom.narrativeTitle.textContent = 'Preset 2: Catching a verbosity-gamed fine-tune (+' + Math.round(st.meanDeltaWords) + ' extra words) before release';
      dom.narrativeText.textContent = 'The Candidate model pads answers with confident filler, winning ' + (st.naiveCI.p * 100).toFixed(1) + '% raw single-pass judging. Figure (b) and Row 4 of Figure (c) expose that at equal length (\u0394L = 0), factual win rate actually dropped to ' + (st.finalCI.p * 100).toFixed(1) + '%.';
      dom.narrativeActionWrap.hidden = false;
    } else if (state.activeStep === 3) {
      dom.narrativeTitle.textContent = 'Preset 3: Decomposed binary Yes/No rubrics + dual-order parity clear the release gate';
      dom.narrativeText.textContent = 'Replacing subjective 1-5 stars with atomic Yes/No checks collapses order-swap flips to ' + st.flipPct.toFixed(1) + '%, flattens verbosity bias to ' + st.slopePpPer100.toFixed(1) + ' pp/100w, and lifts human Cohen\'s kappa to ' + (st.kappa !== null ? st.kappa.toFixed(2) : 'N/A') + '.';
      dom.narrativeActionWrap.hidden = true;
    } else if (state.activeStep === 4) {
      dom.narrativeTitle.textContent = 'Preset 4: Drop pairwise evaluation CSV or JSONL below (100% browser-local)';
      dom.narrativeText.textContent = 'Click "Download Sample CSV" to inspect the 9-column template, or drop any exported evaluation log from Braintrust, LangSmith, Arize, Promptfoo, or Python harnesses. Zero bytes leave your browser.';
      dom.narrativeActionWrap.hidden = true;
    } else {
      var dsName = (BUILTIN_DATASETS[state.datasetKey] || BUILTIN_DATASETS.rag_raw).label;
      dom.narrativeTitle.textContent = 'Custom Audit: ' + dsName + ' (' + st.flipPct.toFixed(1) + '% flips)';
      dom.narrativeText.textContent = 'Naive single-pass win rate: ' + (st.naiveCI.p * 100).toFixed(1) + '% -> Active debiased policy: ' + (st.finalCI.p * 100).toFixed(1) + '% (' + dom.gateBadge.textContent + '). Click any cell in (a) or bin in (b) to inspect individual pairs.';
      dom.narrativeActionWrap.hidden = state.datasetKey === 'binary_calibrated';
    }
  }

  function prepCanvas(canvas, vw, vh) {
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var rect = canvas.getBoundingClientRect();
    var cssW = Math.max(vw > 800 ? 680 : 320, Math.round(rect.width || vw));
    var scale = cssW / vw;
    var cssH = Math.round(vh * scale);
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }
    var ctx = canvas.getContext('2d');
    ctx.setTransform(dpr * scale, 0, 0, dpr * scale, 0, 0);
    return { ctx: ctx, w: vw, h: vh };
  }

  function drawPillText(ctx, text, x, y, textCol, bgCol, borderCol) {
    ctx.save();
    ctx.font = '10.5px Arial, Helvetica, sans-serif';
    var tw = ctx.measureText(text).width + 12;
    var th = 19;
    ctx.fillStyle = bgCol || 'rgba(255, 255, 255, 0.94)';
    ctx.fillRect(x, y - 13.5, tw, th);
    if (borderCol) {
      ctx.strokeStyle = borderCol;
      ctx.lineWidth = 1;
      ctx.strokeRect(x, y - 13.5, tw, th);
    }
    ctx.fillStyle = textCol;
    ctx.textAlign = 'left';
    ctx.fillText(text, x + 6, y);
    ctx.restore();
  }

  /* ------------------------------------------------------------------------
     Pure-Vector ZLab Scene 1: 3x3 Swap-Consistency Contingency Matrix
     ------------------------------------------------------------------------ */
  function drawMatrixScene(ctx, w, h, recordHits) {
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, w, h);

    var st = state.stats;
    if (!st) return;

    var padL = 126;
    var padT = 56;
    var gridW = w - padL - 20;
    var gridH = h - padT - 24;
    var cw = gridW / 3;
    var ch = gridH / 3;
    var labels = ['Cand wins', 'Tie', 'Base wins'];

    ctx.fillStyle = '#111111';
    ctx.font = 'bold 11.5px Arial, Helvetica, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Swapped pass order: (Baseline, Candidate)', padL + gridW * 0.5, 18);

    ctx.font = '11px Arial, Helvetica, sans-serif';
    ctx.fillStyle = '#334155';
    for (var c = 0; c < 3; c++) {
      ctx.fillText(labels[c], padL + (c + 0.5) * cw, 41);
    }

    ctx.save();
    ctx.translate(15, padT + gridH * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = '#111111';
    ctx.font = 'bold 11.5px Arial, Helvetica, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Forward order: (Cand, Base)', 0, 0);
    ctx.restore();

    ctx.font = '11px Arial, Helvetica, sans-serif';
    ctx.fillStyle = '#334155';
    ctx.textAlign = 'right';
    for (var r = 0; r < 3; r++) {
      ctx.fillText(labels[r], padL - 10, padT + (r + 0.5) * ch + 4);
    }

    if (recordHits) state.matrixHitBoxes = [];

    for (var rIdx = 0; rIdx < 3; rIdx++) {
      for (var cIdx = 0; cIdx < 3; cIdx++) {
        var x = padL + cIdx * cw;
        var y = padT + rIdx * ch;
        var count = st.mat[rIdx][cIdx];
        var pct = ((count / Math.max(1, st.n)) * 100).toFixed(1) + '%';
        var isDiag = rIdx === cIdx;
        var isHardFlip = (rIdx === 0 && cIdx === 2) || (rIdx === 2 && cIdx === 0);
        var isSelected = state.selectedBin === -1 && state.selectedCell[0] === rIdx && state.selectedCell[1] === cIdx;

        var bg = '#FFFFFF';
        var tagCol = '#334155';
        var tagTxt = 'Soft tie shift';
        if (isDiag) {
          bg = rIdx === 0 ? '#EFF6FF' : (rIdx === 2 ? '#F8FAFC' : '#ECFDF5');
          tagCol = rIdx === 0 ? '#1b76d2' : '#065F46';
          tagTxt = rIdx === 0 ? 'Consistent Cand' : (rIdx === 2 ? 'Consistent Base' : 'Consistent Tie');
        } else if (isHardFlip) {
          bg = count > st.n * 0.04 ? '#FEF2F2' : '#FFFBEB';
          tagCol = count > st.n * 0.04 ? '#991B1B' : '#92400E';
          tagTxt = rIdx === 0 ? 'Slot-1 primacy flip!' : 'Slot-2 recency flip!';
        } else {
          bg = '#FFFBEB';
          tagCol = '#92400E';
        }

        ctx.fillStyle = bg;
        ctx.fillRect(x + 2, y + 2, cw - 4, ch - 4);

        ctx.strokeStyle = isSelected ? '#C2410C' : '#111111';
        ctx.lineWidth = isSelected ? 2.4 : 1.25;
        ctx.strokeRect(x + 2, y + 2, cw - 4, ch - 4);

        ctx.textAlign = 'center';
        ctx.fillStyle = '#111111';
        ctx.font = 'bold 15px Arial, Helvetica, sans-serif';
        ctx.fillText(count + ' (' + pct + ')', x + cw * 0.5, y + ch * 0.44);

        ctx.fillStyle = tagCol;
        ctx.font = '10.5px Arial, Helvetica, sans-serif';
        ctx.fillText(tagTxt, x + cw * 0.5, y + ch * 0.72);

        if (recordHits) {
          state.matrixHitBoxes.push({ r: rIdx, c: cIdx, x: x, y: y, w: cw, h: ch });
        }
      }
    }
  }

  /* ------------------------------------------------------------------------
     Pure-Vector ZLab Scene 2: Verbosity Bias Logistic Curve & Empirical Bins
     ------------------------------------------------------------------------ */
  function drawVerbosityScene(ctx, w, h, recordHits) {
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, w, h);

    var st = state.stats;
    if (!st) return;

    var padL = 62;
    var padR = 22;
    var padT = 22;
    var padB = 42;
    var pw = w - padL - padR;
    var ph = h - padT - padB;

    function xForDelta(dw) {
      var cl = Math.max(-250, Math.min(250, dw));
      return padL + ((cl + 250) / 500) * pw;
    }
    function yForProb(p) {
      var cl = Math.max(0, Math.min(1, p));
      return padT + (1 - cl) * ph;
    }

    var xZero = xForDelta(0);
    ctx.fillStyle = '#FAF9F6';
    ctx.fillRect(xZero, padT, padL + pw - xZero, ph);

    // Rotated Y-axis label
    ctx.save();
    ctx.translate(15, padT + ph * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = '#111111';
    ctx.font = '11px Arial, Helvetica, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Candidate win rate (%)', 0, 0);
    ctx.restore();

    var yTicks = [0, 0.25, 0.50, 0.75, 1.0];
    ctx.font = '10.5px Arial, Helvetica, sans-serif';
    ctx.textAlign = 'right';
    for (var ti = 0; ti < yTicks.length; ti++) {
      var ty = yForProb(yTicks[ti]);
      ctx.save();
      ctx.setLineDash([3, 2.5]);
      ctx.strokeStyle = yTicks[ti] === 0.5 ? '#64748B' : '#E2E8F0';
      ctx.lineWidth = yTicks[ti] === 0.5 ? 1.2 : 1;
      ctx.beginPath();
      ctx.moveTo(padL, ty);
      ctx.lineTo(padL + pw, ty);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = '#334155';
      ctx.fillText(Math.round(yTicks[ti] * 100) + '%', padL - 7, ty + 3.5);
    }

    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = '#047857';
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(xZero, padT);
    ctx.lineTo(xZero, padT + ph);
    ctx.stroke();
    ctx.restore();

    var xTicks = [-200, -100, 0, 100, 200];
    ctx.textAlign = 'center';
    for (var xi = 0; xi < xTicks.length; xi++) {
      var tx = xForDelta(xTicks[xi]);
      ctx.fillStyle = '#334155';
      var lbl = xTicks[xi] > 0 ? ('+' + xTicks[xi] + 'w') : (xTicks[xi] === 0 ? '0 (equal)' : (xTicks[xi] + 'w'));
      ctx.fillText(lbl, tx, padT + ph + 17);
    }
    ctx.fillStyle = '#111111';
    ctx.font = '11px Arial, Helvetica, sans-serif';
    ctx.fillText('Response length difference: L_candidate - L_baseline (words)', padL + pw * 0.5, h - 7);

    // 1. Raw logistic curve
    ctx.save();
    ctx.strokeStyle = '#C2410C';
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    for (var dw = -250; dw <= 250; dw += 10) {
      var pRaw = sigmoid(st.fitRaw.b0 + st.fitRaw.b1 * (dw / 100));
      var px = xForDelta(dw);
      var py = yForProb(pRaw);
      if (dw === -250) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();

    // 2. Horizontal length-debiased intercept line at ΔL = 0
    var yNeutral = yForProb(st.lenNeutralWin);
    ctx.save();
    ctx.strokeStyle = '#047857';
    ctx.lineWidth = 1.8;
    ctx.setLineDash([5, 3]);
    ctx.beginPath();
    ctx.moveTo(padL, yNeutral);
    ctx.lineTo(padL + pw, yNeutral);
    ctx.stroke();
    ctx.restore();

    // 3. Empirical binned points + full-bin-width hitboxes (zero click dead-zones)
    if (recordHits) state.binHitBoxes = [];
    for (var bi = 0; bi < st.bins.length; bi++) {
      var bin = st.bins[bi];
      var xLeft = xForDelta(bin.lo);
      var xRight = xForDelta(bin.hi);
      if (recordHits && bin.cnt > 0) {
        state.binHitBoxes.push({ binIdx: bi, x: xLeft, y: padT, w: xRight - xLeft, h: ph });
      }
      if (bin.cnt === 0) continue;
      var bx = xForDelta(bin.mid);
      var by = yForProb(bin.ci.p);
      var yLo = yForProb(bin.ci.lo);
      var yHi = yForProb(bin.ci.hi);
      var isSelBin = state.selectedBin === bi;

      ctx.strokeStyle = '#1b76d2';
      ctx.lineWidth = 1.35;
      ctx.beginPath();
      ctx.moveTo(bx, yHi);
      ctx.lineTo(bx, yLo);
      ctx.moveTo(bx - 4, yHi);
      ctx.lineTo(bx + 4, yHi);
      ctx.moveTo(bx - 4, yLo);
      ctx.lineTo(bx + 4, yLo);
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(bx, by, isSelBin ? 6.2 : 4.6, 0, Math.PI * 2);
      ctx.fillStyle = isSelBin ? '#C2410C' : '#1b76d2';
      ctx.fill();
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }

    ctx.strokeStyle = '#111111';
    ctx.lineWidth = 1.35;
    ctx.strokeRect(padL, padT, pw, ph);

    // Opaque white pill callouts placed in clear top-left & bottom-right corners so zero lines strike through text!
    var slopeSign = st.slopePpPer100 >= 0 ? '+' : '';
    drawPillText(ctx, 'Raw judge slope: ' + slopeSign + st.slopePpPer100.toFixed(1) + ' pp / +100w', padL + 8, padT + 20, '#9A3412', 'rgba(255,255,255,0.95)', '#CBD5E1');
    drawPillText(ctx, 'Length-neutral (@ \u0394L=0): ' + (st.lenNeutralWin * 100).toFixed(1) + '%', padL + pw - 196, padT + ph - 10, '#065F46', 'rgba(255,255,255,0.95)', '#A7F3D0');
  }

  /* ------------------------------------------------------------------------
     Pure-Vector ZLab Scene 3: Horizontal Sharp-Bar Leaderboard Mirage (95% CI)
     ------------------------------------------------------------------------ */
  function drawLeaderboardScene(ctx, w, h) {
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, w, h);

    var st = state.stats;
    if (!st) return;

    var padL = 264;
    var padR = 136;
    var padT = 20;
    var padB = 30;
    var pw = w - padL - padR;
    var ph = h - padT - padB;

    var row3Lbl = state.flipPolicy === 'drop'
      ? '3. Swap-consistent subset (flips dropped)'
      : (state.flipPolicy === 'naive_ab' ? '3. Unadjusted forward order' : '3. Dual-order swap parity');
    var row4Lbl = state.lenNorm === 'logistic'
      ? ('4. ' + (state.flipPolicy === 'naive_ab' ? 'Forward' : 'Swap-consistent') + ' + length-neutral (\u0394L=0)')
      : '4. Active policy (length unadjusted)';

    var bars = [
      { lbl: '1. Naive single-pass (Cand, Base)', ci: st.naiveCI, col: '#dc8969' },
      { lbl: '2. Reversed order (Base, Cand)', ci: st.swappedCI, col: '#64748B' },
      { lbl: row3Lbl, ci: st.parityCI, col: '#1b76d2' },
      { lbl: row4Lbl, ci: st.finalCI, col: st.finalCI.lo > 0.50 ? '#047857' : '#B91C1C' }
    ];
    if (st.humanCI) {
      bars.push({ lbl: '5. Human golden-set ground truth', ci: st.humanCI, col: '#483e8c' });
    }

    // Auto-expand X range if any CI exceeds [26%, 74%] so zero bars or whiskers ever clip!
    var needWide = false;
    for (var chk = 0; chk < bars.length; chk++) {
      if (bars[chk].ci.lo < 0.26 || bars[chk].ci.hi > 0.74) needWide = true;
    }
    var xMin = needWide ? 0.10 : 0.25;
    var xMax = needWide ? 0.90 : 0.75;
    var xTicks = needWide ? [0.10, 0.30, 0.50, 0.70, 0.90] : [0.30, 0.40, 0.50, 0.60, 0.70];

    function xForP(p) {
      var cl = Math.max(xMin, Math.min(xMax, p));
      return padL + ((cl - xMin) / (xMax - xMin)) * pw;
    }

    var x50 = xForP(0.50);
    ctx.fillStyle = '#FEF2F2';
    ctx.fillRect(padL, padT, x50 - padL, ph);
    ctx.fillStyle = '#F0FDF4';
    ctx.fillRect(x50, padT, padL + pw - x50, ph);

    ctx.font = '10.5px Arial, Helvetica, sans-serif';
    ctx.textAlign = 'center';
    for (var ti = 0; ti < xTicks.length; ti++) {
      var tx = xForP(xTicks[ti]);
      ctx.save();
      ctx.setLineDash([3, 2.5]);
      ctx.strokeStyle = xTicks[ti] === 0.50 ? '#111111' : '#CBD5E1';
      ctx.lineWidth = xTicks[ti] === 0.50 ? 1.4 : 1;
      ctx.beginPath();
      ctx.moveTo(tx, padT);
      ctx.lineTo(tx, padT + ph);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = '#334155';
      ctx.fillText(Math.round(xTicks[ti] * 100) + '%' + (xTicks[ti] === 0.50 ? ' (parity)' : ''), tx, padT + ph + 18);
    }

    ctx.strokeStyle = '#111111';
    ctx.lineWidth = 1.35;
    ctx.strokeRect(padL, padT, pw, ph);

    var rowH = ph / bars.length;
    var barH = Math.min(18, rowH * 0.54);

    for (var bi = 0; bi < bars.length; bi++) {
      var b = bars[bi];
      var cy = padT + (bi + 0.5) * rowH;
      var bxEnd = xForP(b.ci.p);
      var bStart = Math.min(x50, bxEnd);
      var bWidth = Math.max(2, Math.abs(bxEnd - x50));

      ctx.textAlign = 'right';
      ctx.fillStyle = '#111111';
      ctx.font = bi === 3 ? 'bold 11.5px Arial, Helvetica, sans-serif' : '11.5px Arial, Helvetica, sans-serif';
      ctx.fillText(b.lbl, padL - 12, cy + 4);

      ctx.fillStyle = b.col;
      ctx.fillRect(bStart, cy - barH * 0.5, bWidth, barH);
      ctx.strokeStyle = '#111111';
      ctx.lineWidth = 1.05;
      ctx.strokeRect(bStart, cy - barH * 0.5, bWidth, barH);

      var xLo = xForP(b.ci.lo);
      var xHi = xForP(b.ci.hi);
      ctx.strokeStyle = '#111111';
      ctx.lineWidth = 1.35;
      ctx.beginPath();
      ctx.moveTo(xLo, cy);
      ctx.lineTo(xHi, cy);
      ctx.moveTo(xLo, cy - 4.5);
      ctx.lineTo(xLo, cy + 4.5);
      ctx.moveTo(xHi, cy - 4.5);
      ctx.lineTo(xHi, cy + 4.5);
      ctx.stroke();

      ctx.textAlign = 'left';
      ctx.fillStyle = '#111111';
      ctx.font = bi === 3 ? 'bold 11.5px "JetBrains Mono", monospace' : '11px "JetBrains Mono", monospace';
      var ciHalf = ((b.ci.hi - b.ci.lo) * 50).toFixed(1);
      ctx.fillText((b.ci.p * 100).toFixed(1) + '% \u00b1' + ciHalf + '%', padL + pw + 10, cy + 4);
    }
  }

  function updateHudAndInspector() {
    var st = state.stats;
    if (!st) return;

    dom.metricFlip.textContent = st.flipPct.toFixed(1) + '%';
    dom.metricFlip.className = 'ds-stat-value ' + (st.flipPct <= 8 ? 'stat-tone-good' : (st.flipPct <= 18 ? 'stat-tone-warn' : 'stat-tone-bad'));
    dom.metricFlipSub.textContent = st.flipsTotal + ' of ' + st.n + ' pairs flip (' + st.hardReversals + ' hard reversals)';

    var naivePct = st.naiveCI.p * 100;
    var finalPct = st.finalCI.p * 100;
    var deltaPp = finalPct - naivePct;
    dom.metricWinDelta.textContent = naivePct.toFixed(1) + '% \u2192 ' + finalPct.toFixed(1) + '%';
    dom.metricWinDelta.className = 'ds-stat-value ' + (st.finalCI.lo > 0.50 ? 'stat-tone-good' : (Math.abs(deltaPp) > 6 ? 'stat-tone-bad' : 'stat-tone-warn'));
    dom.metricWinSub.textContent = (deltaPp >= 0 ? '+' : '') + deltaPp.toFixed(1) + ' pp after swap + length audit';

    var slSign = st.slopePpPer100 >= 0 ? '+' : '';
    dom.metricSlope.textContent = slSign + st.slopePpPer100.toFixed(1) + ' pp / 100w';
    dom.metricSlope.className = 'ds-stat-value ' + (Math.abs(st.slopePpPer100) <= 4 ? 'stat-tone-good' : (Math.abs(st.slopePpPer100) <= 10 ? 'stat-tone-warn' : 'stat-tone-bad'));
    var dwSign = st.meanDeltaWords >= 0 ? '+' : '';
    dom.metricSlopeSub.textContent = 'Mean \u0394length: ' + dwSign + Math.round(st.meanDeltaWords) + ' words';

    var kappaPass = st.kappa === null ? true : (st.kappa >= state.kappaGate);
    if (st.kappa !== null) {
      dom.metricKappa.textContent = '\u03ba = ' + st.kappa.toFixed(2);
      dom.metricKappa.className = 'ds-stat-value ' + (kappaPass ? 'stat-tone-good' : (st.kappa >= 0.55 ? 'stat-tone-warn' : 'stat-tone-bad'));
      dom.metricKappaSub.textContent = kappaPass ? ('Clears \u03ba \u2265 ' + state.kappaGate.toFixed(2) + ' golden gate') : ('Below \u03ba \u2265 ' + state.kappaGate.toFixed(2) + ' release gate');
    } else {
      dom.metricKappa.textContent = 'No human col';
      dom.metricKappa.className = 'ds-stat-value';
      dom.metricKappaSub.textContent = 'Add human_winner column for \u03ba';
    }

    var shipPass = st.finalCI.lo > 0.50 && st.flipPct <= 12.0 && kappaPass;
    if (shipPass) {
      dom.gateBadge.textContent = 'Release Gate: PASS (Promote Candidate)';
      dom.gateBadge.className = 'lab-status-pill';
    } else {
      var reason = st.flipPct > 12.0 ? 'High Swap Flips' : (!kappaPass ? 'Low Human \u03ba' : '95% CI \u2264 50%');
      dom.gateBadge.textContent = 'Release Gate: HOLD (' + reason + ')';
      dom.gateBadge.className = 'lab-status-pill is-bad';
    }

    syncTourButtons();
    updateDynamicNarrative();

    var bucketRows = [];
    var bucketLabel = '';
    var vNames = ['Candidate Win', 'Tie', 'Baseline Win'];

    if (state.selectedBin >= 0 && st.bins[state.selectedBin] && st.bins[state.selectedBin].rows.length > 0) {
      var b = st.bins[state.selectedBin];
      bucketRows = b.rows;
      bucketLabel = 'Length Bin [' + (b.lo >= 0 ? '+' : '') + b.lo + 'w to ' + (b.hi >= 0 ? '+' : '') + b.hi + 'w] (' + bucketRows.length + ' pairs)';
    } else {
      var rIdx = state.selectedCell[0];
      var cIdx = state.selectedCell[1];
      bucketRows = st.cellBuckets[rIdx][cIdx];
      if (!bucketRows.length) {
        for (var rr = 0; rr < 3 && !bucketRows.length; rr++) {
          for (var cc = 0; cc < 3 && !bucketRows.length; cc++) {
            if (st.cellBuckets[rr][cc].length) {
              bucketRows = st.cellBuckets[rr][cc];
              rIdx = rr;
              cIdx = cc;
            }
          }
        }
      }
      bucketLabel = 'Matrix Cell [Forward: ' + vNames[rIdx] + ' | Swapped: ' + vNames[cIdx] + '] (' + bucketRows.length + ' pairs)';
    }

    if (bucketRows.length > 0) {
      var sample = bucketRows[state.sampleCursor % bucketRows.length];
      var dWords = sample.candidate_words - sample.baseline_words;
      dom.sampleMeta.textContent = sample.id + ' - ' + bucketLabel;
      dom.samplePrompt.textContent = 'Prompt: "' + sample.prompt + '"';
      var padTag = sample.is_verbose_sample ? 'w padded filler)' : 'w vs. base)';
      dom.candWords.textContent = sample.candidate_words + ' words (' + (dWords >= 0 ? '+' : '') + dWords + padTag;
      dom.candText.textContent = sample.candidate_snippet || '(Uploaded row without text snippet - showing word-count & verdict metadata)';
      dom.baseWords.textContent = sample.baseline_words + ' words';
      dom.baseText.textContent = sample.baseline_snippet || '(Uploaded row without text snippet)';

      var parityOut = sample.forward_winner === sample.swapped_winner ? sample.forward_winner : 'tie (order-flip gated)';
      var humanNote = sample.human_winner ? (' | Human golden: ' + sample.human_winner) : '';
      var rgNote = st.rgTheta !== null
        ? (' | Rogan-Gladen true win: ' + (st.rgTheta * 100).toFixed(1) + '% (TPR ' + (st.rgTpr * 100).toFixed(0) + '%, TNR ' + (st.rgTnr * 100).toFixed(0) + '%)')
        : '';
      var axisNote = sample.is_verbose_sample
        ? ' | Failure axis: Behavior/Rubric Gap (verbosity padding -> tighten binary rubric)'
        : (sample.forward_winner !== sample.swapped_winner ? ' | Failure axis: Slot-Order Ambiguity (gate via dual-order swap)' : '');
      dom.sampleVerdicts.textContent =
        'Forward (Cand, Base): ' + sample.forward_winner +
        ' | Swapped (Base, Cand): ' + sample.swapped_winner +
        ' -> Swap-parity: ' + parityOut + humanNote + rgNote + axisNote;
    }
  }

  function renderAll() {
    analyzeCurrentDataset();
    updateHudAndInspector();

    var s1 = prepCanvas(dom.matrixCanvas, 540, 320);
    drawMatrixScene(s1.ctx, s1.w, s1.h, true);

    var s2 = prepCanvas(dom.verbCanvas, 540, 320);
    drawVerbosityScene(s2.ctx, s2.w, s2.h, true);

    var s3 = prepCanvas(dom.leaderCanvas, 1100, 220);
    drawLeaderboardScene(s3.ctx, s3.w, s3.h);
  }

  function applyStep(stepNum) {
    state.activeStep = stepNum;
    state.selectedBin = -1;
    state.sampleCursor = 0;

    if (stepNum === 1) {
      state.datasetKey = 'rag_raw';
      state.flipPolicy = 'tie';
      state.lenNorm = 'logistic';
      state.selectedCell = [0, 2];
    } else if (stepNum === 2) {
      state.datasetKey = 'support_verbose';
      state.flipPolicy = 'tie';
      state.lenNorm = 'logistic';
      state.selectedBin = 5;
    } else if (stepNum === 3) {
      state.datasetKey = 'binary_calibrated';
      state.flipPolicy = 'tie';
      state.lenNorm = 'logistic';
      state.selectedCell = [0, 0];
    } else if (stepNum === 4) {
      var drw = document.getElementById('jbaByodDrawer');
      if (drw) { drw.hidden = false; drw.open = true; }
      dom.dropzone.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    dom.datasetSelect.value = state.datasetKey;
    dom.flipPolicySelect.value = state.flipPolicy;
    dom.lenNormSelect.value = state.lenNorm;
    renderAll();
  }

  /* ------------------------------------------------------------------------
     100% Client-Side CSV / JSONL Parser (Preserves Numeric 0 Verdicts!)
     ------------------------------------------------------------------------ */
  function pickField(obj, keys) {
    for (var i = 0; i < keys.length; i++) {
      var v = obj[keys[i]];
      if (v !== undefined && v !== null && String(v).trim() !== '') return v;
    }
    return undefined;
  }

  function normalizeWinnerToken(val) {
    var s = String(val === undefined || val === null ? '' : val).trim().toLowerCase();
    if (!s) return 'tie';
    if (s === 'a' || s === 'cand' || s === 'candidate' || s === '1' || s === 'model_a' || s === 'win') return 'candidate';
    if (s === 'b' || s === 'base' || s === 'baseline' || s === '2' || s === '0' || s === '-1' || s === 'model_b' || s === 'loss') return 'baseline';
    return 'tie';
  }

  function splitCsvLine(line, delim) {
    var out = [];
    var cur = '';
    var inQuotes = false;
    for (var i = 0; i < line.length; i++) {
      var ch = line[i];
      if (ch === '"') {
        if (inQuotes && line[i + 1] === '"') {
          cur += '"';
          i++;
        } else {
          inQuotes = !inQuotes;
        }
      } else if (ch === delim && !inQuotes) {
        out.push(cur);
        cur = '';
      } else {
        cur += ch;
      }
    }
    out.push(cur);
    return out;
  }

  function parseUploadedText(rawText, fileName) {
    var trimmed = String(rawText || '').trim();
    if (!trimmed) throw new Error('File is empty.');

    var rawObjects = [];
    if (trimmed[0] === '[') {
      rawObjects = JSON.parse(trimmed);
    } else if (trimmed[0] === '{') {
      var jlLines = trimmed.split(/\r?\n/);
      for (var j = 0; j < jlLines.length; j++) {
        if (jlLines[j].trim()) rawObjects.push(JSON.parse(jlLines[j]));
      }
    } else {
      var lines = trimmed.split(/\r?\n/).filter(function (l) { return l.trim().length > 0; });
      if (lines.length < 2) throw new Error('CSV needs a header row and at least 1 data row.');
      var delim = lines[0].indexOf('\t') !== -1 && lines[0].indexOf(',') === -1 ? '\t' : ',';
      var headers = splitCsvLine(lines[0], delim).map(function (h) { return h.trim().toLowerCase(); });
      for (var li = 1; li < lines.length; li++) {
        var vals = splitCsvLine(lines[li], delim);
        var obj = {};
        for (var hi = 0; hi < headers.length; hi++) {
          obj[headers[hi]] = vals[hi] !== undefined ? vals[hi].trim() : '';
        }
        rawObjects.push(obj);
      }
    }

    var parsedRows = [];
    for (var i = 0; i < rawObjects.length; i++) {
      var o = rawObjects[i];
      var fwdRaw = pickField(o, ['forward_winner', 'ab_winner', 'pass1_winner', 'winner_ab', 'forward']);
      var swpRaw = pickField(o, ['swapped_winner', 'ba_winner', 'pass2_winner', 'winner_ba', 'swapped']);
      if (fwdRaw === undefined && swpRaw === undefined) continue;

      var candText = pickField(o, ['candidate_response', 'candidate_snippet', 'response_a', 'response_cand']) || '';
      var baseText = pickField(o, ['baseline_response', 'baseline_snippet', 'response_b', 'response_base']) || '';
      var cwRaw = pickField(o, ['candidate_words', 'cand_words', 'len_a', 'candidate_tokens']);
      var bwRaw = pickField(o, ['baseline_words', 'base_words', 'len_b', 'baseline_tokens']);
      var cw = cwRaw !== undefined ? parseFloat(cwRaw) : NaN;
      var bw = bwRaw !== undefined ? parseFloat(bwRaw) : NaN;
      if (isNaN(cw)) cw = candText ? String(candText).split(/\s+/).length : 140;
      if (isNaN(bw)) bw = baseText ? String(baseText).split(/\s+/).length : 140;

      var humRaw = pickField(o, ['human_winner', 'golden_winner', 'human_label', 'human']);

      parsedRows.push({
        id: o.id || ('ROW-' + String(i + 1).padStart(3, '0')),
        prompt: o.prompt || o.query || o.question || ('Uploaded evaluation pair #' + (i + 1)),
        candidate_words: Math.max(1, Math.round(cw)),
        baseline_words: Math.max(1, Math.round(bw)),
        forward_winner: normalizeWinnerToken(fwdRaw),
        swapped_winner: normalizeWinnerToken(swpRaw),
        human_winner: humRaw !== undefined ? normalizeWinnerToken(humRaw) : '',
        is_verbose_sample: false,
        candidate_snippet: String(candText),
        baseline_snippet: String(baseText)
      });
    }

    if (parsedRows.length < 4) {
      throw new Error('Could not find at least 4 valid rows with forward_winner and swapped_winner columns.');
    }

    BUILTIN_DATASETS.custom_upload = {
      label: 'Local Audit: ' + fileName + ' (N=' + parsedRows.length + ')',
      rows: parsedRows
    };
    dom.customOpt.disabled = false;
    dom.customOpt.textContent = BUILTIN_DATASETS.custom_upload.label;
    state.datasetKey = 'custom_upload';
    state.activeStep = 0;
    dom.datasetSelect.value = 'custom_upload';
    dom.resetBuiltinBtn.hidden = false;
    state.selectedBin = -1;
    state.selectedCell = [0, 2];
    state.sampleCursor = 0;

    var drw2 = document.getElementById('jbaByodDrawer');
    if (drw2) { drw2.hidden = false; drw2.open = true; }
    dom.uploadTitle.textContent = 'Auditing ' + fileName + ' locally (' + parsedRows.length + ' pairwise rows)';
    dom.uploadStatus.textContent = 'Parsed 100% in-browser. Click any cell in Figure (a) or bin in Figure (b) to inspect your uploaded rows.';
    renderAll();
  }

  function handleFileObj(file) {
    if (!file) return;
    var reader = new FileReader();
    reader.onload = function (ev) {
      try {
        parseUploadedText(ev.target.result, file.name);
      } catch (err) {
        dom.uploadStatus.textContent = 'Parse error: ' + err.message + ' Download the sample CSV template to check column names.';
      }
      dom.fileInput.value = '';
    };
    reader.readAsText(file);
  }

  function downloadSampleCsv() {
    var src = BUILTIN_DATASETS.rag_raw.rows.slice(0, 24);
    var lines = ['id,forward_winner,swapped_winner,candidate_words,baseline_words,human_winner,prompt,candidate_response,baseline_response'];
    function esc(s) {
      var str = String(s || '').replace(/"/g, '""');
      return '"' + str + '"';
    }
    for (var i = 0; i < src.length; i++) {
      var r = src[i];
      lines.push([
        r.id,
        r.forward_winner,
        r.swapped_winner,
        r.candidate_words,
        r.baseline_words,
        r.human_winner,
        esc(r.prompt),
        esc(r.candidate_snippet),
        esc(r.baseline_snippet)
      ].join(','));
    }
    var blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
    var url = URL.createObjectURL(blob);
    var a = document.createElement('a');
    a.href = url;
    a.download = 'sample_pairwise_judge_audit.csv';
    a.click();
    setTimeout(function () { URL.revokeObjectURL(url); }, 4000);
  }

  /* ------------------------------------------------------------------------
     Pure-Vector 1:1 Isotropic Social Frame Compositor (PNG 2400x1350 & 60-FPS Video)
     ------------------------------------------------------------------------ */
  function drawExportSubpanel(c, x, y, w, h, title, metaRight, sceneW, sceneH, drawFn) {
    var barH = 30;
    c.save();
    c.fillStyle = '#FFFFFF';
    c.strokeStyle = '#111111';
    c.lineWidth = 1.3;
    c.beginPath();
    c.roundRect(x, y, w, h, 5);
    c.fill();
    c.stroke();

    c.fillStyle = '#F3F1EC';
    c.beginPath();
    c.roundRect(x + 0.7, y + 0.7, w - 1.4, barH, [4, 4, 0, 0]);
    c.fill();
    c.strokeStyle = '#CBD5E1';
    c.lineWidth = 1;
    c.beginPath();
    c.moveTo(x, y + barH);
    c.lineTo(x + w, y + barH);
    c.stroke();

    c.fillStyle = '#0F172A';
    c.font = 'bold 13px Arial, Helvetica, sans-serif';
    c.textAlign = 'left';
    c.textBaseline = 'middle';
    c.fillText(title, x + 12, y + barH * 0.5 + 0.5);

    if (metaRight) {
      c.fillStyle = '#475569';
      c.font = '12px Arial, Helvetica, sans-serif';
      c.textAlign = 'right';
      c.fillText(metaRight, x + w - 12, y + barH * 0.5 + 0.5);
    }

    var availW = w - 16;
    var availH = h - barH - 12;
    var iso = Math.min(availW / sceneW, availH / sceneH);
    var ox = x + 8 + (availW - sceneW * iso) * 0.5;
    var oy = y + barH + 6 + (availH - sceneH * iso) * 0.5;

    c.beginPath();
    c.rect(x + 2, y + barH + 1, w - 4, h - barH - 3);
    c.clip();
    c.translate(ox, oy);
    c.scale(iso, iso);
    drawFn(c, sceneW, sceneH, false);
    c.restore();
  }

  function drawSocialFrame(c, W, H) {
    if (!state.stats) analyzeCurrentDataset();
    var st = state.stats;
    var isPortrait = H > W;
    var LW = isPortrait ? 1080 : 1600;
    var LH = isPortrait ? 1350 : 900;
    var uScale = Math.min(W / LW, H / LH);

    c.save();
    c.fillStyle = '#FAF9F6';
    c.fillRect(0, 0, W, H);
    c.translate((W - LW * uScale) * 0.5, (H - LH * uScale) * 0.5);
    c.scale(uScale, uScale);

    c.fillStyle = '#C2410C';
    c.fillRect(0, 0, LW, 5);

    var pad = isPortrait ? 36 : 40;
    var contentW = LW - pad * 2;

    c.textAlign = 'left';
    c.textBaseline = 'alphabetic';
    c.fillStyle = '#C2410C';
    c.font = 'bold 13px Arial, Helvetica, sans-serif';
    c.fillText('Sculpting Intelligence by Afterdays - Evaluation Harness Diagnostic', pad, 31);

    c.fillStyle = '#475569';
    c.font = '13px Arial, Helvetica, sans-serif';
    c.textAlign = 'right';
    c.fillText((BUILTIN_DATASETS[state.datasetKey] || BUILTIN_DATASETS.rag_raw).label, LW - pad, 31, LW * 0.48);
    c.textAlign = 'left';

    c.fillStyle = '#0F172A';
    c.font = 'bold ' + (isPortrait ? '27px' : '29px') + ' Arial, Helvetica, sans-serif';
    c.fillText('Pairwise LLM-Judge Position & Verbosity Bias Auditor', pad, 62);

    c.fillStyle = '#475569';
    c.font = '14.5px Arial, Helvetica, sans-serif';
    c.fillText(dom.narrativeTitle.textContent, pad, 85, contentW);

    var kpiY = 98;
    var kpiH = 66;
    c.fillStyle = '#FFFFFF';
    c.strokeStyle = '#111111';
    c.lineWidth = 1.25;
    c.beginPath();
    c.roundRect(pad, kpiY, contentW, kpiH, 5);
    c.fill();
    c.stroke();

    var tiles = [
      { k: 'Position-swap flip rate', v: dom.metricFlip.textContent, col: st.flipPct <= 8 ? '#047857' : '#B91C1C' },
      { k: 'Naive -> debiased win rate', v: dom.metricWinDelta.textContent, col: st.finalCI.lo > 0.50 ? '#047857' : '#B45309' },
      { k: 'Verbosity bias slope', v: dom.metricSlope.textContent, col: Math.abs(st.slopePpPer100) <= 4 ? '#047857' : '#B45309' },
      { k: 'Human golden agreement', v: dom.metricKappa.textContent, col: (st.kappa !== null && st.kappa >= state.kappaGate) ? '#047857' : '#B91C1C' }
    ];
    var colW = contentW / 4;
    for (var ti = 0; ti < 4; ti++) {
      var tx = pad + ti * colW;
      if (ti > 0) {
        c.strokeStyle = '#E2E8F0';
        c.lineWidth = 1;
        c.beginPath();
        c.moveTo(tx, kpiY + 10);
        c.lineTo(tx, kpiY + kpiH - 10);
        c.stroke();
      }
      c.fillStyle = '#475569';
      c.font = '12px Arial, Helvetica, sans-serif';
      c.fillText(tiles[ti].k, tx + 14, kpiY + 22);
      c.fillStyle = tiles[ti].col;
      c.font = 'bold 20px Arial, Helvetica, sans-serif';
      c.fillText(tiles[ti].v, tx + 14, kpiY + 49, colW - 24);
    }

    if (isPortrait) {
      drawExportSubpanel(c, pad, 180, contentW, 392, '(a) Bidirectional (A, B) vs. (B, A) Swap Contingency', st.flipsTotal + '/' + st.n + ' flips', 740, 290, drawMatrixScene);
      drawExportSubpanel(c, pad, 588, contentW, 392, '(b) Verbosity Bias Slope (Win Rate vs. \u0394 Words)', '95% Wilson CI', 740, 290, drawVerbosityScene);
      drawExportSubpanel(c, pad, 996, contentW, 296, '(c) Naive vs. Swap- & Length-Debiased Leaderboard', dom.gateBadge.textContent, 1100, 220, drawLeaderboardScene);
    } else {
      var gap = 16;
      var halfW = (contentW - gap) * 0.5;
      drawExportSubpanel(c, pad, 178, halfW, 396, '(a) Bidirectional (A, B) vs. (B, A) Swap Contingency', st.flipsTotal + '/' + st.n + ' flips', 540, 320, drawMatrixScene);
      drawExportSubpanel(c, pad + halfW + gap, 178, halfW, 396, '(b) Verbosity Bias Slope (Win Rate vs. \u0394 Words)', '95% Wilson CI', 540, 320, drawVerbosityScene);
      drawExportSubpanel(c, pad, 588, contentW, 262, '(c) Leaderboard Mirage: Naive Single-Pass vs. Swap- & Length-Debiased Win Rate (95% CI)', dom.gateBadge.textContent, 1100, 220, drawLeaderboardScene);
    }

    c.textBaseline = 'alphabetic';
    c.fillStyle = '#475569';
    c.font = '13.5px Arial, Helvetica, sans-serif';
    c.textAlign = 'left';
    c.fillText('rishabhmisra.github.io/labs/llm-judge-bias-auditor/', pad, LH - 16);
    c.fillStyle = '#0F172A';
    c.font = 'bold 13.5px Arial, Helvetica, sans-serif';
    c.textAlign = 'right';
    c.fillText('Rishabh Misra - Sculpting Intelligence by Afterdays', LW - pad, LH - 16);
    c.restore();
  }

  function buildShareSummary() {
    var st = state.stats;
    var url = new URL(window.location.href);
    url.searchParams.set('ds', state.datasetKey === 'custom_upload' ? 'rag_raw' : state.datasetKey);
    url.searchParams.set('flip', state.flipPolicy);
    url.searchParams.set('len', state.lenNorm);
    url.searchParams.set('kappa', state.kappaGate.toFixed(2));
    url.searchParams.delete('record');

    return [
      'LLM-Judge Position & Verbosity Audit (' + (BUILTIN_DATASETS[state.datasetKey] || BUILTIN_DATASETS.rag_raw).label + ')',
      '- Position-swap flip rate: ' + st.flipPct.toFixed(1) + '% (' + st.flipsTotal + '/' + st.n + ' pairs)',
      '- Naive single-pass -> Debiased win rate: ' + (st.naiveCI.p * 100).toFixed(1) + '% -> ' + (st.finalCI.p * 100).toFixed(1) + '%',
      '- Verbosity bias slope: ' + (st.slopePpPer100 >= 0 ? '+' : '') + st.slopePpPer100.toFixed(1) + ' pp per +100 words',
      '- Human golden agreement: ' + (st.kappa !== null ? ('kappa = ' + st.kappa.toFixed(2)) : 'N/A') + ' (' + dom.gateBadge.textContent + ')',
      'Interactive auditor: ' + url.toString()
    ].join('\n');
  }

  function downloadAuditPng() {
    var out = document.createElement('canvas');
    out.width = 2400;
    out.height = 1350;
    drawSocialFrame(out.getContext('2d'), 2400, 1350);
    var a = document.createElement('a');
    a.download = 'llm-judge-bias-audit-' + state.datasetKey + '.png';
    a.href = out.toDataURL('image/png');
    a.click();
  }

  function runGuided20sRecording(doneCb) {
    var timers = [];
    applyStep(1);
    timers.push(setTimeout(function () { applyStep(2); }, 6800));
    timers.push(setTimeout(function () { applyStep(3); }, 13600));
    timers.push(setTimeout(doneCb, 20000));
    return function cleanup() {
      for (var i = 0; i < timers.length; i++) clearTimeout(timers[i]);
    };
  }

  /* ------------------------------------------------------------------------
     Event Wiring, Keyboard Canvas Navigation & Safari Dialog Fallback
     ------------------------------------------------------------------------ */
  for (var si = 0; si < dom.stepBtns.length; si++) {
    (function (stepNum) {
      if (dom.stepBtns[stepNum - 1]) {
        dom.stepBtns[stepNum - 1].addEventListener('click', function () { applyStep(stepNum); });
      }
    })(si + 1);
  }

  dom.applyCalibBtn.addEventListener('click', function () { applyStep(3); });
  dom.jumpUploadBtn.addEventListener('click', function () {
    var drw = document.getElementById('jbaByodDrawer');
    if (drw && !drw.hidden && drw.open) {
      drw.hidden = true;
      return;
    }
    applyStep(4);
  });
  var jbaDrawerEl = document.getElementById('jbaByodDrawer');
  if (jbaDrawerEl) {
    jbaDrawerEl.addEventListener('toggle', function () {
      if (!jbaDrawerEl.open && state.datasetKey !== 'custom_upload') {
        jbaDrawerEl.hidden = true;
      }
    });
  }
  window.addEventListener('dragenter', function () {
    if (jbaDrawerEl) { jbaDrawerEl.hidden = false; jbaDrawerEl.open = true; }
  });

  dom.datasetSelect.addEventListener('change', function () {
    state.activeStep = 0;
    state.datasetKey = dom.datasetSelect.value;
    state.selectedBin = -1;
    state.sampleCursor = 0;
    renderAll();
  });

  dom.flipPolicySelect.addEventListener('change', function () {
    state.activeStep = 0;
    state.flipPolicy = dom.flipPolicySelect.value;
    renderAll();
  });

  dom.lenNormSelect.addEventListener('change', function () {
    state.activeStep = 0;
    state.lenNorm = dom.lenNormSelect.value;
    renderAll();
  });

  dom.kappaGateRange.addEventListener('input', function () {
    state.activeStep = 0;
    state.kappaGate = parseFloat(dom.kappaGateRange.value) || 0.70;
    dom.kappaGateVal.textContent = '\u03ba \u2265 ' + state.kappaGate.toFixed(2);
    syncRangeVars(dom.kappaGateRange, 'Kappa threshold ' + state.kappaGate.toFixed(2));
    renderAll();
  });

  dom.nextBucketBtn.addEventListener('click', function () {
    state.selectedBin = -1;
    var flat = state.selectedCell[0] * 3 + state.selectedCell[1];
    flat = (flat + 1) % 9;
    state.selectedCell = [Math.floor(flat / 3), flat % 3];
    state.sampleCursor = 0;
    renderAll();
  });

  dom.nextSampleBtn.addEventListener('click', function () {
    state.sampleCursor++;
    updateHudAndInspector();
  });

  dom.matrixCanvas.addEventListener('click', function (e) {
    var rect = dom.matrixCanvas.getBoundingClientRect();
    var vx = ((e.clientX - rect.left) / rect.width) * 540;
    var vy = ((e.clientY - rect.top) / rect.height) * 320;
    for (var i = 0; i < state.matrixHitBoxes.length; i++) {
      var b = state.matrixHitBoxes[i];
      if (vx >= b.x && vx <= b.x + b.w && vy >= b.y && vy <= b.y + b.h) {
        state.selectedBin = -1;
        state.selectedCell = [b.r, b.c];
        state.sampleCursor = 0;
        renderAll();
        break;
      }
    }
  });

  dom.matrixCanvas.addEventListener('keydown', function (e) {
    var r = state.selectedCell[0];
    var c = state.selectedCell[1];
    if (e.key === 'ArrowRight') c = (c + 1) % 3;
    else if (e.key === 'ArrowLeft') c = (c + 2) % 3;
    else if (e.key === 'ArrowDown') r = (r + 1) % 3;
    else if (e.key === 'ArrowUp') r = (r + 2) % 3;
    else return;
    e.preventDefault();
    state.selectedBin = -1;
    state.selectedCell = [r, c];
    state.sampleCursor = 0;
    renderAll();
  });

  dom.verbCanvas.addEventListener('click', function (e) {
    var rect = dom.verbCanvas.getBoundingClientRect();
    var vx = ((e.clientX - rect.left) / rect.width) * 540;
    var vy = ((e.clientY - rect.top) / rect.height) * 320;
    for (var i = 0; i < state.binHitBoxes.length; i++) {
      var b = state.binHitBoxes[i];
      if (vx >= b.x && vx <= b.x + b.w && vy >= b.y && vy <= b.y + b.h) {
        state.selectedBin = b.binIdx;
        state.sampleCursor = 0;
        renderAll();
        break;
      }
    }
  });

  dom.verbCanvas.addEventListener('keydown', function (e) {
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
    e.preventDefault();
    var cur = state.selectedBin < 0 ? 3 : state.selectedBin;
    state.selectedBin = e.key === 'ArrowRight' ? Math.min(5, cur + 1) : Math.max(0, cur - 1);
    state.sampleCursor = 0;
    renderAll();
  });

  dom.browseFileBtn.addEventListener('click', function () { dom.fileInput.click(); });
  dom.fileInput.addEventListener('change', function () {
    if (dom.fileInput.files && dom.fileInput.files[0]) handleFileObj(dom.fileInput.files[0]);
  });
  dom.downloadTemplateBtn.addEventListener('click', downloadSampleCsv);
  dom.resetBuiltinBtn.addEventListener('click', function () {
    dom.resetBuiltinBtn.hidden = true;
    dom.fileInput.value = '';
    dom.uploadTitle.textContent = 'Audit your own pairwise judge logs (100% local in-browser computation)';
    dom.uploadStatus.textContent = 'Drop a .csv or .jsonl with forward_winner, swapped_winner, candidate_words, and baseline_words. Zero bytes leave your browser.';
    applyStep(1);
  });

  ['dragenter', 'dragover'].forEach(function (evName) {
    dom.dropzone.addEventListener(evName, function (e) {
      e.preventDefault();
      dom.dropzone.classList.add('is-dragover');
    });
  });
  ['dragleave', 'drop'].forEach(function (evName) {
    dom.dropzone.addEventListener(evName, function (e) {
      e.preventDefault();
      dom.dropzone.classList.remove('is-dragover');
    });
  });
  dom.dropzone.addEventListener('drop', function (e) {
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileObj(e.dataTransfer.files[0]);
    }
  });

  dom.shareBtn.addEventListener('click', function () {
    dom.shareText.textContent = buildShareSummary();
    if (typeof dom.shareDialog.showModal === 'function') dom.shareDialog.showModal();
  });
  dom.closeDialogBtn.addEventListener('click', function () { dom.shareDialog.close(); });
  if (dom.shareDialog && !('closedBy' in HTMLDialogElement.prototype)) {
    dom.shareDialog.addEventListener('click', function (event) {
      if (event.target !== dom.shareDialog) return;
      var rect = dom.shareDialog.getBoundingClientRect();
      var inside = rect.top <= event.clientY && event.clientY <= rect.top + rect.height &&
                   rect.left <= event.clientX && event.clientX <= rect.left + rect.width;
      if (!inside) dom.shareDialog.close();
    });
  }

  dom.copyLinkBtn.addEventListener('click', function () {
    if (!navigator.clipboard) return;
    navigator.clipboard.writeText(buildShareSummary()).then(function () {
      var orig = dom.copyLinkBtn.textContent;
      dom.copyLinkBtn.textContent = 'Copied ✓';
      setTimeout(function () { dom.copyLinkBtn.textContent = orig; }, 1600);
    });
  });
  dom.downloadPngBtn.addEventListener('click', downloadAuditPng);

  var qp = new URLSearchParams(window.location.search);
  var hasUrl = false;
  if (qp.get('ds') && BUILTIN_DATASETS[qp.get('ds')]) {
    state.datasetKey = qp.get('ds');
    dom.datasetSelect.value = state.datasetKey;
    hasUrl = true;
  }
  if (qp.get('flip')) {
    state.flipPolicy = qp.get('flip');
    dom.flipPolicySelect.value = state.flipPolicy;
    hasUrl = true;
  }
  if (qp.get('len')) {
    state.lenNorm = qp.get('len');
    dom.lenNormSelect.value = state.lenNorm;
    hasUrl = true;
  }
  if (qp.get('kappa')) {
    state.kappaGate = Math.max(0.50, Math.min(0.85, parseFloat(qp.get('kappa')) || 0.70));
    dom.kappaGateRange.value = state.kappaGate.toFixed(2);
    dom.kappaGateVal.textContent = '\u03ba \u2265 ' + state.kappaGate.toFixed(2);
    hasUrl = true;
  }

  syncRangeVars(dom.kappaGateRange, 'Kappa threshold ' + state.kappaGate.toFixed(2));
  window.addEventListener('resize', renderAll);

  if (window.LabSocialRecorder) {
    window.LabSocialRecorder.create({
      barEl: dom.recorderBar,
      statusEl: dom.recStatus,
      aspectSelectEl: dom.recAspect,
      guidedBtnEl: dom.recGuidedBtn,
      manualBtnEl: dom.recManualBtn,
      modalBtnEl: dom.modalRecordBtn,
      closeModalFn: function () { if (dom.shareDialog.open) dom.shareDialog.close(); },
      filePrefix: 'llm-judge-bias-auditor',
      drawFrame: drawSocialFrame,
      runGuidedScript: runGuided20sRecording
    });
  }

  if (hasUrl) {
    state.activeStep = 0;
    renderAll();
  } else {
    applyStep(1);
  }
})();
