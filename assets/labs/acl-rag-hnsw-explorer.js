/* ==========================================================================
   Lab 05: Enterprise RAG - ACL-Filtered HNSW & Multi-Tenant KV Cache (v2 Hardened)
   Real 6-Cluster Multi-Layer HNSW Graph + Pure #FFFFFF ZLab Vector Compositor
   ========================================================================== */
(function () {
  'use strict';

  var root = document.getElementById('aclLabRoot');
  if (!root) return;

  var dom = {
    stepBtns: [
      document.getElementById('aclStep1'),
      document.getElementById('aclStep2'),
      document.getElementById('aclStep3'),
      document.getElementById('aclStep4')
    ],
    narrativeTitle: document.getElementById('aclNarrativeTitle'),
    narrativeText: document.getElementById('aclNarrativeText'),
    narrativeActionWrap: document.getElementById('aclNarrativeActionWrap'),
    quickFixBtn: document.getElementById('aclQuickFixBtn'),
    metricRecall: document.getElementById('aclMetricRecall'),
    metricSurviving: document.getElementById('aclMetricSurviving'),
    metricRetLat: document.getElementById('aclMetricRetLat'),
    metricPlanner: document.getElementById('aclMetricPlanner'),
    metricKvHit: document.getElementById('aclMetricKvHit'),
    metricTtft: document.getElementById('aclMetricTtft'),
    metricSec: document.getElementById('aclMetricSec'),
    metricSecSub: document.getElementById('aclMetricSecSub'),
    graphCanvas: document.getElementById('aclGraphCanvas'),
    curveCanvas: document.getElementById('aclCurveCanvas'),
    kvCanvas: document.getElementById('aclKvCanvas'),
    relocateQueryBtn: document.getElementById('aclRelocateQueryBtn'),
    togglePromptBtn: document.getElementById('aclTogglePromptBtn'),
    curveMeta: document.getElementById('aclCurveMeta'),
    strategySelect: document.getElementById('aclStrategySelect'),
    selectivityRange: document.getElementById('aclSelectivityRange'),
    selectivityVal: document.getElementById('aclSelectivityVal'),
    efRange: document.getElementById('aclEfRange'),
    efVal: document.getElementById('aclEfVal'),
    promptSelect: document.getElementById('aclPromptSelect'),
    inspectorTitle: document.getElementById('aclInspectorTitle'),
    inspectorSub: document.getElementById('aclInspectorSub'),
    inspectorBox: document.getElementById('aclInspectorBox'),
    shareBtn: document.getElementById('aclShareBtn'),
    shareDialog: document.getElementById('aclShareDialog'),
    closeDialogBtn: document.getElementById('aclCloseDialogBtn'),
    shareText: document.getElementById('aclShareText'),
    copyLinkBtn: document.getElementById('aclCopyLinkBtn'),
    downloadPngBtn: document.getElementById('aclDownloadPngBtn'),
    modalRecordBtn: document.getElementById('aclModalRecordBtn'),
    recorderBar: document.getElementById('aclRecorderBar'),
    recStatus: document.getElementById('aclRecStatus'),
    recAspect: document.getElementById('aclRecAspect'),
    recGuidedBtn: document.getElementById('aclRecGuidedBtn'),
    recManualBtn: document.getElementById('aclRecManualBtn')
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

  var CLEARED_TITLES = [
    'Confluence RFC-104: Hybrid Lexical-Vector Reranker',
    'Vendor Security Spec: OAuth2 Webhook mTLS Contract',
    'Jira INFRA-418: vLLM PagedAttention Quota Runbook',
    'Partner API Guide: Idempotent Billing Event Schema',
    'Architecture ADR-089: Multi-Region Read-Replica Failover'
  ];

  var RESTRICTED_TITLES = [
    '[Restricted Deal Room] FY27 Acquisition Target Valuation',
    '[Exec Board Only] Q4 Gross Margin & Pricing Memo',
    '[SOC-2 Confidential] Production KMS Root Key Rotation',
    '[Legal Privilege] Pending Regulatory & IP Audit'
  ];

  function buildHnswGraph() {
    var rng = mulberry32(202705);
    var clusters = [
      { cx: 0.19, cy: 0.25 },
      { cx: 0.52, cy: 0.22 },
      { cx: 0.81, cy: 0.27 },
      { cx: 0.23, cy: 0.72 },
      { cx: 0.55, cy: 0.69 },
      { cx: 0.80, cy: 0.73 }
    ];
    var nodes = [];
    var N = 174;
    for (var i = 0; i < N; i++) {
      var cl = clusters[i % clusters.length];
      var isHub = i < 18; // Exactly 3 Layer-1 highway hubs in EVERY one of the 6 clusters!
      var ang = rng() * Math.PI * 2;
      var rad = isHub ? (0.02 + rng() * 0.08) : (0.03 + Math.pow(rng(), 0.78) * 0.16);
      var nx = Math.max(0.06, Math.min(0.94, cl.cx + Math.cos(ang) * rad));
      var ny = Math.max(0.08, Math.min(0.92, cl.cy + Math.sin(ang) * rad));
      var rank = 2.2 + rng() * 97.8; // restricted to >2.2% by default unless planted
      nodes.push({
        id: i,
        x: nx,
        y: ny,
        rankPct: rank,
        isHub: isHub,
        neighbors0: [],
        neighbors1: [],
        twoHop: [],
        title: RESTRICTED_TITLES[i % RESTRICTED_TITLES.length]
      });
    }

    // Entry hub 0 at top-left (always accessible)
    nodes[0].x = 0.13;
    nodes[0].y = 0.19;
    nodes[0].rankPct = 0.1;
    nodes[0].title = CLEARED_TITLES[1];

    // Intermediate highway hubs 1..17 require >= 9% permissions so naive 1-hop bitmasking severs bridges at 1.5%-5%, while 2-hop ACORN hops right across them!
    for (var h = 1; h < 18; h++) {
      nodes[h].rankPct = 9 + ((h * 11) % 50);
    }

    // Plant authorized low-rank (<= 1.4%) docs inside each cluster so every preset query has nearby authorized ground-truth docs surrounded by denser restricted vault docs!
    var planted = [
      // Around default Query Preset 0 (0.80, 0.73) - placed slightly outside the 0.03 core so global top-8 hits restricted vaults first!
      [0.74, 0.68, 0.3], [0.86, 0.77, 0.5], [0.73, 0.78, 0.8], [0.86, 0.66, 1.1], [0.78, 0.63, 1.4],
      // Around Preset 1 (0.52, 0.22)
      [0.46, 0.19, 0.4], [0.58, 0.26, 0.7], [0.49, 0.29, 1.0], [0.57, 0.16, 1.3],
      // Around Preset 2 (0.23, 0.72)
      [0.17, 0.68, 0.4], [0.29, 0.76, 0.8], [0.20, 0.79, 1.1], [0.28, 0.65, 1.4],
      // Around Preset 3 (0.81, 0.27)
      [0.75, 0.24, 0.5], [0.87, 0.31, 0.9], [0.78, 0.34, 1.2], [0.85, 0.20, 1.4]
    ];
    for (var p = 0; p < planted.length; p++) {
      var tid = 20 + p * 6;
      nodes[tid].x = planted[p][0];
      nodes[tid].y = planted[p][1];
      nodes[tid].rankPct = planted[p][2];
      nodes[tid].title = CLEARED_TITLES[p % CLEARED_TITLES.length];
    }

    // Also plant several 3%..5% authorized docs across clusters so 5% selectivity has rich 2-hop connectivity
    for (var m = 0; m < 12; m++) {
      var midId = 23 + m * 11;
      var clM = clusters[m % clusters.length];
      nodes[midId].x = Math.max(0.08, Math.min(0.92, clM.cx + ((m % 3) - 1) * 0.05));
      nodes[midId].y = Math.max(0.10, Math.min(0.90, clM.cy + (((m + 1) % 3) - 1) * 0.05));
      nodes[midId].rankPct = 2.8 + (m % 4) * 0.5;
      nodes[midId].title = CLEARED_TITLES[m % CLEARED_TITLES.length];
    }

    // Plant 6 tight restricted vault docs right around (0.80, 0.73) so post-filtering at 1.5% visibly red-X drops them right around Query q!
    var tightVaults = [[0.79, 0.72], [0.81, 0.74], [0.78, 0.75], [0.82, 0.71], [0.80, 0.70], [0.77, 0.72]];
    for (var tv = 0; tv < tightVaults.length; tv++) {
      var vid = 140 + tv;
      nodes[vid].x = tightVaults[tv][0];
      nodes[vid].y = tightVaults[tv][1];
      nodes[vid].rankPct = 25 + tv * 10;
      nodes[vid].title = RESTRICTED_TITLES[tv % RESTRICTED_TITLES.length];
    }

    function dist2(a, b) {
      var dx = a.x - b.x;
      var dy = a.y - b.y;
      return dx * dx + dy * dy;
    }

    // Symmetric Layer-0 k-NN edges (M0 = 7)
    for (var u = 0; u < N; u++) {
      var dists = [];
      for (var v = 0; v < N; v++) {
        if (u !== v) dists.push({ id: v, d: dist2(nodes[u], nodes[v]) });
      }
      dists.sort(function (a, b) { return a.d - b.d; });
      for (var k = 0; k < 7; k++) {
        var nb = dists[k].id;
        if (nodes[u].neighbors0.indexOf(nb) === -1) nodes[u].neighbors0.push(nb);
        if (nodes[nb].neighbors0.indexOf(u) === -1) nodes[nb].neighbors0.push(u);
      }
    }

    // Layer-1 highway bridges across all 18 hubs (M1 = 5 so cross-cluster bridges always span the entire plane!)
    var hubs = [];
    for (var hi = 0; hi < 18; hi++) hubs.push(hi);
    for (var a = 0; a < hubs.length; a++) {
      var uHub = hubs[a];
      var hDists = [];
      for (var b = 0; b < hubs.length; b++) {
        if (a !== b) hDists.push({ id: hubs[b], d: dist2(nodes[uHub], nodes[hubs[b]]) });
      }
      hDists.sort(function (x, y) { return x.d - y.d; });
      for (var hk = 0; hk < 5; hk++) {
        var vHub = hDists[hk].id;
        if (nodes[uHub].neighbors1.indexOf(vHub) === -1) nodes[uHub].neighbors1.push(vHub);
        if (nodes[vHub].neighbors1.indexOf(uHub) === -1) nodes[vHub].neighbors1.push(uHub);
      }
    }

    // Precompute ACORN 2-hop predicate subgraph (expanding through both Layer-0 and Layer-1 neighbors, recording bridge parent `via`)
    for (var nIdx = 0; nIdx < N; nIdx++) {
      var seen = {};
      seen[nIdx] = true;
      var hop1 = nodes[nIdx].neighbors1.concat(nodes[nIdx].neighbors0);
      var list2 = [];
      for (var e1 = 0; e1 < hop1.length; e1++) {
        var mid = hop1[e1];
        if (!seen[mid]) {
          seen[mid] = true;
          list2.push({ dst: mid, via: -1 });
        }
        var hop2 = nodes[mid].neighbors1.concat(nodes[mid].neighbors0);
        for (var e2 = 0; e2 < hop2.length; e2++) {
          var dst = hop2[e2];
          if (!seen[dst]) {
            seen[dst] = true;
            list2.push({ dst: dst, via: mid });
          }
        }
      }
      nodes[nIdx].twoHop = list2;
    }

    return { nodes: nodes, hubs: hubs };
  }

  var GRAPH = buildHnswGraph();

  function sliderToSelectivity(val) {
    var frac = Math.max(0, Math.min(1, val / 100));
    var minLog = Math.log10(0.3);
    var maxLog = Math.log10(50.0);
    return Math.pow(10, minLog + frac * (maxLog - minLog));
  }
  function selectivityToSlider(selPct) {
    var minLog = Math.log10(0.3);
    var maxLog = Math.log10(50.0);
    var cl = Math.max(0.3, Math.min(50.0, selPct));
    return Math.round(((Math.log10(cl) - minLog) / (maxLog - minLog)) * 100);
  }

  var QUERY_PRESETS = [
    { x: 0.80, y: 0.73 },
    { x: 0.52, y: 0.22 },
    { x: 0.23, y: 0.72 },
    { x: 0.81, y: 0.27 }
  ];

  var state = {
    strategy: 'post_filter',
    selPct: 1.5,
    efSearch: 32,
    promptMode: 'canonical_salted',
    qx: 0.80,
    qy: 0.73,
    presetIdx: 0,
    activeStep: 1,
    sim: null
  };

  function distSqPt(a, qx, qy) {
    var dx = a.x - qx;
    var dy = a.y - qy;
    return dx * dx + dy * dy;
  }

  function runVisualGraphSearch() {
    var nodes = GRAPH.nodes;
    var sel = state.selPct;
    var K = 5;
    var qx = state.qx;
    var qy = state.qy;

    var authAll = [];
    for (var i = 0; i < nodes.length; i++) {
      if (nodes[i].rankPct <= sel) {
        authAll.push({ id: i, d: distSqPt(nodes[i], qx, qy) });
      }
    }
    authAll.sort(function (a, b) { return a.d - b.d; });
    var groundTruthIds = authAll.slice(0, K).map(function (o) { return o.id; });

    var pathEdges = [];
    var postDroppedIds = [];
    var retrievedIds = [];
    var plannerMode = '';

    if (state.strategy === 'post_filter') {
      plannerMode = 'Global HNSW top-K -> post-filter bitmask';
      var cur = 0;
      for (var step1 = 0; step1 < 10; step1++) {
        var bestNext = cur;
        var bestD = distSqPt(nodes[cur], qx, qy);
        var nbs1 = nodes[cur].neighbors1.concat(nodes[cur].neighbors0);
        for (var j = 0; j < nbs1.length; j++) {
          var d = distSqPt(nodes[nbs1[j]], qx, qy);
          if (d < bestD) { bestD = d; bestNext = nbs1[j]; }
        }
        if (bestNext === cur) break;
        pathEdges.push([cur, bestNext]);
        cur = bestNext;
      }
      var visited = {};
      visited[cur] = true;
      var queue = [cur];
      var cands = [{ id: cur, d: distSqPt(nodes[cur], qx, qy) }];
      var expandLimit = Math.max(12, Math.round(state.efSearch * 0.6));
      while (queue.length > 0 && cands.length < expandLimit) {
        var u = queue.shift();
        var adj = nodes[u].neighbors0;
        for (var a = 0; a < adj.length; a++) {
          var v = adj[a];
          if (!visited[v]) {
            visited[v] = true;
            cands.push({ id: v, d: distSqPt(nodes[v], qx, qy) });
            queue.push(v);
          }
        }
      }
      cands.sort(function (x, y) { return x.d - y.d; });
      var globalTopK = cands.slice(0, Math.max(6, Math.round(state.efSearch / 5)));
      for (var g = 0; g < globalTopK.length; g++) {
        var gid = globalTopK[g].id;
        if (nodes[gid].rankPct <= sel) {
          if (retrievedIds.length < K) retrievedIds.push(gid);
        } else {
          postDroppedIds.push(gid);
        }
      }
    } else if (state.strategy === 'naive_bitmask') {
      plannerMode = 'In-traversal 1-hop bitmask (hubs masked)';
      var visitedB = { 0: true };
      var queueB = [0];
      var foundB = [{ id: 0, d: distSqPt(nodes[0], qx, qy) }];
      while (queueB.length > 0) {
        var uB = queueB.shift();
        var adjB = nodes[uB].neighbors1.concat(nodes[uB].neighbors0);
        for (var bi = 0; bi < adjB.length; bi++) {
          var vB = adjB[bi];
          if (!visitedB[vB] && nodes[vB].rankPct <= sel) {
            visitedB[vB] = true;
            pathEdges.push([uB, vB]);
            foundB.push({ id: vB, d: distSqPt(nodes[vB], qx, qy) });
            queueB.push(vB);
          }
        }
      }
      foundB.sort(function (x, y) { return x.d - y.d; });
      retrievedIds = foundB.slice(0, K).map(function (o) { return o.id; });
    } else {
      if (sel <= 1.501) {
        plannerMode = 'Inverted-ACL exact SIMD scan (<=1.5% selectivity)';
        retrievedIds = groundTruthIds.slice();
        for (var s = 0; s < retrievedIds.length; s++) {
          pathEdges.push([-1, retrievedIds[s]]);
        }
      } else {
        plannerMode = 'ACORN 2-hop predicate subgraph traversal';
        var visitedA = { 0: true };
        var parentA = {};
        var viaA = {};
        var queueA = [0];
        var foundA = [{ id: 0, d: distSqPt(nodes[0], qx, qy) }];
        while (queueA.length > 0 && foundA.length < 160) {
          queueA.sort(function (i1, i2) { return distSqPt(nodes[i1], qx, qy) - distSqPt(nodes[i2], qx, qy); });
          var uA = queueA.shift();
          var adj2 = nodes[uA].twoHop;
          for (var ai = 0; ai < adj2.length; ai++) {
            var hopObj = adj2[ai];
            var vA = hopObj.dst;
            if (!visitedA[vA] && nodes[vA].rankPct <= sel) {
              visitedA[vA] = true;
              parentA[vA] = uA;
              viaA[vA] = hopObj.via;
              foundA.push({ id: vA, d: distSqPt(nodes[vA], qx, qy) });
              queueA.push(vA);
            }
          }
        }
        foundA.sort(function (x, y) { return x.d - y.d; });
        retrievedIds = foundA.slice(0, K).map(function (o) { return o.id; });

        // Reconstruct true 2-hop bridge path from entry hub 0 to best retrieved hit!
        if (retrievedIds.length > 0) {
          var traceNode = retrievedIds[0];
          var guard = 0;
          while (traceNode !== undefined && traceNode !== 0 && guard < 16) {
            var prev = parentA[traceNode];
            if (prev === undefined) break;
            var bridge = viaA[traceNode];
            if (bridge !== undefined && bridge >= 0) {
              pathEdges.push([prev, bridge]);
              pathEdges.push([bridge, traceNode]);
            } else {
              pathEdges.push([prev, traceNode]);
            }
            traceNode = prev;
            guard++;
          }
        }
      }
    }

    return {
      groundTruthIds: groundTruthIds,
      retrievedIds: retrievedIds,
      postDroppedIds: postDroppedIds,
      pathEdges: pathEdges,
      plannerMode: plannerMode
    };
  }

  // Smooth C1 continuous 10M-vector Recall@10 & P99 latency curves (unified at <= 1.5% SIMD threshold!)
  function eval10MShardMetrics(strategy, sPct, ef) {
    var s = sPct / 100;
    var recall;
    var p99Ms;
    if (strategy === 'post_filter') {
      // Smooth Poisson survival fraction of top-10 authorized chunks out of ef global ANN candidates
      var expectedSurviving = ef * s;
      recall = 0.985 * (1 - Math.exp(-expectedSurviving / 4.6));
      p99Ms = 4.6 + (ef / 32) * 1.8;
    } else if (strategy === 'naive_bitmask') {
      var perc = 1 / (1 + Math.exp(-(Math.log10(sPct) - Math.log10(3.1)) * 4.2));
      recall = Math.min(0.972, 0.24 + 0.725 * perc * (0.86 + 0.14 * (ef / 128)));
      p99Ms = 6.2 + (ef / 32) * (4.4 + 13.8 * Math.exp(-sPct / 4.5));
    } else {
      // Continuous transition at sPct = 1.5%: SIMD exact scan below 1.5%, 2-hop ACORN above 1.5%
      var acornAt15 = Math.min(0.988, 0.968 + 0.014 * (ef / 128));
      if (sPct <= 1.5) {
        recall = acornAt15 + (0.986 - acornAt15) * ((1.5 - sPct) / 1.2);
        var latAt15 = 6.6 + (ef / 32) * 2.1;
        p99Ms = 5.1 + (sPct / 1.5) * (latAt15 - 5.1);
      } else {
        recall = Math.min(0.988, acornAt15 + 0.008 * Math.log10(sPct / 1.5));
        p99Ms = 6.6 + (ef / 32) * 2.1;
      }
    }
    return { recallPct: recall * 100, p99Ms: p99Ms };
  }

  function evalKvPrefixMetrics(promptMode) {
    if (promptMode === 'acl_token0') {
      return {
        hitPct: 0.0,
        ttftMs: 242,
        secLabel: '0 Leaks (Uncached)',
        secTone: 'stat-tone-warn',
        secHex: '#B45309',
        secSub: 'Safe isolation, but 0% CoW reuse (+186 ms TTFT)'
      };
    }
    if (promptMode === 'unsalted_shared') {
      return {
        hitPct: 84.0,
        ttftMs: 49,
        secLabel: 'TIMING ORACLE!',
        secTone: 'stat-tone-bad',
        secHex: '#B91C1C',
        secSub: '49 ms vs 242 ms TTFT side-channel leaks vault doc existence'
      };
    }
    return {
      hitPct: 78.0,
      ttftMs: 56,
      secLabel: '0 Leaks (Salted)',
      secTone: 'stat-tone-good',
      secHex: '#047857',
      secSub: 'Shared tool prefix + (tenant_id, acl_epoch) RAG salt'
    };
  }

  function recomputeAll() {
    state.sim = {
      graph: runVisualGraphSearch(),
      shard: eval10MShardMetrics(state.strategy, state.selPct, state.efSearch),
      kv: evalKvPrefixMetrics(state.promptMode)
    };
  }

  function syncRangeVars(el, text) {
    if (!el) return;
    el.style.setProperty('--attr-min', el.min || '0');
    el.style.setProperty('--attr-max', el.max || '100');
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
    var sh = state.sim.shard;
    var kv = state.sim.kv;
    var tr = state.sim.graph;
    var selTxt = state.selPct < 10 ? state.selPct.toFixed(1) + '%' : Math.round(state.selPct) + '%';

    if (state.activeStep === 1) {
      dom.narrativeTitle.textContent = 'Preset 1: Why global ANN search followed by permission post-filtering fails';
      dom.narrativeText.textContent = 'When a contractor holds permission to 1.5% of a shared workspace, global HNSW hops straight to query q yet fills its top-K slate with restricted vault docs nearby (red crosses in Figure a). Post-filtering drops forbidden hits, collapsing Recall@10 to ' + sh.recallPct.toFixed(1) + '%.';
      dom.narrativeActionWrap.hidden = false;
    } else if (state.activeStep === 2) {
      dom.narrativeTitle.textContent = 'Preset 2: Naive in-traversal bitmasking disconnects HNSW small-world bridges';
      dom.narrativeText.textContent = 'Filtering permissions strictly 1 hop at a time masks out intermediate Layer-1 bridge hubs (orange rings), severing cross-cluster highways and stranding greedy search at ' + sh.recallPct.toFixed(1) + '% recall.';
      dom.narrativeActionWrap.hidden = false;
    } else if (state.activeStep === 3) {
      dom.narrativeTitle.textContent = 'Preset 3: Selectivity-gated ACORN 2-hop traversal + <=1.5% inverted-ACL SIMD scan';
      dom.narrativeText.textContent = 'The production planner checks inverted-ACL cardinality upfront: above 1.5% it hops across masked bridges in 2-hop steps; at or below 1.5% it executes an exact SIMD cosine + BM25 scan directly over the caller\'s permitted list (' + sh.recallPct.toFixed(1) + '% recall in ' + sh.p99Ms.toFixed(1) + ' ms).';
      dom.narrativeActionWrap.hidden = true;
    } else if (state.activeStep === 4) {
      dom.narrativeTitle.textContent = 'Preset 4: Prompt block ordering dictates multi-tenant KV prefix-cache reuse';
      dom.narrativeText.textContent = 'At 5.0% access, 2-hop ACORN hops cleanly across restricted bridge hubs in Figure (a) (' + sh.recallPct.toFixed(1) + '% recall). In Figure (c), placing caller RBAC claims at token 0 drops CoW KV reuse to 0% (242 ms TTFT) - click "Switch Prompt Layout" to restore 78% safe reuse.';
      dom.narrativeActionWrap.hidden = true;
    } else {
      dom.narrativeTitle.textContent = 'Custom Simulation: ' + tr.plannerMode + ' @ ' + selTxt + ' RBAC Access';
      dom.narrativeText.textContent = 'Authorized Recall@10: ' + sh.recallPct.toFixed(1) + '% (' + sh.p99Ms.toFixed(1) + ' ms p99) | CoW KV prefix reuse: ' + kv.hitPct.toFixed(0) + '% (' + kv.ttftMs + ' ms TTFT, ' + kv.secLabel + '). Click anywhere on Figure (a) to move query q.';
      dom.narrativeActionWrap.hidden = state.strategy === 'hybrid_acorn';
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

  /* ------------------------------------------------------------------------
     Pure-Vector ZLab Scene 1: 2D Multi-Layer HNSW Graph Traversal
     ------------------------------------------------------------------------ */
  function drawGraphScene(ctx, w, h) {
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, w, h);

    var nodes = GRAPH.nodes;
    var tr = state.sim.graph;
    var sel = state.selPct;

    var pad = 16;
    var gw = w - pad * 2;
    var gh = h - pad * 2 - 18;

    function px(nx) { return pad + nx * gw; }
    function py(ny) { return pad + ny * gh; }

    ctx.strokeStyle = '#111111';
    ctx.lineWidth = 1.3;
    ctx.strokeRect(pad, pad, gw, gh);

    ctx.strokeStyle = '#F1F5F9';
    ctx.lineWidth = 0.9;
    ctx.beginPath();
    for (var i = 0; i < nodes.length; i++) {
      var u = nodes[i];
      for (var j = 0; j < u.neighbors0.length; j++) {
        var vId = u.neighbors0[j];
        if (vId > i) {
          ctx.moveTo(px(u.x), py(u.y));
          ctx.lineTo(px(nodes[vId].x), py(nodes[vId].y));
        }
      }
    }
    ctx.stroke();

    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = '#CBD5E1';
    ctx.lineWidth = 1.15;
    ctx.beginPath();
    for (var h1 = 0; h1 < GRAPH.hubs.length; h1++) {
      var hu = nodes[GRAPH.hubs[h1]];
      for (var h2 = 0; h2 < hu.neighbors1.length; h2++) {
        var hvId = hu.neighbors1[h2];
        if (hvId > hu.id) {
          ctx.moveTo(px(hu.x), py(hu.y));
          ctx.lineTo(px(nodes[hvId].x), py(nodes[hvId].y));
        }
      }
    }
    ctx.stroke();
    ctx.restore();

    for (var pe = 0; pe < tr.pathEdges.length; pe++) {
      var edge = tr.pathEdges[pe];
      ctx.save();
      if (edge[0] === -1) {
        var dstN = nodes[edge[1]];
        ctx.setLineDash([3, 2.5]);
        ctx.strokeStyle = '#047857';
        ctx.lineWidth = 1.65;
        ctx.beginPath();
        ctx.moveTo(px(state.qx), py(state.qy));
        ctx.lineTo(px(dstN.x), py(dstN.y));
        ctx.stroke();
      } else {
        var aN = nodes[edge[0]];
        var bN = nodes[edge[1]];
        ctx.strokeStyle = state.strategy === 'hybrid_acorn' ? '#047857' : '#111111';
        ctx.lineWidth = 1.9;
        if (state.strategy === 'hybrid_acorn' && (aN.rankPct > sel || bN.rankPct > sel)) {
          ctx.setLineDash([4, 2.5]); // 2-hop bridge hop over restricted intermediate hub!
        }
        ctx.beginPath();
        ctx.moveTo(px(aN.x), py(aN.y));
        ctx.lineTo(px(bN.x), py(bN.y));
        ctx.stroke();
      }
      ctx.restore();
    }

    for (var ni = 0; ni < nodes.length; ni++) {
      var nd = nodes[ni];
      var x = px(nd.x);
      var y = py(nd.y);
      var permitted = nd.rankPct <= sel;
      var isRetrieved = tr.retrievedIds.indexOf(ni) !== -1;
      var isDropped = tr.postDroppedIds.indexOf(ni) !== -1;

      if (isRetrieved) {
        ctx.beginPath();
        ctx.arc(x, y, 7.6, 0, Math.PI * 2);
        ctx.fillStyle = '#ECFDF5';
        ctx.fill();
        ctx.strokeStyle = '#047857';
        ctx.lineWidth = 1.8;
        ctx.stroke();
      }

      if (permitted) {
        ctx.beginPath();
        ctx.arc(x, y, nd.isHub ? 5.0 : 4.2, 0, Math.PI * 2);
        ctx.fillStyle = isRetrieved ? '#047857' : '#1b76d2';
        ctx.fill();
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 1.1;
        ctx.stroke();
      } else {
        ctx.beginPath();
        ctx.arc(x, y, nd.isHub ? 4.4 : 3.1, 0, Math.PI * 2);
        ctx.fillStyle = '#FFFFFF';
        ctx.fill();
        ctx.strokeStyle = nd.isHub && state.strategy === 'naive_bitmask' ? '#D97706' : '#CBD5E1';
        ctx.lineWidth = nd.isHub ? 1.4 : 1.0;
        ctx.stroke();
      }

      if (isDropped) {
        ctx.strokeStyle = '#B91C1C';
        ctx.lineWidth = 1.9;
        ctx.beginPath();
        ctx.moveTo(x - 4.5, y - 4.5);
        ctx.lineTo(x + 4.5, y + 4.5);
        ctx.moveTo(x + 4.5, y - 4.5);
        ctx.lineTo(x - 4.5, y + 4.5);
        ctx.stroke();
      }
    }

    ctx.font = '10.5px Arial, Helvetica, sans-serif';
    ctx.textAlign = 'left';
    var ehText = 'Entry hub';
    var ehW = ctx.measureText(ehText).width + 8;
    var ehX = Math.max(pad + 4, px(nodes[0].x) - 4);
    var ehY = Math.max(pad + 3, py(nodes[0].y) - 21);
    ctx.fillStyle = 'rgba(255, 255, 255, 0.94)';
    ctx.strokeStyle = '#CBD5E1';
    ctx.lineWidth = 0.9;
    ctx.fillRect(ehX, ehY, ehW, 14);
    ctx.strokeRect(ehX, ehY, ehW, 14);
    ctx.fillStyle = '#111111';
    ctx.fillText(ehText, ehX + 4, ehY + 10.5);

    var qpx = px(state.qx);
    var qpy = py(state.qy);
    ctx.beginPath();
    ctx.arc(qpx, qpy, 6.5, 0, Math.PI * 2);
    ctx.fillStyle = '#111111';
    ctx.fill();
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 1.6;
    ctx.stroke();

    ctx.font = 'bold 11px Arial, Helvetica, sans-serif';
    var qqText = 'Query q';
    var qqW = ctx.measureText(qqText).width + 10;
    var qqX = Math.min(w - pad - qqW - 3, qpx + 9);
    var qqY = Math.max(pad + 3, qpy - 17);
    ctx.fillStyle = 'rgba(255, 255, 255, 0.95)';
    ctx.strokeStyle = '#111111';
    ctx.lineWidth = 1.0;
    ctx.fillRect(qqX, qqY, qqW, 15);
    ctx.strokeRect(qqX, qqY, qqW, 15);
    ctx.fillStyle = '#111111';
    ctx.fillText(qqText, qqX + 5, qqY + 11.2);

    var ky = h - 7;
    ctx.font = '10.5px Arial, Helvetica, sans-serif';
    ctx.fillStyle = '#1b76d2';
    ctx.fillText('\u25cf Permitted chunk', pad, ky);
    ctx.fillStyle = '#64748B';
    ctx.fillText('\u25cb Restricted vault', pad + 112, ky);
    ctx.fillStyle = '#B91C1C';
    ctx.fillText('\u2715 Post-filter drop', pad + 228, ky);
    ctx.fillStyle = '#047857';
    ctx.fillText('\u25ce Retrieved valid hit', pad + 340, ky);
  }

  /* ------------------------------------------------------------------------
     Pure-Vector ZLab Scene 2: Authorized Recall@10 vs. Log Selectivity Curve
     ------------------------------------------------------------------------ */
  function drawSelectivityCurveScene(ctx, w, h) {
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, w, h);

    var padL = 50;
    var padR = 126;
    var padT = 20;
    var padB = 42;
    var pw = w - padL - padR;
    var ph = h - padT - padB;

    var minLog = Math.log10(0.3);
    var maxLog = Math.log10(50.0);

    function xForSel(sPct) {
      var lv = Math.log10(Math.max(0.3, Math.min(50.0, sPct)));
      return padL + ((lv - minLog) / (maxLog - minLog)) * pw;
    }
    function yForRec(rPct) {
      var cl = Math.max(0, Math.min(100, rPct));
      return padT + (1 - cl / 100) * ph;
    }

    var xCliff = xForSel(2.0);
    ctx.fillStyle = '#FEF2F2';
    ctx.fillRect(padL, padT, xCliff - padL, ph);

    var yTicks = [0, 25, 50, 75, 100];
    ctx.font = '10.5px Arial, Helvetica, sans-serif';
    ctx.textAlign = 'right';
    for (var yi = 0; yi < yTicks.length; yi++) {
      var ty = yForRec(yTicks[yi]);
      ctx.save();
      ctx.setLineDash([3, 2.5]);
      ctx.strokeStyle = '#E2E8F0';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, ty);
      ctx.lineTo(padL + pw, ty);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = '#334155';
      ctx.fillText(yTicks[yi] + '%', padL - 6, ty + 3.5);
    }

    var xTicks = [0.3, 1, 3, 10, 30, 50];
    ctx.textAlign = 'center';
    for (var xi = 0; xi < xTicks.length; xi++) {
      var tx = xForSel(xTicks[xi]);
      ctx.fillStyle = '#334155';
      ctx.fillText(xTicks[xi] + '%', tx, padT + ph + 17);
    }
    ctx.fillStyle = '#111111';
    ctx.font = '11px Arial, Helvetica, sans-serif';
    ctx.fillText('Caller RBAC corpus selectivity (% permitted, log scale)', padL + pw * 0.5, h - 7);

    var series = [
      { key: 'hybrid_acorn', col: '#047857', dash: [], lbl: 'ACORN + SIMD' },
      { key: 'naive_bitmask', col: '#483e8c', dash: [4, 3], lbl: 'Naive bitmask' },
      { key: 'post_filter', col: '#B91C1C', dash: [2.5, 2.5], lbl: 'Post-filter ANN' }
    ];

    var endLbls = [];
    for (var si = 0; si < series.length; si++) {
      var sr = series[si];
      var isAct = sr.key === state.strategy;
      ctx.save();
      ctx.strokeStyle = sr.col;
      ctx.lineWidth = isAct ? 2.5 : 1.5;
      ctx.setLineDash(sr.dash);
      ctx.beginPath();
      var lastR = 0;
      for (var step = 0; step <= 64; step++) {
        var sVal = Math.pow(10, minLog + (step / 64) * (maxLog - minLog));
        var rVal = eval10MShardMetrics(sr.key, sVal, state.efSearch).recallPct;
        lastR = rVal;
        var px = xForSel(sVal);
        var py = yForRec(rVal);
        if (step === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
      var curAtSel = eval10MShardMetrics(sr.key, state.selPct, state.efSearch).recallPct;
      endLbls.push({ y: yForRec(lastR), text: sr.lbl + ' (' + curAtSel.toFixed(0) + '%)', col: sr.col, bold: isAct });
    }

    ctx.strokeStyle = '#111111';
    ctx.lineWidth = 1.35;
    ctx.strokeRect(padL, padT, pw, ph);

    // Opaque pill label at mid-height of rose cliff zone (y=56% recall) where zero curves intersect!
    var cliffTxt = '<2% contractor cliff';
    ctx.font = '10px Arial, Helvetica, sans-serif';
    var ctw = ctx.measureText(cliffTxt).width + 10;
    var cly = padT + ph * 0.44;
    ctx.fillStyle = 'rgba(254, 242, 242, 0.94)';
    ctx.fillRect(padL + 5, cly - 12, ctw, 17);
    ctx.strokeStyle = '#FECACA';
    ctx.lineWidth = 1;
    ctx.strokeRect(padL + 5, cly - 12, ctw, 17);
    ctx.fillStyle = '#991B1B';
    ctx.textAlign = 'left';
    ctx.fillText(cliffTxt, padL + 10, cly);

    endLbls.sort(function (a, b) { return a.y - b.y; });
    for (var li = 1; li < endLbls.length; li++) {
      if (endLbls[li].y - endLbls[li - 1].y < 15) endLbls[li].y = endLbls[li - 1].y + 15;
    }
    ctx.textAlign = 'left';
    for (var eli = 0; eli < endLbls.length; eli++) {
      ctx.font = endLbls[eli].bold ? 'bold 10.5px Arial, Helvetica, sans-serif' : '10.5px Arial, Helvetica, sans-serif';
      ctx.fillStyle = endLbls[eli].col;
      ctx.fillText(endLbls[eli].text, padL + pw + 7, endLbls[eli].y + 3.5);
    }

    var cx = xForSel(state.selPct);
    var cy = yForRec(state.sim.shard.recallPct);
    ctx.strokeStyle = '#111111';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(cx, padT);
    ctx.lineTo(cx, padT + ph);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(cx, cy, 5.2, 0, Math.PI * 2);
    ctx.fillStyle = '#C2410C';
    ctx.fill();
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 1.4;
    ctx.stroke();
  }

  /* ------------------------------------------------------------------------
     Pure-Vector ZLab Scene 3: Multi-Tenant Prompt Ordering & KV Prefix Isolation
     ------------------------------------------------------------------------ */
  function drawKvIsolationScene(ctx, w, h) {
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, w, h);

    function drawBlock(x, y, bw, bh, title, sub, bg, borderCol, textCol, isResult) {
      ctx.fillStyle = bg;
      ctx.strokeStyle = borderCol;
      ctx.lineWidth = 1.4;
      ctx.fillRect(x, y, bw, bh);
      ctx.strokeRect(x, y, bw, bh);

      ctx.fillStyle = textCol || '#111111';
      ctx.font = isResult ? 'bold 11px Arial, Helvetica, sans-serif' : '11px Arial, Helvetica, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(title, x + bw * 0.5, y + 20);
      ctx.font = '10.5px Arial, Helvetica, sans-serif';
      ctx.fillStyle = '#334155';
      ctx.fillText(sub, x + bw * 0.5, y + 37);
    }

    function drawArrow(x1, x2, y) {
      ctx.strokeStyle = '#111111';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(x1, y);
      ctx.lineTo(x2, y);
      ctx.stroke();
      ctx.fillStyle = '#111111';
      ctx.beginPath();
      ctx.moveTo(x2, y);
      ctx.lineTo(x2 - 6, y - 3.2);
      ctx.lineTo(x2 - 6, y + 3.2);
      ctx.closePath();
      ctx.fill();
    }

    var row1Y = 30;
    var row2Y = 126;
    var bh = 48;
    var isTopActive = state.promptMode === 'acl_token0';
    var isUnsalted = state.promptMode === 'unsalted_shared';

    ctx.textAlign = 'left';
    ctx.font = isTopActive ? 'bold 11.5px Arial, Helvetica, sans-serif' : '11px Arial, Helvetica, sans-serif';
    ctx.fillStyle = isTopActive ? '#991B1B' : '#475569';
    ctx.fillText('Anti-pattern: Dynamic user RBAC header at token 0 -> invalidates every downstream KV block hash (0% CoW prefix hit, 242 ms TTFT)', 18, row1Y - 9);

    drawBlock(18, row1Y, 195, bh, 'Blocks 0..3: User RBAC JWT', 'Unique per caller -> hash miss', '#FEF2F2', '#B91C1C', '#991B1B', false);
    drawArrow(215, 237, row1Y + bh * 0.5);
    drawBlock(239, row1Y, 315, bh, 'Blocks 4..259: 4,096-tok System & MCP Tools', 'Forced re-prefill (0% CoW reuse)', '#FFFBEB', '#B45309', '#92400E', false);
    drawArrow(556, 578, row1Y + bh * 0.5);
    drawBlock(580, row1Y, 245, bh, 'Blocks 260..340: Retrieved Chunks', 'Recomputed per request', '#FFFFFF', '#111111', '#111111', false);
    drawArrow(827, 849, row1Y + bh * 0.5);
    drawBlock(851, row1Y, 228, bh, 'Result: 242 ms TTFT', '4.3x slower prefill (+186 ms)', '#FEF2F2', '#B91C1C', '#991B1B', true);

    ctx.textAlign = 'left';
    ctx.font = !isTopActive ? 'bold 11.5px Arial, Helvetica, sans-serif' : '11px Arial, Helvetica, sans-serif';
    ctx.fillStyle = isUnsalted ? '#991B1B' : '#065F46';
    ctx.fillText(
      isUnsalted
        ? 'Hazard mode selected: Unsalted global KV cache exposes a 49 ms vs 242 ms TTFT timing existence oracle across RBAC roles!'
        : 'Production blueprint: Immutable system + MCP tool schemas at token 0 (CoW ref_count = N) -> tenant-salted ACL chunk blocks (56 ms TTFT)',
      18, row2Y - 9
    );

    drawBlock(18, row2Y, 330, bh, 'Blocks 0..255: Immutable System + MCP Tools', '100% shared CoW prefix (78% prefill saved)', '#EFF6FF', '#111111', '#1b76d2', false);
    drawArrow(350, 372, row2Y + bh * 0.5);
    drawBlock(
      374, row2Y, 280, bh,
      isUnsalted ? 'Unsalted RAG KV Blocks (unsafe!)' : 'Salted RAG Blocks: H(tenant, acl_epoch)',
      isUnsalted ? 'Cross-tenant timing/cache leak!' : 'Zero cross-tenant KV block sharing',
      isUnsalted ? '#FEF2F2' : '#ECFDF5',
      isUnsalted ? '#B91C1C' : '#047857',
      isUnsalted ? '#991B1B' : '#065F46',
      false
    );
    drawArrow(656, 678, row2Y + bh * 0.5);
    drawBlock(680, row2Y, 150, bh, 'Caller Query q', 'Appended at tail', '#FFFFFF', '#111111', '#111111', false);
    drawArrow(832, 850, row2Y + bh * 0.5);
    drawBlock(
      851, row2Y, 228, bh,
      isUnsalted ? '49 ms (Policy Violation)' : 'Result: 56 ms TTFT',
      isUnsalted ? 'Fails SOC-2 isolation audit' : '4.3x faster TTFT, 0 tenant bleed',
      isUnsalted ? '#FEF2F2' : '#ECFDF5',
      isUnsalted ? '#B91C1C' : '#047857',
      isUnsalted ? '#991B1B' : '#065F46',
      true
    );
  }

  function updateHud() {
    var tr = state.sim.graph;
    var sh = state.sim.shard;
    var kv = state.sim.kv;

    var selText = state.selPct < 10 ? state.selPct.toFixed(1) + '%' : Math.round(state.selPct) + '%';
    dom.selectivityVal.textContent = selText + ' access';
    dom.efVal.textContent = 'ef = ' + state.efSearch;
    syncRangeVars(dom.selectivityRange, selText + ' corpus access');
    syncRangeVars(dom.efRange, 'efSearch ' + state.efSearch);

    dom.metricRecall.textContent = sh.recallPct.toFixed(1) + '%';
    dom.metricRecall.className = 'ds-stat-value ' + (sh.recallPct >= 90 ? 'stat-tone-good' : (sh.recallPct >= 60 ? 'stat-tone-warn' : 'stat-tone-bad'));
    var estHits = Math.round(sh.recallPct / 10);
    dom.metricSurviving.textContent = '~' + estHits + ' of 10 authorized chunks recovered';

    dom.metricRetLat.textContent = sh.p99Ms.toFixed(1) + ' ms';
    dom.metricRetLat.className = 'ds-stat-value ' + (sh.p99Ms <= 12 ? 'stat-tone-good' : (sh.p99Ms <= 22 ? 'stat-tone-warn' : 'stat-tone-bad'));
    dom.metricPlanner.textContent = tr.plannerMode;

    dom.metricKvHit.textContent = kv.hitPct.toFixed(0) + '%';
    dom.metricKvHit.className = 'ds-stat-value ' + (kv.hitPct >= 60 && state.promptMode !== 'unsalted_shared' ? 'stat-tone-good' : 'stat-tone-warn');
    dom.metricTtft.textContent = 'Prefill TTFT: ' + kv.ttftMs + ' ms';

    dom.metricSec.textContent = kv.secLabel;
    dom.metricSec.className = 'ds-stat-value ' + kv.secTone;
    dom.metricSecSub.textContent = kv.secSub;

    dom.curveMeta.textContent = 'Caller access: ' + selText + ' (' + Math.round(state.selPct * 100000).toLocaleString() + ' / 10M chunks)';

    syncTourButtons();
    updateDynamicNarrative();

    var topDocTitles = tr.retrievedIds.slice(0, 3).map(function (id) { return GRAPH.nodes[id].title; });
    dom.inspectorTitle.textContent =
      tr.plannerMode + ' -> ' + sh.recallPct.toFixed(1) + '% Recall@10 (' + sh.p99Ms.toFixed(1) + ' ms p99)';
    dom.inspectorSub.textContent = topDocTitles.length > 0
      ? ('Authorized slate sample: ' + topDocTitles.join(' | '))
      : '0 authorized documents survived post-filtering! Global top-K hit restricted M&A and SOC-2 vault chunks and dropped every result.';

    dom.inspectorBox.textContent =
      'Visual 2D subgraph audit: ' + tr.retrievedIds.length + '/5 local authorized hits found' +
      (tr.postDroppedIds.length > 0 ? (' (' + tr.postDroppedIds.length + ' restricted vault hits blocked)') : '') + '.';
    var ok = sh.recallPct >= 90 && state.promptMode === 'canonical_salted';
    dom.inspectorBox.style.backgroundColor = ok ? '#ECFDF5' : (sh.recallPct < 50 || state.promptMode === 'unsalted_shared' ? '#FEF2F2' : '#FFFBEB');
    dom.inspectorBox.style.borderColor = ok ? '#A7F3D0' : (sh.recallPct < 50 || state.promptMode === 'unsalted_shared' ? '#FECACA' : '#FDE68A');
    dom.inspectorBox.style.color = ok ? '#065F46' : (sh.recallPct < 50 || state.promptMode === 'unsalted_shared' ? '#991B1B' : '#92400E');
  }

  function renderAll() {
    recomputeAll();
    updateHud();

    var s1 = prepCanvas(dom.graphCanvas, 540, 325);
    drawGraphScene(s1.ctx, s1.w, s1.h);

    var s2 = prepCanvas(dom.curveCanvas, 540, 325);
    drawSelectivityCurveScene(s2.ctx, s2.w, s2.h);

    var s3 = prepCanvas(dom.kvCanvas, 1100, 215);
    drawKvIsolationScene(s3.ctx, s3.w, s3.h);
  }

  function syncControlsFromState() {
    dom.strategySelect.value = state.strategy;
    dom.selectivityRange.value = String(selectivityToSlider(state.selPct));
    dom.efRange.value = String(state.efSearch);
    dom.promptSelect.value = state.promptMode;
  }

  function applyStep(stepNum) {
    state.activeStep = stepNum;
    state.qx = 0.80;
    state.qy = 0.73;

    if (stepNum === 1) {
      state.strategy = 'post_filter';
      state.selPct = 1.5;
      state.efSearch = 32;
      state.promptMode = 'canonical_salted';
    } else if (stepNum === 2) {
      state.strategy = 'naive_bitmask';
      state.selPct = 1.5;
      state.efSearch = 32;
      state.promptMode = 'canonical_salted';
    } else if (stepNum === 3) {
      state.strategy = 'hybrid_acorn';
      state.selPct = 1.5;
      state.efSearch = 32;
      state.promptMode = 'canonical_salted';
    } else if (stepNum === 4) {
      state.strategy = 'hybrid_acorn';
      state.selPct = 5.0;
      state.efSearch = 32;
      state.promptMode = 'acl_token0';
    }

    syncControlsFromState();
    renderAll();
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
    drawFn(c, sceneW, sceneH);
    c.restore();
  }

  function drawSocialFrame(c, W, H) {
    if (!state.sim) recomputeAll();
    var sh = state.sim.shard;
    var kv = state.sim.kv;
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
    c.fillText('Sculpting Intelligence by Afterdays - Multi-Tenant Enterprise Search & RAG', pad, 31);

    c.fillStyle = '#475569';
    c.font = '13px Arial, Helvetica, sans-serif';
    c.textAlign = 'right';
    c.fillText('RBAC Selectivity: ' + state.selPct.toFixed(1) + '% (efSearch = ' + state.efSearch + ')', LW - pad, 31, LW * 0.45);
    c.textAlign = 'left';

    c.fillStyle = '#0F172A';
    c.font = 'bold ' + (isPortrait ? '27px' : '29px') + ' Arial, Helvetica, sans-serif';
    c.fillText('Enterprise RAG: ACL-Filtered HNSW & KV Prefix-Cache Lab', pad, 62);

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
      { k: 'Authorized Recall@10', v: sh.recallPct.toFixed(1) + '%', col: sh.recallPct >= 90 ? '#047857' : '#B91C1C' },
      { k: 'Retrieval p99 latency', v: sh.p99Ms.toFixed(1) + ' ms', col: '#0F172A' },
      { k: 'CoW KV prefix reuse', v: kv.hitPct.toFixed(0) + '% (' + kv.ttftMs + ' ms)', col: kv.hitPct >= 60 && state.promptMode !== 'unsalted_shared' ? '#047857' : '#B45309' },
      { k: 'Tenant isolation status', v: kv.secLabel, col: kv.secHex }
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
      drawExportSubpanel(c, pad, 180, contentW, 396, '(a) 2D HNSW Graph Traversal Under RBAC Selectivity', state.sim.graph.plannerMode, 740, 295, drawGraphScene);
      drawExportSubpanel(c, pad, 592, contentW, 396, '(b) Authorized Recall@10 Across Corpus Selectivity', dom.curveMeta.textContent, 740, 295, drawSelectivityCurveScene);
      drawExportSubpanel(c, pad, 1004, contentW, 290, '(c) Multi-Tenant Prompt Ordering & KV Prefix Isolation', kv.ttftMs + ' ms TTFT', 1100, 215, drawKvIsolationScene);
    } else {
      var gap = 16;
      var halfW = (contentW - gap) * 0.5;
      drawExportSubpanel(c, pad, 178, halfW, 398, '(a) 2D HNSW Graph Traversal Under RBAC Selectivity', state.sim.graph.plannerMode, 540, 325, drawGraphScene);
      drawExportSubpanel(c, pad + halfW + gap, 178, halfW, 398, '(b) Authorized Recall@10 Across Corpus Selectivity (0.3% -> 50%)', 'Log selectivity', 540, 325, drawSelectivityCurveScene);
      drawExportSubpanel(c, pad, 590, contentW, 260, '(c) Multi-Tenant Prompt Block Ordering & PagedAttention KV Prefix Isolation', kv.ttftMs + ' ms prefill TTFT', 1100, 215, drawKvIsolationScene);
    }

    c.textBaseline = 'alphabetic';
    c.fillStyle = '#475569';
    c.font = '13.5px Arial, Helvetica, sans-serif';
    c.textAlign = 'left';
    c.fillText('rishabhmisra.github.io/labs/acl-rag-hnsw-explorer/', pad, LH - 16);
    c.fillStyle = '#0F172A';
    c.font = 'bold 13.5px Arial, Helvetica, sans-serif';
    c.textAlign = 'right';
    c.fillText('Rishabh Misra - Sculpting Intelligence by Afterdays', LW - pad, LH - 16);
    c.restore();
  }

  function buildShareSummary() {
    var sh = state.sim.shard;
    var kv = state.sim.kv;
    var url = new URL(window.location.href);
    url.searchParams.set('strat', state.strategy);
    url.searchParams.set('sel', state.selPct.toFixed(1));
    url.searchParams.set('ef', String(state.efSearch));
    url.searchParams.set('prompt', state.promptMode);
    url.searchParams.delete('record');

    return [
      'Enterprise RAG ACL-Filtered HNSW & KV Isolation Simulation',
      '- Caller RBAC selectivity: ' + state.selPct.toFixed(1) + '% of 10M-chunk shard (efSearch = ' + state.efSearch + ')',
      '- Retrieval planner: ' + state.sim.graph.plannerMode + ' -> ' + sh.recallPct.toFixed(1) + '% Recall@10 @ ' + sh.p99Ms.toFixed(1) + ' ms p99',
      '- Prompt KV isolation: ' + kv.hitPct.toFixed(0) + '% CoW prefix reuse, ' + kv.ttftMs + ' ms prefill TTFT (' + kv.secLabel + ')',
      'Interactive lab: ' + url.toString()
    ].join('\n');
  }

  function downloadPng() {
    var out = document.createElement('canvas');
    out.width = 2400;
    out.height = 1350;
    drawSocialFrame(out.getContext('2d'), 2400, 1350);
    var a = document.createElement('a');
    a.download = 'enterprise-rag-acl-hnsw-' + state.strategy + '.png';
    a.href = out.toDataURL('image/png');
    a.click();
  }

  function runGuided20sRecording(doneCb) {
    var timers = [];
    applyStep(1);
    timers.push(setTimeout(function () { applyStep(2); }, 5000));
    timers.push(setTimeout(function () { applyStep(3); }, 10000));
    timers.push(setTimeout(function () { applyStep(4); }, 14500));
    timers.push(setTimeout(function () {
      state.promptMode = 'canonical_salted';
      dom.promptSelect.value = 'canonical_salted';
      renderAll();
    }, 17400));
    timers.push(setTimeout(doneCb, 20000));
    return function cleanup() {
      for (var i = 0; i < timers.length; i++) clearTimeout(timers[i]);
    };
  }

  /* ------------------------------------------------------------------------
     Interactive Events & Canvas Pointer Scrubbing
     ------------------------------------------------------------------------ */
  for (var si = 0; si < dom.stepBtns.length; si++) {
    (function (stepNum) {
      if (dom.stepBtns[stepNum - 1]) {
        dom.stepBtns[stepNum - 1].addEventListener('click', function () { applyStep(stepNum); });
      }
    })(si + 1);
  }
  dom.quickFixBtn.addEventListener('click', function () { applyStep(3); });

  dom.relocateQueryBtn.addEventListener('click', function () {
    state.activeStep = 0;
    state.presetIdx = (state.presetIdx + 1) % QUERY_PRESETS.length;
    state.qx = QUERY_PRESETS[state.presetIdx].x;
    state.qy = QUERY_PRESETS[state.presetIdx].y;
    renderAll();
  });

  dom.togglePromptBtn.addEventListener('click', function () {
    state.promptMode = state.promptMode === 'canonical_salted' ? 'acl_token0' : 'canonical_salted';
    dom.promptSelect.value = state.promptMode;
    renderAll();
  });

  dom.strategySelect.addEventListener('change', function () { state.activeStep = 0; state.strategy = dom.strategySelect.value; renderAll(); });
  dom.selectivityRange.addEventListener('input', function () {
    state.activeStep = 0;
    state.selPct = sliderToSelectivity(parseFloat(dom.selectivityRange.value) || 0);
    renderAll();
  });
  dom.efRange.addEventListener('input', function () { state.activeStep = 0; state.efSearch = parseInt(dom.efRange.value, 10) || 32; renderAll(); });
  dom.promptSelect.addEventListener('change', function () { state.activeStep = 0; state.promptMode = dom.promptSelect.value; renderAll(); });

  var draggingGraph = false;
  function moveQueryFromEvent(e) {
    var rect = dom.graphCanvas.getBoundingClientRect();
    var vx = ((e.clientX - rect.left) / rect.width) * 540;
    var vy = ((e.clientY - rect.top) / rect.height) * 325;
    state.activeStep = 0;
    state.qx = Math.max(0.06, Math.min(0.94, (vx - 16) / (540 - 32)));
    state.qy = Math.max(0.08, Math.min(0.92, (vy - 16) / (325 - 50)));
    renderAll();
  }
  dom.graphCanvas.addEventListener('pointerdown', function (e) { draggingGraph = true; moveQueryFromEvent(e); });

  var draggingCurve = false;
  function scrubSelFromEvent(e) {
    var rect = dom.curveCanvas.getBoundingClientRect();
    var vx = ((e.clientX - rect.left) / rect.width) * 540;
    var frac = Math.max(0, Math.min(1, (vx - 50) / (540 - 50 - 126)));
    state.activeStep = 0;
    state.selPct = sliderToSelectivity(frac * 100);
    dom.selectivityRange.value = String(Math.round(frac * 100));
    renderAll();
  }
  dom.curveCanvas.addEventListener('pointerdown', function (e) { draggingCurve = true; scrubSelFromEvent(e); });

  window.addEventListener('pointermove', function (e) {
    if (draggingGraph) moveQueryFromEvent(e);
    if (draggingCurve) scrubSelFromEvent(e);
  });
  window.addEventListener('pointerup', function () {
    draggingGraph = false;
    draggingCurve = false;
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
  dom.downloadPngBtn.addEventListener('click', downloadPng);

  var qp = new URLSearchParams(window.location.search);
  var hasUrl = false;
  if (qp.get('strat') && (qp.get('strat') === 'post_filter' || qp.get('strat') === 'naive_bitmask' || qp.get('strat') === 'hybrid_acorn')) {
    state.strategy = qp.get('strat');
    hasUrl = true;
  }
  if (qp.get('sel')) {
    state.selPct = Math.max(0.3, Math.min(50.0, parseFloat(qp.get('sel')) || 1.5));
    hasUrl = true;
  }
  if (qp.get('ef')) {
    state.efSearch = Math.max(16, Math.min(128, parseInt(qp.get('ef'), 10) || 32));
    hasUrl = true;
  }
  if (qp.get('prompt') && (qp.get('prompt') === 'canonical_salted' || qp.get('prompt') === 'acl_token0' || qp.get('prompt') === 'unsalted_shared')) {
    state.promptMode = qp.get('prompt');
    hasUrl = true;
  }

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
      filePrefix: 'enterprise-rag-acl-hnsw',
      drawFrame: drawSocialFrame,
      runGuidedScript: runGuided20sRecording
    });
  }

  if (hasUrl) {
    state.activeStep = 0;
    syncControlsFromState();
    renderAll();
  } else {
    applyStep(1);
  }
})();
