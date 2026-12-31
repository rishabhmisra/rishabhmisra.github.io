/* ==========================================================================
   Lab 01: Semantic-ID, Prefix-Trie & Catalog-Drift Explorer
   Princeton ZLab Figure Standard + Zero-Knowledge 4-Step Guided Tour + 60-FPS Recorder
   ========================================================================== */
(function () {
  'use strict';

  var DATA_URL = '/assets/labs/driftsid_live_sample.json';

  // ZLab deliberate colorblind-safe academic palette (#047857, #1b76d2, #483e8c, #dc8969)
  var TOKENIZER_META = {
    srq_vae: {
      label: 'SRQ-VAE',
      fullLabel: 'SRQ-VAE (SIGER)',
      color: '#047857',
      orthNote: 'Orthogonal projection decouples levels'
    },
    rq_vae: {
      label: 'RQ-VAE',
      fullLabel: 'Vanilla RQ-VAE',
      color: '#1b76d2',
      orthNote: 'Inter-level residual collinearity'
    },
    rq_kmeans: {
      label: 'RQ-KMeans',
      fullLabel: 'RQ-KMeans',
      color: '#483e8c',
      orthNote: 'Greedy Euclidean centroid residuals'
    },
    hybrid_sid: {
      label: 'Hybrid-SID',
      fullLabel: 'Hybrid Collab-SID',
      color: '#C2410C',
      orthNote: 'L1-L2 content + L3 spectral graph'
    }
  };

  var DOMAIN_LABELS = {
    knowledge: 'Knowledge (OpenAlex AI)',
    fashion: 'Fashion (ModCloth / RTR)',
    media: 'Media (IMDb Films & Series)'
  };

  var NODE_PALETTE = [
    '#1b76d2', '#047857', '#483e8c', '#C2410C',
    '#334155', '#0369A1', '#0F766E', '#B45309'
  ];

  var prefersReducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  var state = {
    data: null,
    domain: 'knowledge',
    tokenizer: 'srq_vae',
    policy: 'frozenT4',
    window: 4,
    selectedItemIndex: 36, // BERT head item by default for Step 1!
    activeTourStep: 1,
    hasUrlParams: false,
    customQuery: '',
    customItem: null,
    decodeMode: 'trie',
    yaw: 0.54,
    pitch: 0.24,
    autoOrbit: !prefersReducedMotion,
    isDraggingOrbit: false,
    dragStartX: 0,
    dragStartY: 0,
    timelineTimer: null,
    isStageVisible: true,
    animPhase: 0,
    lastFrameTs: 0,
    projectedPoints: []
  };

  var dom = {
    stageWrap: document.getElementById('sidStageWrap'),
    tourBtns: [
      document.getElementById('tourStep1'),
      document.getElementById('tourStep2'),
      document.getElementById('tourStep3'),
      document.getElementById('tourStep4')
    ],
    narrativeTitle: document.getElementById('sidNarrativeTitle'),
    narrativeText: document.getElementById('sidNarrativeText'),
    narrativeActionWrap: document.getElementById('sidNarrativeActionWrap'),
    fixJointBtn: document.getElementById('sidFixJointBtn'),
    domainSelect: document.getElementById('sidDomainSelect'),
    tokenizerSelect: document.getElementById('sidTokenizerSelect'),
    policySelect: document.getElementById('sidPolicySelect'),
    windowRange: document.getElementById('sidWindowRange'),
    windowLabel: document.getElementById('sidWindowLabel'),
    itemSelect: document.getElementById('sidItemSelect'),
    customInput: document.getElementById('sidCustomInput'),
    clearCustomBtn: document.getElementById('sidClearCustomBtn'),
    customBadge: document.getElementById('sidCustomBadge'),
    playTimelineBtn: document.getElementById('sidPlayTimelineBtn'),
    decodeModeBtn: document.getElementById('sidDecodeModeBtn'),
    pauseMotionBtn: document.getElementById('sidPauseMotionBtn'),
    manifoldCanvas: document.getElementById('sidManifoldCanvas'),
    trieCanvas: document.getElementById('sidTrieCanvas'),
    curveCanvas: document.getElementById('sidCurveCanvas'),
    trieStatusInline: document.getElementById('sidTrieStatusInline'),
    metricSidCode: document.getElementById('metricSidCode'),
    metricMutationNote: document.getElementById('metricMutationNote'),
    metricWinTag: document.getElementById('metricWinTag'),
    metricCollPct: document.getElementById('metricCollPct'),
    metricDriftDelta: document.getElementById('metricDriftDelta'),
    metricCosOrth: document.getElementById('metricCosOrth'),
    metricOrthSub: document.getElementById('metricOrthSub'),
    metricLifecycleImpact: document.getElementById('metricLifecycleImpact'),
    metricLatencySub: document.getElementById('metricLatencySub'),
    inspectorItemMeta: document.getElementById('inspectorItemMeta'),
    inspectorItemTitle: document.getElementById('inspectorItemTitle'),
    inspectorItemSnippet: document.getElementById('inspectorItemSnippet'),
    inspectorCollisionBox: document.getElementById('inspectorCollisionBox'),
    shareBtn: document.getElementById('sidShareBtn'),
    shareDialog: document.getElementById('sidShareDialog'),
    closeDialogBtn: document.getElementById('sidCloseDialogBtn'),
    shareText: document.getElementById('sidShareText'),
    copyLinkBtn: document.getElementById('sidCopyLinkBtn'),
    downloadPngBtn: document.getElementById('sidDownloadPngBtn'),
    modalRecordBtn: document.getElementById('sidModalRecordBtn'),
    recBar: document.getElementById('sidRecorderBar'),
    recStatus: document.getElementById('sidRecStatus'),
    recAspect: document.getElementById('sidRecAspect'),
    recGuidedBtn: document.getElementById('sidRecGuidedBtn'),
    recManualBtn: document.getElementById('sidRecManualBtn')
  };

  if (!dom.manifoldCanvas || !dom.trieCanvas || !dom.curveCanvas) return;

  function pad2(n) {
    var s = String(Math.max(0, n | 0));
    return s.length < 2 ? '0' + s : s;
  }

  function formatSid(arr) {
    if (!arr || arr.length < 3) return '[--, --, --]';
    return '[' + pad2(arr[0]) + ', ' + pad2(arr[1]) + ', ' + pad2(arr[2]) + ']';
  }

  function sidKey(arr) {
    return arr[0] + '-' + arr[1] + '-' + arr[2];
  }

  function hashStr(str, seed) {
    var h = (seed || 2166136261) >>> 0;
    for (var i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  }

  function syncSliderCss(input) {
    if (!input) return;
    var min = Number(input.min || 4);
    var max = Number(input.max || 12);
    var val = Number(input.value || 4);
    input.style.setProperty('--attr-min', String(min));
    input.style.setProperty('--attr-max', String(max));
    input.style.setProperty('--control-value', String(val));
    var tag = val === 4 ? 'T4 (Freeze)' : (val === 12 ? 'T12 (Peak Churn)' : 'T' + val + ' (+' + (val - 4) + 'w)');
    input.setAttribute('aria-valuetext', 'Window ' + tag);
    if (dom.windowLabel) dom.windowLabel.textContent = tag;
  }

  function parseQueryState() {
    var params = new URLSearchParams(window.location.search);
    if (params.has('domain') || params.has('tok') || params.has('policy') || params.has('w') || params.has('item') || params.has('q')) {
      state.hasUrlParams = true;
      state.activeTourStep = 0;
    }
    var d = params.get('domain');
    if (d && DOMAIN_LABELS[d]) state.domain = d;
    var t = params.get('tok');
    if (t && TOKENIZER_META[t]) state.tokenizer = t;
    var p = params.get('policy');
    if (p === 'frozenT4' || p === 'naiveT8' || p === 'jointT8') state.policy = p;
    var w = parseInt(params.get('w') || '', 10);
    if (!isNaN(w) && w >= 4 && w <= 12) state.window = w;
    var idx = parseInt(params.get('item') || '', 10);
    if (!isNaN(idx) && idx >= 0) state.selectedItemIndex = idx;
    var dec = params.get('dec');
    if (dec === 'mtp' || dec === 'trie') state.decodeMode = dec;
    var q = params.get('q');
    if (q && q.trim()) state.customQuery = q.trim().slice(0, 110);
  }

  function buildShareUrl() {
    var url = new URL(window.location.href);
    url.searchParams.delete('record');
    url.searchParams.set('domain', state.domain);
    url.searchParams.set('tok', state.tokenizer);
    url.searchParams.set('policy', state.policy);
    url.searchParams.set('w', String(state.window));
    url.searchParams.set('dec', state.decodeMode);
    if (state.customQuery) {
      url.searchParams.set('q', state.customQuery);
      url.searchParams.delete('item');
    } else {
      url.searchParams.set('item', String(state.selectedItemIndex));
      url.searchParams.delete('q');
    }
    return url.toString();
  }

  function findItemIndexBySubstring(substr) {
    if (!state.data) return 0;
    var items = state.data.domains[state.domain].sample_items;
    var low = substr.toLowerCase();
    for (var i = 0; i < items.length; i++) {
      if (items[i].title.toLowerCase().indexOf(low) !== -1) return i;
    }
    return 0;
  }

  function syncTourHighlight() {
    for (var i = 0; i < dom.tourBtns.length; i++) {
      var btn = dom.tourBtns[i];
      if (!btn) continue;
      var act = state.activeTourStep === (i + 1);
      btn.classList.toggle('is-active', act);
      btn.setAttribute('aria-pressed', act ? 'true' : 'false');
    }
  }

  function updateNarrativeBanner() {
    if (!state.data || !dom.narrativeTitle || !dom.narrativeText) return;
    var activeItem = getActiveItem();
    var activeSid = getItemSid(activeItem);
    var frozenSid = getItemSid(activeItem, 'frozenT4');
    var useRefit = isUsingRefitCodes();
    var mutated = useRefit && sidKey(frozenSid) !== sidKey(activeSid);
    dom.narrativeActionWrap.hidden = !(state.policy === 'naiveT8' && state.window >= 8);

    if (state.activeTourStep === 1) {
      dom.narrativeTitle.textContent = 'Step 1: Replacing 5,191 atomic IDs with a 3-hop Semantic ID ' + formatSid(activeSid);
      dom.narrativeText.textContent = 'Figure (a) projects item embeddings in 3D and quantizes "' + activeItem.title.slice(0, 48) + '..." in 3 chained hops. Figure (b) constrains beam search to the in-stock Prefix Trie so the model never predicts an invalid or out-of-stock ID.';
    } else if (state.activeTourStep === 2) {
      dom.narrativeTitle.textContent = 'Step 2: Catalog churn from T4 to T' + state.window + ' (' + dom.metricCollPct.textContent + ' cumulative collisions)';
      dom.narrativeText.textContent = 'As 2,877 new post-cutoff papers arrive between T5 and T12, solid dots populate Figure (a) and collision rates climb in Figure (c). Notice SRQ-VAE (green curve) stays lowest because orthogonal projection prevents level collapse.';
    } else if (state.activeTourStep === 3) {
      dom.narrativeTitle.textContent = 'Step 3: Why naive mid-stream codebook refits break frozen recommenders (' + dom.metricLifecycleImpact.textContent + ')';
      dom.narrativeText.textContent = 'Refitting the codebook at T8 lowered collisions slightly, yet mutated "' + activeItem.title.slice(0, 44) + '..." from ' + formatSid(frozenSid) + ' to ' + formatSid(activeSid) + '. Because the sequence ranker still expects the old T4 tuple, accuracy collapses unless you run a joint refresh.';
    } else if (state.activeTourStep === 4 || state.customQuery) {
      dom.narrativeTitle.textContent = 'Step 4: Zero-interaction Day-0 cold item quantized into ' + formatSid(activeSid);
      dom.narrativeText.textContent = 'With zero historical clicks, "' + activeItem.title.slice(0, 52) + '" maps onto coarse prefix [' + pad2(activeSid[0]) + ', ' + pad2(activeSid[1]) + '] from content features alone (beating atomic IDs). Per arXiv:2612.42339, pair generative SIDs (2.1x head/repeat win) with continuous Dense-SASRec ANN for sub-1M Day-0 recall.';
    } else if (state.policy === 'jointT8' && state.window >= 8) {
      dom.narrativeTitle.textContent = 'Joint T8 codebook + warm-start ranker refresh (' + dom.metricLifecycleImpact.textContent + ')';
      dom.narrativeText.textContent = 'Pairing the T8 codebook refit with a warm-start sequence-model refresh aligns the ranker with updated token tuples and recovers full downstream ranking accuracy.';
    } else {
      dom.narrativeTitle.textContent = DOMAIN_LABELS[state.domain] + ' - ' + TOKENIZER_META[state.tokenizer].fullLabel + ' @ T' + state.window;
      dom.narrativeText.textContent = 'Inspecting "' + activeItem.title.slice(0, 54) + '" -> ' + formatSid(activeSid) + (mutated ? ' (mutated from T4 ' + formatSid(frozenSid) + ').' : '. Click any dot in (a) or drag (c) to scrub time.');
    }
  }

  function applyTourStep(stepNum) {
    if (!state.data) return;
    stopTimelinePlayback();
    state.activeTourStep = stepNum;
    syncTourHighlight();

    if (stepNum === 1) {
      state.domain = 'knowledge';
      state.tokenizer = 'srq_vae';
      state.policy = 'frozenT4';
      state.window = 4;
      state.customQuery = '';
      populateItemDropdown();
      state.selectedItemIndex = findItemIndexBySubstring('BERT:');
    } else if (stepNum === 2) {
      state.domain = 'knowledge';
      state.tokenizer = 'srq_vae';
      state.policy = 'frozenT4';
      state.window = 4;
      state.customQuery = '';
      populateItemDropdown();
      state.selectedItemIndex = findItemIndexBySubstring('DeepSeek-R1');
      syncControlsFromState();
      updateTelemetryAndInspector();
      updateNarrativeBanner();
      renderAllCanvases();
      toggleTimelinePlayback(true);
      return;
    } else if (stepNum === 3) {
      state.domain = 'knowledge';
      state.tokenizer = 'srq_vae';
      state.policy = 'naiveT8';
      state.window = 12;
      state.customQuery = '';
      populateItemDropdown();
      state.selectedItemIndex = findItemIndexBySubstring('Emergent Tool Use');
    } else if (stepNum === 4) {
      state.domain = 'media';
      state.tokenizer = 'srq_vae';
      state.policy = 'frozenT4';
      state.window = 12;
      state.customQuery = 'Dune: Part Two - Arrakis Desert Sci-Fi Adventure Epic';
      populateItemDropdown();
    }

    syncControlsFromState();
    updateTelemetryAndInspector();
    updateNarrativeBanner();
    renderAllCanvases();
    if (stepNum === 4 && dom.customInput) {
      dom.customInput.focus({ preventScroll: true });
    }
  }

  function syncControlsFromState() {
    dom.domainSelect.value = state.domain;
    dom.tokenizerSelect.value = state.tokenizer;
    dom.policySelect.value = state.policy;
    dom.windowRange.value = String(state.window);
    syncSliderCss(dom.windowRange);
    dom.itemSelect.value = String(state.selectedItemIndex);
    dom.customInput.value = state.customQuery;
    dom.customBadge.textContent = state.customQuery ? 'Day-0 synthesized' : 'Content-only quantizer';
  }

  function synthesizeCustomItem(query) {
    var domData = state.data.domains[state.domain];
    var items = domData.sample_items;
    var k = domData.k;
    var tokens = query.toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);

    var bestItem = items[0];
    var bestScore = -1;
    for (var i = 0; i < items.length; i++) {
      var hay = (items[i].title + ' ' + items[i].category + ' ' + items[i].snippet).toLowerCase();
      var score = 0;
      for (var j = 0; j < tokens.length; j++) {
        if (tokens[j].length >= 3 && hay.indexOf(tokens[j]) !== -1) score += 3;
      }
      score += ((hashStr(query + ':' + i, 1337) % 100) / 500);
      if (score > bestScore) {
        bestScore = score;
        bestItem = items[i];
      }
    }

    var h1 = hashStr(query, 0x811c9dc5);
    var h2 = hashStr(query, 0x9e3779b9);
    var h3 = hashStr(query, 0x85ebca6b);

    var xyz = [
      Math.max(-0.88, Math.min(0.88, bestItem.xyz[0] + (((h1 & 0xff) / 255) - 0.5) * 0.2)),
      Math.max(-0.88, Math.min(0.88, bestItem.xyz[1] + ((((h1 >> 8) & 0xff) / 255) - 0.5) * 0.2)),
      Math.max(-0.88, Math.min(0.88, bestItem.xyz[2] + ((((h1 >> 16) & 0xff) / 255) - 0.5) * 0.2))
    ];

    var sids = {};
    var tokKeys = ['srq_vae', 'rq_vae', 'rq_kmeans', 'hybrid_sid'];
    for (var ti = 0; ti < tokKeys.length; ti++) {
      var tk = tokKeys[ti];
      var baseFrozen = bestItem.sids[tk + '_frozenT4'];
      var baseRefit = bestItem.sids[tk + '_refitT8'];
      var l3Frozen = (h2 + ti * 7) % 3 === 0 ? baseFrozen[2] : ((h2 + ti * 11) % k);
      var l3Refit = ((h3 + ti * 13) % k);
      sids[tk + '_frozenT4'] = [baseFrozen[0], baseFrozen[1], l3Frozen];
      sids[tk + '_refitT8'] = [baseRefit[0], (baseRefit[1] + (h3 & 1)) % k, l3Refit];
    }

    return {
      idx: -1,
      id: 'DAY0-SYNTH',
      title: query,
      category: bestItem.category + ' (Day-0 Arrival)',
      snippet: 'Synthesized Day-0 cold arrival quantized directly into coarse prefix [' +
        pad2(bestItem.sids[state.tokenizer + '_frozenT4'][0]) + ', ' +
        pad2(bestItem.sids[state.tokenizer + '_frozenT4'][1]) + '] from content features alone (0 prior interactions).',
      first_w: state.window,
      last_w: 12,
      interactions: 0,
      is_head: false,
      is_custom: true,
      xyz: xyz,
      sids: sids
    };
  }

  function getActiveItem() {
    var domData = state.data.domains[state.domain];
    if (state.customQuery) {
      state.customItem = synthesizeCustomItem(state.customQuery);
      return state.customItem;
    }
    state.customItem = null;
    var items = domData.sample_items;
    if (state.selectedItemIndex >= items.length) state.selectedItemIndex = 0;
    return items[state.selectedItemIndex];
  }

  function isUsingRefitCodes() {
    return state.policy !== 'frozenT4' && state.window >= 8;
  }

  function getItemSid(item, forceVariant) {
    var variant = forceVariant || (isUsingRefitCodes() ? 'refitT8' : 'frozenT4');
    return item.sids[state.tokenizer + '_' + variant];
  }

  function isItemInStock(item, w) {
    return item.first_w <= w && item.last_w >= w;
  }

  function populateItemDropdown() {
    if (!state.data || !dom.itemSelect) return;
    var items = state.data.domains[state.domain].sample_items;
    dom.itemSelect.innerHTML = '';
    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      var opt = document.createElement('option');
      opt.value = String(i);
      var tag = it.is_head ? '[Head T' + it.first_w + ']' : (it.first_w >= 5 ? '[Cold T' + it.first_w + ']' : '[Warm T' + it.first_w + ']');
      var shortTitle = it.title.length > 56 ? it.title.slice(0, 54) + '...' : it.title;
      opt.textContent = tag + ' ' + shortTitle;
      dom.itemSelect.appendChild(opt);
    }
    if (state.selectedItemIndex >= items.length) state.selectedItemIndex = 0;
    dom.itemSelect.value = String(state.selectedItemIndex);
  }

  function updateTelemetryAndInspector() {
    if (!state.data) return;
    var domData = state.data.domains[state.domain];
    var k = domData.k;
    var w = state.window;
    var useRefit = isUsingRefitCodes();
    var trajKey = state.tokenizer + '_' + (useRefit ? 'refitT8' : 'frozenT4');
    var traj = domData.trajectories[trajKey];
    var frozenTraj = domData.trajectories[state.tokenizer + '_frozenT4'];

    var winEntry = traj.windows[0];
    for (var i = 0; i < traj.windows.length; i++) {
      if (traj.windows[i].w === w) {
        winEntry = traj.windows[i];
        break;
      }
    }

    var activeItem = getActiveItem();
    var frozenSid = getItemSid(activeItem, 'frozenT4');
    var activeSid = getItemSid(activeItem);
    var mutated = useRefit && sidKey(frozenSid) !== sidKey(activeSid);

    if (state.policy === 'naiveT8' && mutated) {
      dom.metricSidCode.textContent = '[' + pad2(frozenSid[0]) + ',' + pad2(frozenSid[1]) + ',' + pad2(frozenSid[2]) + '] \u2192 [' + pad2(activeSid[0]) + ',' + pad2(activeSid[1]) + ',' + pad2(activeSid[2]) + ']';
      dom.metricSidCode.className = 'ds-stat-value is-compact stat-tone-bad';
      dom.metricMutationNote.textContent = 'Mutated at T8; frozen sequence model misroutes';
    } else {
      dom.metricSidCode.textContent = formatSid(activeSid);
      dom.metricSidCode.className = 'ds-stat-value';
      dom.metricMutationNote.textContent = '3 steps over K=' + k + ' replaces ' + domData.total_items.toLocaleString() + '-way softmax';
    }

    dom.metricWinTag.textContent = 'T' + w;
    // Meaningful 1-decimal precision per ZLab F.6
    dom.metricCollPct.textContent = winEntry.coll.toFixed(1) + '%';
    dom.metricCollPct.className = 'ds-stat-value ' + (winEntry.coll < 35 ? 'stat-tone-good' : (winEntry.coll < 60 ? 'stat-tone-warn' : 'stat-tone-bad'));
    var deltaSinceT4 = winEntry.coll - frozenTraj.t4_coll;
    var sign = deltaSinceT4 >= 0 ? '+' : '';
    dom.metricDriftDelta.textContent = sign + deltaSinceT4.toFixed(1) + ' pp vs. T4 (' + winEntry.items.toLocaleString() + ' items)';

    if (state.tokenizer === 'hybrid_sid') {
      dom.metricCosOrth.textContent = 'L3 Graph';
      dom.metricCosOrth.className = 'ds-stat-value';
      dom.metricOrthSub.textContent = 'L1-L2 SRQ content + L3 collaborative code';
    } else {
      dom.metricCosOrth.textContent = traj.cos_orth.toFixed(4);
      dom.metricCosOrth.className = 'ds-stat-value ' + (traj.cos_orth < 0.03 ? 'stat-tone-good' : 'stat-tone-warn');
      dom.metricOrthSub.textContent = TOKENIZER_META[state.tokenizer].orthNote + ' (OOD ' + traj.ood_mse_ratio.toFixed(2) + 'x)';
    }

    var lcFamily = state.tokenizer === 'hybrid_sid' ? 'Hybrid-CollabSID' : 'SIGER-SRQ';
    var lc = state.data.t8_lifecycle[state.domain][lcFamily];
    var baseNdcg = lc.frozenT4_code_frozenT4_model.overall_ndcg10;

    if (state.policy === 'frozenT4' || w < 8) {
      dom.metricLifecycleImpact.textContent = 'Stable (1.00x)';
      dom.metricLifecycleImpact.className = 'ds-stat-value stat-tone-good';
    } else if (state.policy === 'naiveT8') {
      var naiveNdcg = lc.refitT8_code_frozenT4_model.overall_ndcg10;
      var dropPct = ((naiveNdcg - baseNdcg) / baseNdcg) * 100;
      dom.metricLifecycleImpact.textContent = dropPct.toFixed(1) + '% NDCG';
      dom.metricLifecycleImpact.className = 'ds-stat-value stat-tone-bad';
    } else {
      var jointNdcg = lc.refitT8_code_retrainT8_model.overall_ndcg10;
      var gainPct = ((jointNdcg - baseNdcg) / baseNdcg) * 100;
      dom.metricLifecycleImpact.textContent = '+' + gainPct.toFixed(1) + '% NDCG';
      dom.metricLifecycleImpact.className = 'ds-stat-value stat-tone-good';
    }

    var p99Trie = state.domain === 'knowledge' ? '4.7 ms' : (state.domain === 'media' ? '4.7 ms' : '7.0 ms');
    var p99Mtp = state.domain === 'knowledge' ? '4.0 ms' : (state.domain === 'media' ? '3.0 ms' : '3.1 ms');
    dom.metricLatencySub.textContent = state.decodeMode === 'trie'
      ? ('Trie Beam p99: ' + p99Trie + ', 0% fake IDs')
      : ('1-Pass MTP-Rank p99: ' + p99Mtp + ', parallel L1-L3');

    var stockState = isItemInStock(activeItem, w)
      ? 'Active in catalog (T' + activeItem.first_w + '..T' + activeItem.last_w + ')'
      : (activeItem.first_w > w
        ? 'Not yet published at T' + w + ' (arrives at T' + activeItem.first_w + ', masked by Trie)'
        : 'Retired out-of-stock (exited at T' + activeItem.last_w + ', masked by Trie)');

    dom.inspectorItemMeta.textContent = DOMAIN_LABELS[state.domain] + ' / ' + activeItem.id + ' - ' + stockState;
    dom.inspectorItemTitle.textContent = activeItem.title;
    dom.inspectorItemSnippet.textContent = activeItem.snippet;

    var siblings = [];
    var sampleItems = domData.sample_items;
    var activeKey = sidKey(activeSid);
    for (var s = 0; s < sampleItems.length; s++) {
      var cand = sampleItems[s];
      if (cand.id === activeItem.id) continue;
      if (isItemInStock(cand, w) && sidKey(getItemSid(cand)) === activeKey) {
        siblings.push(cand);
      }
    }

    if (siblings.length > 0) {
      var sibNames = siblings.slice(0, 2).map(function (it) {
        return it.title.length > 34 ? it.title.slice(0, 32) + '...' : it.title;
      }).join(', ');
      dom.inspectorCollisionBox.textContent = 'Leaf collision (' + (siblings.length + 1) + ' sampled items share ' + formatSid(activeSid) + '): ' + sibNames;
      dom.inspectorCollisionBox.style.borderColor = '#FDE68A';
      dom.inspectorCollisionBox.style.backgroundColor = '#FFFBEB';
      dom.inspectorCollisionBox.style.color = '#92400E';
    } else {
      dom.inspectorCollisionBox.textContent = 'Unique sampled leaf ' + formatSid(activeSid) + '. Coarse prefix [' + pad2(activeSid[0]) + ', ' + pad2(activeSid[1]) + '] routes semantic neighbors.';
      dom.inspectorCollisionBox.style.borderColor = '#A7F3D0';
      dom.inspectorCollisionBox.style.backgroundColor = '#ECFDF5';
      dom.inspectorCollisionBox.style.color = '#065F46';
    }

    if (dom.trieStatusInline) {
      if (!isItemInStock(activeItem, w)) {
        dom.trieStatusInline.textContent = activeItem.first_w > w ? ('currently masked: arrives at T' + activeItem.first_w) : ('currently masked: exited at T' + activeItem.last_w);
      } else if (state.policy === 'naiveT8' && mutated) {
        dom.trieStatusInline.textContent = 'T8 token mutation active';
      } else {
        dom.trieStatusInline.textContent = 'valid in-stock leaf';
      }
    }
  }

  function prepCanvas(canvas) {
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var rect = canvas.getBoundingClientRect();
    var cssW = Math.max(260, Math.round(rect.width || canvas.width));
    var cssH;
    if (canvas.id === 'sidCurveCanvas') {
      cssH = Math.max(195, Math.min(235, Math.round(cssW * 0.205)));
    } else {
      cssH = Math.max(270, Math.min(335, Math.round(cssW * 0.60)));
    }
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }
    var ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: cssW, h: cssH };
  }

  function project3D(xyz, w, h) {
    var cosY = Math.cos(state.yaw);
    var sinY = Math.sin(state.yaw);
    var cosP = Math.cos(state.pitch);
    var sinP = Math.sin(state.pitch);

    var rx = xyz[0] * cosY - xyz[2] * sinY;
    var rz = xyz[0] * sinY + xyz[2] * cosY;
    var ry = xyz[1] * cosP - rz * sinP;
    var rz2 = xyz[1] * sinP + rz * cosP;

    var fov = 2.4;
    var scale = (Math.min(w, h) * 0.40) * (fov / (fov + rz2 + 1.15));
    return {
      x: w * 0.42 + rx * scale,
      y: h * 0.53 - ry * scale,
      z: rz2
    };
  }

  function computeResidualHops(item, sid, k) {
    var ex = item.xyz[0];
    var ey = item.xyz[1];
    var ez = item.xyz[2];
    var a1 = (sid[0] / k) * Math.PI * 2;
    var c1 = [
      ex * 0.45 + Math.cos(a1) * 0.15,
      ey * 0.45 + Math.sin(a1) * 0.15,
      ez * 0.45 + Math.sin(a1 * 0.5) * 0.1
    ];
    var a2 = (sid[1] / k) * Math.PI * 2;
    var c2 = [
      ex * 0.75 + Math.cos(a2) * 0.075,
      ey * 0.75 + Math.sin(a2) * 0.075,
      ez * 0.75 + Math.cos(a2 * 0.5) * 0.05
    ];
    var a3 = (sid[2] / k) * Math.PI * 2;
    var spread = state.tokenizer === 'srq_vae' ? 0.02 : (state.tokenizer === 'rq_kmeans' ? 0.045 : 0.032);
    var c3 = [
      ex * 0.95 + Math.cos(a3) * spread,
      ey * 0.95 + Math.sin(a3) * spread,
      ez * 0.95
    ];
    return [[0, 0, 0], c1, c2, c3, [ex, ey, ez]];
  }

  function drawDockedCallout(ctx, ptX, ptY, slotY, labelPrefix, tokenCode, fillCol, canvasW) {
    ctx.save();
    var text = labelPrefix + ' [' + tokenCode + ']';
    ctx.font = '11px Arial, Helvetica, sans-serif';
    var tw = Math.max(92, ctx.measureText(text).width + 16);
    var th = 23;
    var bx = canvasW - tw - 10;
    var by = slotY - th * 0.5;
    var elbowX = bx - 12;

    // Crisp black ZLab leader line
    ctx.strokeStyle = '#111111';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(ptX, ptY);
    ctx.lineTo(elbowX, slotY);
    ctx.lineTo(bx, slotY);
    ctx.stroke();

    // Snug pure-black bordered ZLab box
    ctx.fillStyle = fillCol;
    ctx.strokeStyle = '#111111';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.roundRect(bx, by, tw, th, 3);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = '#111111';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, bx + tw * 0.5, slotY + 0.5);
    ctx.restore();
  }

  function renderManifoldCanvas() {
    var surf = prepCanvas(dom.manifoldCanvas);
    drawManifoldScene(surf.ctx, surf.w, surf.h, true);
  }

  function drawManifoldScene(ctx, w, h, recordHits) {
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, w, h);

    // Orthographic boundary ring
    ctx.beginPath();
    ctx.arc(w * 0.42, h * 0.53, Math.min(w, h) * 0.36, 0, Math.PI * 2);
    ctx.strokeStyle = '#E2E8F0';
    ctx.lineWidth = 1.1;
    ctx.stroke();

    // Principal axes (sentence case Arial per ZLab)
    var axes = [
      { a: [-0.84, 0, 0], b: [0.84, 0, 0], lbl: 'axis 1' },
      { a: [0, -0.74, 0], b: [0, 0.74, 0], lbl: 'axis 2' },
      { a: [0, 0, -0.84], b: [0, 0, 0.84], lbl: 'axis 3' }
    ];
    ctx.strokeStyle = '#CBD5E1';
    ctx.lineWidth = 1;
    ctx.font = '10.5px Arial, Helvetica, sans-serif';
    ctx.fillStyle = '#64748B';
    for (var ai = 0; ai < axes.length; ai++) {
      var pa = project3D(axes[ai].a, w, h);
      var pb = project3D(axes[ai].b, w, h);
      ctx.beginPath();
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
      ctx.stroke();
      ctx.fillText(axes[ai].lbl, pb.x + 4, pb.y + 3);
    }

    var domData = state.data.domains[state.domain];
    var items = domData.sample_items.slice();
    var activeItem = getActiveItem();
    if (activeItem.is_custom) items.push(activeItem);

    var activeSid = getItemSid(activeItem);
    var activeSidStr = sidKey(activeSid);

    var drawList = [];
    if (recordHits) state.projectedPoints = [];
    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      var p = project3D(it.xyz, w, h);
      var sid = getItemSid(it);
      var inStock = isItemInStock(it, state.window);
      var isSelected = it.id === activeItem.id;
      var isCollider = !isSelected && inStock && sidKey(sid) === activeSidStr;
      var entry = {
        item: it,
        origIndex: i < domData.sample_items.length ? i : -1,
        p: p,
        sid: sid,
        inStock: inStock,
        isSelected: isSelected,
        isCollider: isCollider
      };
      drawList.push(entry);
      if (recordHits && entry.origIndex >= 0) state.projectedPoints.push(entry);
    }

    drawList.sort(function (a, b) { return b.p.z - a.p.z; });

    for (var di = 0; di < drawList.length; di++) {
      var d = drawList[di];
      var col = NODE_PALETTE[d.sid[0] % NODE_PALETTE.length];
      var r = d.isSelected ? 6.8 : (d.isCollider ? 5.6 : (d.item.is_head ? 4.3 : 3.5));

      ctx.save();
      if (!d.inStock && !d.isSelected) {
        ctx.beginPath();
        ctx.arc(d.p.x, d.p.y, 3.3, 0, Math.PI * 2);
        ctx.strokeStyle = '#94A3B8';
        ctx.lineWidth = 1.1;
        ctx.stroke();
        ctx.restore();
        continue;
      }

      var depthAlpha = Math.max(0.45, Math.min(0.96, 0.8 - d.p.z * 0.22));
      ctx.globalAlpha = (d.isSelected || d.isCollider) ? 1 : depthAlpha;

      if (d.isCollider) {
        ctx.beginPath();
        ctx.arc(d.p.x, d.p.y, r + 4.5, 0, Math.PI * 2);
        ctx.fillStyle = '#FEF3C7';
        ctx.fill();
        ctx.strokeStyle = '#B45309';
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }

      ctx.beginPath();
      ctx.arc(d.p.x, d.p.y, r, 0, Math.PI * 2);
      ctx.fillStyle = d.isSelected ? '#111111' : (d.isCollider ? '#C2410C' : col);
      ctx.fill();
      ctx.lineWidth = d.isSelected ? 2 : 1.1;
      ctx.strokeStyle = '#FFFFFF';
      ctx.stroke();
      ctx.restore();
    }

    var hops3D = computeResidualHops(activeItem, activeSid, domData.k);
    var hopPts = hops3D.map(function (pt) { return project3D(pt, w, h); });

    var frozenSid = getItemSid(activeItem, 'frozenT4');
    if (isUsingRefitCodes() && sidKey(frozenSid) !== sidKey(activeSid)) {
      var oldHops = computeResidualHops(activeItem, frozenSid, domData.k).map(function (pt) {
        return project3D(pt, w, h);
      });
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = '#B91C1C';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(oldHops[0].x, oldHops[0].y);
      for (var oi = 1; oi < 4; oi++) ctx.lineTo(oldHops[oi].x, oldHops[oi].y);
      ctx.stroke();

      var mutTxt = 'Token mutated: T4 ' + formatSid(frozenSid) + ' \u2192 T8 ' + formatSid(activeSid);
      ctx.setLineDash([]);
      ctx.font = '11px Arial, Helvetica, sans-serif';
      var mtw = ctx.measureText(mutTxt).width + 16;
      ctx.fillStyle = '#FEF2F2';
      ctx.strokeStyle = '#B91C1C';
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.roundRect(10, 10, mtw, 23, 3);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#991B1B';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(mutTxt, 18, 22);
      ctx.restore();
    }

    var segColors = ['#1b76d2', '#047857', '#C2410C', '#111111'];
    for (var hi = 0; hi < 4; hi++) {
      var p0 = hopPts[hi];
      var p1 = hopPts[hi + 1];
      ctx.save();
      ctx.strokeStyle = segColors[hi];
      ctx.lineWidth = hi === 3 ? 1.4 : 2.2;
      if (hi === 3) ctx.setLineDash([2.5, 2.5]);
      ctx.beginPath();
      ctx.moveTo(p0.x, p0.y);
      ctx.lineTo(p1.x, p1.y);
      ctx.stroke();
      ctx.restore();
    }

    var hopSpecs = [
      { idx: 1, prefix: 'Level 1', code: pad2(activeSid[0]), sy: h * 0.28, bg: '#F0F9FF', dot: '#1b76d2' },
      { idx: 2, prefix: 'Level 2', code: pad2(activeSid[1]), sy: h * 0.50, bg: '#ECFDF5', dot: '#047857' },
      { idx: 3, prefix: 'Level 3', code: pad2(activeSid[2]), sy: h * 0.72, bg: '#FFF7ED', dot: '#C2410C' }
    ];
    for (var si = 0; si < hopSpecs.length; si++) {
      var sp = hopSpecs[si];
      var hpt = hopPts[sp.idx];
      ctx.beginPath();
      ctx.arc(hpt.x, hpt.y, 4.3, 0, Math.PI * 2);
      ctx.fillStyle = sp.dot;
      ctx.fill();
      ctx.strokeStyle = '#111111';
      ctx.lineWidth = 1.1;
      ctx.stroke();
      drawDockedCallout(ctx, hpt.x, hpt.y, sp.sy, sp.prefix, sp.code, sp.bg, w);
    }

    if (!prefersReducedMotion && state.autoOrbit) {
      var t = (state.animPhase * 0.6) % 3;
      var seg = Math.floor(t);
      var frac = t - seg;
      var aPt = hopPts[seg];
      var bPt = hopPts[seg + 1];
      ctx.beginPath();
      ctx.arc(aPt.x + (bPt.x - aPt.x) * frac, aPt.y + (bPt.y - aPt.y) * frac, 3.8, 0, Math.PI * 2);
      ctx.fillStyle = '#111111';
      ctx.fill();
    }
  }

  function drawSharpArrowHead(ctx, x, y, angle, color) {
    var len = 6.5;
    ctx.save();
    ctx.fillStyle = color;
    ctx.translate(x, y);
    ctx.rotate(angle);
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(-len, -3.2);
    ctx.lineTo(-len, 3.2);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function renderTrieCanvas() {
    var surf = prepCanvas(dom.trieCanvas);
    drawTrieScene(surf.ctx, surf.w, surf.h);
  }

  function drawTrieScene(ctx, w, h) {
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, w, h);

    var domData = state.data.domains[state.domain];
    var activeItem = getActiveItem();
    var activeSid = getItemSid(activeItem);
    var activeInStock = isItemInStock(activeItem, state.window);
    var sampleItems = domData.sample_items;

    var otherL1 = [];
    var prunedItem = null;
    var siblingValidItem = null;
    var colliderCount = 1;

    for (var i = 0; i < sampleItems.length; i++) {
      var cand = sampleItems[i];
      var cSid = getItemSid(cand);
      var cIn = isItemInStock(cand, state.window);
      if (cand.id !== activeItem.id && cIn && sidKey(cSid) === sidKey(activeSid)) colliderCount++;
      if (!prunedItem && !cIn) prunedItem = cand;
      if (!siblingValidItem && cand.id !== activeItem.id && cIn && cSid[0] !== activeSid[0]) siblingValidItem = cand;
      if (cSid[0] !== activeSid[0] && otherL1.indexOf(cSid[0]) === -1 && otherL1.length < 2) otherL1.push(cSid[0]);
    }

    while (otherL1.length < 2) {
      var fb = (activeSid[0] + 5 + otherL1.length * 7) % domData.k;
      if (otherL1.indexOf(fb) === -1) otherL1.push(fb);
    }

    var pSid = prunedItem ? getItemSid(prunedItem) : [otherL1[1], (activeSid[1] + 3) % domData.k, (activeSid[2] + 9) % domData.k];
    var vSid = siblingValidItem ? getItemSid(siblingValidItem) : [otherL1[0], (activeSid[1] + 7) % domData.k, (activeSid[2] + 4) % domData.k];

    var colX = [w * 0.08, w * 0.24, w * 0.42, w * 0.60];
    var rootNode = { x: colX[0], y: h * 0.53 };

    var l1Nodes = [
      { x: colX[1], y: h * 0.25, code: vSid[0], role: 'alt' },
      { x: colX[1], y: h * 0.53, code: activeSid[0], role: 'active' },
      { x: colX[1], y: h * 0.81, code: pSid[0], role: 'prunedParent' }
    ];

    var l2Nodes = [
      { x: colX[2], y: h * 0.22, code: vSid[1], parent: 0, role: 'alt' },
      { x: colX[2], y: h * 0.44, code: activeSid[1], parent: 1, role: 'active' },
      { x: colX[2], y: h * 0.64, code: (activeSid[1] + 4) % domData.k, parent: 1, role: 'alt' },
      { x: colX[2], y: h * 0.84, code: pSid[1], parent: 2, role: 'pruned' }
    ];

    var l3Nodes = [
      { x: colX[3], y: h * 0.20, code: vSid[2], parent: 0, role: 'alt', tag: 'Beam #2 (in-stock)' },
      {
        x: colX[3], y: h * 0.38, code: activeSid[2], parent: 1,
        role: activeInStock ? 'selected' : 'selectedPruned',
        tag: !activeInStock
          ? (activeItem.first_w > state.window ? 'Masked (arrives T' + activeItem.first_w + ')' : 'Masked (exited T' + activeItem.last_w + ')')
          : (colliderCount > 1 ? 'Selected (' + colliderCount + 'x bucket)' : 'Selected valid item')
      },
      { x: colX[3], y: h * 0.54, code: (activeSid[2] + 6) % domData.k, parent: 1, role: 'alt', tag: 'Shared prefix sibling' },
      { x: colX[3], y: h * 0.70, code: (activeSid[2] + 11) % domData.k, parent: 2, role: 'pruned', tag: 'Masked (empty leaf)' },
      {
        x: colX[3], y: h * 0.86, code: pSid[2], parent: 3, role: 'pruned',
        tag: prunedItem
          ? (prunedItem.first_w > state.window ? 'Masked (future T' + prunedItem.first_w + ')' : 'Masked (exited T' + prunedItem.last_w + ')')
          : 'Masked (out-of-stock)'
      }
    ];

    // Sentence-case Arial column labels (Zero ALL-CAPS per ZLab Section 2.3)
    ctx.font = '11px Arial, Helvetica, sans-serif';
    ctx.fillStyle = '#334155';
    ctx.textAlign = 'center';
    ctx.fillText('State', colX[0], 18);
    ctx.fillText('Level 1', colX[1], 18);
    ctx.fillText('Level 2', colX[2], 18);
    ctx.fillText('Level 3', colX[3], 18);
    ctx.textAlign = 'left';
    ctx.fillText('Catalog mask status', colX[3] + 28, 18);

    // Straight sharp black/semantic arrows per ZLab Section 4.3
    function drawEdge(a, b, role, stepIdx) {
      var x1 = a.x + 19;
      var y1 = a.y;
      var x2 = b.x - 20;
      var y2 = b.y;
      var strokeCol = '#111111';

      ctx.save();
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);

      if (role === 'selected') {
        strokeCol = '#047857';
        ctx.strokeStyle = strokeCol;
        ctx.lineWidth = 2.1;
      } else if (role === 'selectedPruned' || role === 'pruned') {
        strokeCol = '#B91C1C';
        ctx.strokeStyle = strokeCol;
        ctx.lineWidth = 1.3;
        ctx.setLineDash([4, 3]);
      } else {
        strokeCol = '#64748B';
        ctx.strokeStyle = strokeCol;
        ctx.lineWidth = 1.25;
      }
      ctx.stroke();
      ctx.setLineDash([]);
      drawSharpArrowHead(ctx, x2, y2, Math.atan2(y2 - y1, x2 - x1), strokeCol);

      if (!prefersReducedMotion && (role === 'selected' || role === 'selectedPruned')) {
        var pulseT = -1;
        if (state.decodeMode === 'trie') {
          var cyc = (state.animPhase * 0.85) % 3.4;
          if (cyc >= stepIdx && cyc <= stepIdx + 1) pulseT = cyc - stepIdx;
        } else {
          var pCyc = (state.animPhase * 1.1) % 1.6;
          if (pCyc <= 1.0) pulseT = pCyc;
        }
        if (pulseT >= 0 && pulseT <= 1) {
          ctx.beginPath();
          ctx.arc(x1 + (x2 - x1) * pulseT, y1 + (y2 - y1) * pulseT, 3.6, 0, Math.PI * 2);
          ctx.fillStyle = role === 'selected' ? '#047857' : '#B91C1C';
          ctx.fill();
        }
      }
      ctx.restore();
    }

    for (var i1 = 0; i1 < l1Nodes.length; i1++) {
      var r1 = i1 === 1 ? (activeInStock ? 'selected' : 'selectedPruned') : (i1 === 2 ? 'pruned' : 'alt');
      drawEdge(rootNode, l1Nodes[i1], r1, 0);
    }
    for (var i2 = 0; i2 < l2Nodes.length; i2++) {
      var n2 = l2Nodes[i2];
      var r2 = n2.role === 'active' ? (activeInStock ? 'selected' : 'selectedPruned') : (n2.role === 'pruned' ? 'pruned' : 'alt');
      drawEdge(l1Nodes[n2.parent], n2, r2, 1);
    }
    for (var i3 = 0; i3 < l3Nodes.length; i3++) {
      drawEdge(l2Nodes[l3Nodes[i3].parent], l3Nodes[i3], l3Nodes[i3].role, 2);
    }

    function drawNodeBox(x, y, text, borderCol, bgCol, textCol, isMono) {
      ctx.save();
      ctx.font = isMono ? '11px "JetBrains Mono", monospace' : '11px Arial, Helvetica, sans-serif';
      var tw = Math.max(36, ctx.measureText(text).width + 12);
      var th = 22;
      ctx.fillStyle = bgCol;
      ctx.strokeStyle = borderCol;
      ctx.lineWidth = 1.45;
      ctx.beginPath();
      ctx.roundRect(x - tw * 0.5, y - th * 0.5, tw, th, 3);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = textCol;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, x, y + 0.5);
      ctx.restore();
    }

    drawNodeBox(rootNode.x, rootNode.y, 'h_t', '#111111', '#FFFFFF', '#111111', true);

    for (var d1 = 0; d1 < l1Nodes.length; d1++) {
      var nd1 = l1Nodes[d1];
      var act1 = nd1.role === 'active';
      drawNodeBox(
        nd1.x, nd1.y, pad2(nd1.code),
        act1 ? '#111111' : (nd1.role === 'prunedParent' ? '#B91C1C' : '#111111'),
        act1 ? '#F0F9FF' : (nd1.role === 'prunedParent' ? '#FEF2F2' : '#FFFFFF'),
        nd1.role === 'prunedParent' ? '#991B1B' : '#111111',
        true
      );
    }

    for (var d2 = 0; d2 < l2Nodes.length; d2++) {
      var nd2 = l2Nodes[d2];
      var act2 = nd2.role === 'active';
      drawNodeBox(
        nd2.x, nd2.y, pad2(nd2.code),
        nd2.role === 'pruned' ? '#B91C1C' : '#111111',
        act2 ? '#ECFDF5' : (nd2.role === 'pruned' ? '#FEF2F2' : '#FFFFFF'),
        nd2.role === 'pruned' ? '#991B1B' : '#111111',
        true
      );
    }

    for (var d3 = 0; d3 < l3Nodes.length; d3++) {
      var nd3 = l3Nodes[d3];
      var bCol = '#111111';
      var bg = '#FFFFFF';
      var tCol = '#334155';
      if (nd3.role === 'selected') {
        bg = colliderCount > 1 ? '#FFFBEB' : '#ECFDF5';
        tCol = colliderCount > 1 ? '#92400E' : '#065F46';
      } else if (nd3.role === 'selectedPruned' || nd3.role === 'pruned') {
        bCol = '#B91C1C';
        bg = '#FEF2F2';
        tCol = '#991B1B';
      }
      drawNodeBox(nd3.x, nd3.y, pad2(nd3.code), bCol, bg, '#111111', true);

      ctx.save();
      ctx.font = '11px Arial, Helvetica, sans-serif';
      ctx.fillStyle = tCol;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(nd3.tag, nd3.x + 25, nd3.y + 0.5, Math.max(75, w - (nd3.x + 30)));
      ctx.restore();
    }
  }

  function renderCurveCanvas() {
    var surf = prepCanvas(dom.curveCanvas);
    drawCurveScene(surf.ctx, surf.w, surf.h);
  }

  function drawCurveScene(ctx, w, h) {
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, w, h);

    var domData = state.data.domains[state.domain];
    var padL = 48;
    var padR = 132; // Generous right margin for direct end-of-curve labels (ZLab rule: no detached dot-legend needed!)
    var padT = 18;
    var padB = 32;
    var plotW = w - padL - padR;
    var plotH = h - padT - padB;

    // Clean manual round Y-axis ticks per ZLab Section 5.2!
    var domainTicks = {
      knowledge: { min: 20, max: 70, ticks: [20, 35, 50, 65] },
      fashion: { min: 25, max: 90, ticks: [30, 50, 70, 90] },
      media: { min: 10, max: 40, ticks: [10, 20, 30, 40] }
    };
    var yCfg = domainTicks[state.domain] || domainTicks.knowledge;

    function xForW(win) {
      return padL + ((win - 4) / 8) * plotW;
    }
    function yForColl(c) {
      return padT + (1 - (c - yCfg.min) / (yCfg.max - yCfg.min)) * plotH;
    }

    var xT8 = xForW(8);
    if (state.policy !== 'frozenT4') {
      ctx.fillStyle = state.policy === 'naiveT8' ? '#FEF2F2' : '#ECFDF5';
      ctx.fillRect(xT8, padT, (padL + plotW) - xT8, plotH);
    }

    // Faint dashed horizontal gridlines + round manual ticks (Arial 11px)
    ctx.font = '11px Arial, Helvetica, sans-serif';
    ctx.fillStyle = '#334155';
    for (var ti = 0; ti < yCfg.ticks.length; ti++) {
      var tv = yCfg.ticks[ti];
      var py = yForColl(tv);
      ctx.save();
      ctx.setLineDash([3, 2.5]);
      ctx.strokeStyle = '#E2E8F0';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + plotW, py);
      ctx.stroke();
      ctx.restore();
      ctx.textAlign = 'right';
      ctx.fillText(tv + '%', padL - 8, py + 3.5);
    }

    // T8 vertical marker
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = '#64748B';
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(xT8, padT);
    ctx.lineTo(xT8, h - padB);
    ctx.stroke();
    ctx.fillStyle = '#475569';
    ctx.textAlign = 'left';
    ctx.fillText('T8 codebook refit', xT8 + 6, padT + 12);
    ctx.restore();

    // Pure black axes (left & bottom per ZLab matplotlib style)
    ctx.strokeStyle = '#111111';
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(padL, padT);
    ctx.lineTo(padL, h - padB);
    ctx.lineTo(padL + plotW, h - padB);
    ctx.stroke();

    // Active window scrubber line
    var xCur = xForW(state.window);
    ctx.save();
    ctx.strokeStyle = '#C2410C';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(xCur, padT);
    ctx.lineTo(xCur, h - padB);
    ctx.stroke();
    ctx.restore();

    ctx.textAlign = 'center';
    for (var wx = 4; wx <= 12; wx++) {
      var pxW = xForW(wx);
      ctx.fillStyle = wx === state.window ? '#C2410C' : '#111111';
      ctx.font = (wx === state.window ? 'bold ' : '') + '11px Arial, Helvetica, sans-serif';
      ctx.fillText('T' + wx, pxW, h - 10);
    }

    var tokList = ['srq_vae', 'rq_vae', 'rq_kmeans', 'hybrid_sid'];
    var endLabels = [];

    for (var kIdx = 0; kIdx < tokList.length; kIdx++) {
      var tk = tokList[kIdx];
      var isFocused = tk === state.tokenizer;
      var col = TOKENIZER_META[tk].color;
      var winsF = domData.trajectories[tk + '_frozenT4'].windows;

      ctx.save();
      ctx.strokeStyle = col;
      ctx.globalAlpha = isFocused ? 1.0 : 0.42;
      ctx.lineWidth = isFocused ? 2.5 : 1.6;
      ctx.beginPath();
      for (var j = 0; j < winsF.length; j++) {
        var cx = xForW(winsF[j].w);
        var cy = yForColl(winsF[j].coll);
        if (j === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
      }
      ctx.stroke();

      if (state.policy !== 'frozenT4' && isFocused) {
        var winsR = domData.trajectories[tk + '_refitT8'].windows;
        ctx.setLineDash([5, 3]);
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        for (var jr = 4; jr < winsR.length; jr++) {
          var rx = xForW(winsR[jr].w);
          var ry = yForColl(winsR[jr].coll);
          if (jr === 4) ctx.moveTo(rx, ry);
          else ctx.lineTo(rx, ry);
        }
        ctx.stroke();
        ctx.setLineDash([]);
      }

      var activeSeries = (isUsingRefitCodes() && isFocused)
        ? domData.trajectories[tk + '_refitT8'].windows
        : winsF;
      var curPt = activeSeries[state.window - 4];
      if (curPt) {
        ctx.beginPath();
        ctx.arc(xForW(curPt.w), yForColl(curPt.coll), isFocused ? 4.6 : 3, 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.fill();
        if (isFocused) {
          ctx.strokeStyle = '#FFFFFF';
          ctx.lineWidth = 1.4;
          ctx.stroke();
        }
      }

      var lastVal = activeSeries[activeSeries.length - 1].coll;
      endLabels.push({
        y: yForColl(lastVal),
        text: TOKENIZER_META[tk].label + ' (' + lastVal.toFixed(1) + '%)',
        color: col,
        focused: isFocused
      });
      ctx.restore();
    }

    // De-overlap direct end-of-curve labels vertically
    endLabels.sort(function (a, b) { return a.y - b.y; });
    for (var ei = 1; ei < endLabels.length; ei++) {
      if (endLabels[ei].y - endLabels[ei - 1].y < 14) {
        endLabels[ei].y = endLabels[ei - 1].y + 14;
      }
    }
    ctx.textAlign = 'left';
    for (var el = 0; el < endLabels.length; el++) {
      var itemLbl = endLabels[el];
      ctx.font = (itemLbl.focused ? 'bold ' : '') + '10.5px Arial, Helvetica, sans-serif';
      ctx.fillStyle = itemLbl.color;
      ctx.globalAlpha = itemLbl.focused ? 1.0 : 0.72;
      ctx.fillText(itemLbl.text, padL + plotW + 8, itemLbl.y + 3.5);
    }
    ctx.globalAlpha = 1.0;
  }

  function renderAllCanvases() {
    if (!state.data) return;
    renderManifoldCanvas();
    renderTrieCanvas();
    renderCurveCanvas();
  }

  function tick(ts) {
    if (!state.lastFrameTs) state.lastFrameTs = ts;
    var dt = Math.min(0.05, (ts - state.lastFrameTs) / 1000);
    state.lastFrameTs = ts;

    if (state.isStageVisible && state.data && !prefersReducedMotion) {
      if (state.autoOrbit && !state.isDraggingOrbit) {
        state.yaw += dt * 0.24;
      }
      state.animPhase += dt;
      renderManifoldCanvas();
      renderTrieCanvas();
    }
    requestAnimationFrame(tick);
  }

  function stopTimelinePlayback() {
    if (state.timelineTimer) {
      clearInterval(state.timelineTimer);
      state.timelineTimer = null;
    }
    if (dom.playTimelineBtn) {
      dom.playTimelineBtn.textContent = 'Play T4 \u2192 T12 Drift';
    }
  }

  function toggleTimelinePlayback(keepTourStep) {
    if (state.timelineTimer) {
      stopTimelinePlayback();
      return;
    }
    if (!keepTourStep) {
      state.activeTourStep = 2;
      syncTourHighlight();
    }
    if (state.window >= 12) state.window = 4;
    dom.windowRange.value = String(state.window);
    syncSliderCss(dom.windowRange);
    updateTelemetryAndInspector();
    updateNarrativeBanner();
    renderAllCanvases();

    dom.playTimelineBtn.textContent = 'Pause Drift Playback';
    state.timelineTimer = setInterval(function () {
      if (state.window >= 12) {
        stopTimelinePlayback();
        return;
      }
      state.window += 1;
      dom.windowRange.value = String(state.window);
      syncSliderCss(dom.windowRange);
      updateTelemetryAndInspector();
      updateNarrativeBanner();
      renderAllCanvases();
    }, 620);
  }

  function drawExportPanel(c, x, y, w, h, title, rightMeta, sceneFn) {
    c.save();
    c.fillStyle = '#FFFFFF';
    c.strokeStyle = '#111111';
    c.lineWidth = 1.3;
    c.beginPath();
    c.roundRect(x, y, w, h, 5);
    c.fill();
    c.stroke();

    // Header bar matching webpage .lab-figure-bar
    var barH = 32;
    c.fillStyle = '#F3F1EC';
    c.beginPath();
    c.roundRect(x + 0.7, y + 0.7, w - 1.4, barH, [5, 5, 0, 0]);
    c.fill();
    c.strokeStyle = '#CBD5E1';
    c.lineWidth = 1;
    c.beginPath();
    c.moveTo(x, y + barH);
    c.lineTo(x + w, y + barH);
    c.stroke();

    c.fillStyle = '#0F172A';
    c.font = 'bold 13.5px Arial, Helvetica, sans-serif';
    c.textAlign = 'left';
    c.textBaseline = 'middle';
    c.fillText(title, x + 14, y + barH * 0.5 + 0.5);

    if (rightMeta) {
      c.fillStyle = '#64748B';
      c.font = '12px Arial, Helvetica, sans-serif';
      c.textAlign = 'right';
      c.fillText(rightMeta, x + w - 14, y + barH * 0.5 + 0.5);
    }

    // Clip and render pure 1:1 vector scene directly (ZERO bitmap stretching!)
    var bodyX = x + 2;
    var bodyY = y + barH + 2;
    var bodyW = w - 4;
    var bodyH = h - barH - 4;
    c.beginPath();
    c.rect(bodyX, bodyY, bodyW, bodyH);
    c.clip();
    c.translate(bodyX, bodyY);
    sceneFn(c, bodyW, bodyH);
    c.restore();
  }

  function drawSocialVideoFrame(c, W, H) {
    var isPortrait = H > W;
    var LW = isPortrait ? 1080 : 1600;
    var LH = isPortrait ? 1350 : 900;
    var sx = W / LW;
    var sy = H / LH;
    var uScale = Math.min(sx, sy);

    c.save();
    c.fillStyle = '#FAF9F6';
    c.fillRect(0, 0, W, H);
    c.translate((W - LW * uScale) * 0.5, (H - LH * uScale) * 0.5);
    c.scale(uScale, uScale);

    // Top brand accent stripe
    c.fillStyle = '#C2410C';
    c.fillRect(0, 0, LW, 5);

    var pad = isPortrait ? 36 : 40;
    var contentW = LW - pad * 2;

    c.textAlign = 'left';
    c.textBaseline = 'alphabetic';
    c.fillStyle = '#C2410C';
    c.font = 'bold 13px Arial, Helvetica, sans-serif';
    c.fillText('DriftSID-Bench (arXiv:2612.42339) - Generative Recommender Systems', pad, 32);

    c.fillStyle = '#64748B';
    c.font = '13px Arial, Helvetica, sans-serif';
    c.textAlign = 'right';
    c.fillText(DOMAIN_LABELS[state.domain] + ' - ' + TOKENIZER_META[state.tokenizer].fullLabel, LW - pad, 32);
    c.textAlign = 'left';

    c.fillStyle = '#0F172A';
    c.font = 'bold ' + (isPortrait ? '28px' : '30px') + ' Arial, Helvetica, sans-serif';
    c.fillText('Semantic-ID, Prefix-Trie & Catalog-Drift Explorer', pad, 64);

    c.fillStyle = '#475569';
    c.font = '15px Arial, Helvetica, sans-serif';
    c.fillText(dom.narrativeTitle ? dom.narrativeTitle.textContent : '', pad, 88, contentW);

    // 4-Column Editorial KPI Strip (Single clean white surface)
    var kpiY = 104;
    var kpiH = 68;
    c.fillStyle = '#FFFFFF';
    c.strokeStyle = '#111111';
    c.lineWidth = 1.25;
    c.beginPath();
    c.roundRect(pad, kpiY, contentW, kpiH, 5);
    c.fill();
    c.stroke();

    var useRefit = isUsingRefitCodes();
    var activeItem = getActiveItem();
    var mutated = useRefit && sidKey(getItemSid(activeItem, 'frozenT4')) !== sidKey(getItemSid(activeItem));
    var tiles = [
      { k: 'Quantized Semantic ID', v: dom.metricSidCode.textContent, col: (state.policy === 'naiveT8' && mutated) ? '#B91C1C' : '#0F172A' },
      { k: 'Collision rate @ T' + state.window, v: dom.metricCollPct.textContent, col: '#B45309' },
      { k: 'Residual coupling |cos|', v: dom.metricCosOrth.textContent, col: '#047857' },
      { k: 'Downstream NDCG@10', v: dom.metricLifecycleImpact.textContent, col: state.policy === 'naiveT8' && state.window >= 8 ? '#B91C1C' : '#047857' }
    ];
    var colW = contentW / 4;
    for (var i = 0; i < 4; i++) {
      var tx = pad + i * colW;
      if (i > 0) {
        c.strokeStyle = '#E2E8F0';
        c.lineWidth = 1;
        c.beginPath();
        c.moveTo(tx, kpiY + 10);
        c.lineTo(tx, kpiY + kpiH - 10);
        c.stroke();
      }
      c.fillStyle = '#475569';
      c.font = '12px Arial, Helvetica, sans-serif';
      c.fillText(tiles[i].k, tx + 16, kpiY + 23);
      c.fillStyle = tiles[i].col;
      c.font = 'bold ' + (i === 0 && tiles[i].v.length > 14 ? '18px' : '22px') + ' Arial, Helvetica, sans-serif';
      c.fillText(tiles[i].v, tx + 16, kpiY + 52, colW - 28);
    }

    var decMeta = state.decodeMode === 'trie' ? 'Trie Beam (B=16)' : '1-Pass MTP-Rank';

    if (isPortrait) {
      drawExportPanel(c, pad, 190, contentW, 355, '(a) 3D Embedding Manifold & 3-Hop Quantization', 'Item: ' + activeItem.id, function (ctx, bw, bh) {
        drawManifoldScene(ctx, bw, bh, false);
      });
      drawExportPanel(c, pad, 560, contentW, 355, '(b) Constrained Prefix-Trie Decoding', decMeta, function (ctx, bw, bh) {
        drawTrieScene(ctx, bw, bh);
      });
      drawExportPanel(c, pad, 930, contentW, 365, '(c) Longitudinal Codebook Collision Drift (T4 \u2192 T12)', 'Window T' + state.window, function (ctx, bw, bh) {
        drawCurveScene(ctx, bw, bh);
      });
    } else {
      var halfW = (contentW - 20) * 0.5;
      drawExportPanel(c, pad, 188, halfW, 384, '(a) 3D Embedding Manifold & 3-Hop Quantization', 'Item: ' + activeItem.id, function (ctx, bw, bh) {
        drawManifoldScene(ctx, bw, bh, false);
      });
      drawExportPanel(c, pad + halfW + 20, 188, halfW, 384, '(b) Constrained Prefix-Trie Decoding', decMeta, function (ctx, bw, bh) {
        drawTrieScene(ctx, bw, bh);
      });
      drawExportPanel(c, pad, 588, contentW, 258, '(c) Longitudinal Codebook Collision Drift Across Catalog Churn (T4 \u2192 T12)', 'Window T' + state.window, function (ctx, bw, bh) {
        drawCurveScene(ctx, bw, bh);
      });
    }

    // Clean footer bar well below bottom panel
    c.fillStyle = '#475569';
    c.font = '13.5px Arial, Helvetica, sans-serif';
    c.textAlign = 'left';
    c.fillText('rishabhmisra.github.io/labs/semantic-id-explainer/', pad, LH - 18);
    c.fillStyle = '#0F172A';
    c.font = 'bold 13.5px Arial, Helvetica, sans-serif';
    c.textAlign = 'right';
    c.fillText('Rishabh Misra - Sculpting Intelligence by Afterdays', LW - pad, LH - 18);
    c.restore();
  }

  function runGuided20sRecording(doneCb) {
    var timers = [];
    state.autoOrbit = true;
    applyTourStep(1);

    timers.push(setTimeout(function () {
      state.activeTourStep = 2;
      syncTourHighlight();
      state.selectedItemIndex = findItemIndexBySubstring('DeepSeek-R1');
      syncControlsFromState();
    }, 3500));

    for (var wStep = 5; wStep <= 12; wStep++) {
      (function (targetW, delay) {
        timers.push(setTimeout(function () {
          state.window = targetW;
          dom.windowRange.value = String(targetW);
          syncSliderCss(dom.windowRange);
          updateTelemetryAndInspector();
          updateNarrativeBanner();
          renderAllCanvases();
        }, delay));
      })(wStep, 3600 + (wStep - 4) * 950);
    }

    timers.push(setTimeout(function () {
      applyTourStep(3);
    }, 12200));

    timers.push(setTimeout(function () {
      state.activeTourStep = 0;
      syncTourHighlight();
      state.policy = 'jointT8';
      syncControlsFromState();
      updateTelemetryAndInspector();
      updateNarrativeBanner();
      renderAllCanvases();
    }, 16500));

    timers.push(setTimeout(doneCb, 20000));

    return function cleanup() {
      for (var i = 0; i < timers.length; i++) clearTimeout(timers[i]);
    };
  }

  function bindEvents() {
    for (var ti = 0; ti < dom.tourBtns.length; ti++) {
      (function (stepNum, btn) {
        if (!btn) return;
        btn.addEventListener('click', function () { applyTourStep(stepNum); });
      })(ti + 1, dom.tourBtns[ti]);
    }

    if (dom.fixJointBtn) {
      dom.fixJointBtn.addEventListener('click', function () {
        state.activeTourStep = 0;
        syncTourHighlight();
        state.policy = 'jointT8';
        dom.policySelect.value = 'jointT8';
        updateTelemetryAndInspector();
        updateNarrativeBanner();
        renderAllCanvases();
      });
    }

    dom.domainSelect.addEventListener('change', function () {
      state.activeTourStep = 0;
      syncTourHighlight();
      state.domain = dom.domainSelect.value;
      state.selectedItemIndex = 0;
      populateItemDropdown();
      updateTelemetryAndInspector();
      updateNarrativeBanner();
      renderAllCanvases();
    });

    dom.tokenizerSelect.addEventListener('change', function () {
      state.activeTourStep = 0;
      syncTourHighlight();
      state.tokenizer = dom.tokenizerSelect.value;
      updateTelemetryAndInspector();
      updateNarrativeBanner();
      renderAllCanvases();
    });

    dom.policySelect.addEventListener('change', function () {
      state.activeTourStep = 0;
      syncTourHighlight();
      state.policy = dom.policySelect.value;
      if (state.policy !== 'frozenT4' && state.window < 8) {
        state.window = 12;
        dom.windowRange.value = '12';
        syncSliderCss(dom.windowRange);
      }
      updateTelemetryAndInspector();
      updateNarrativeBanner();
      renderAllCanvases();
    });

    dom.windowRange.addEventListener('input', function () {
      stopTimelinePlayback();
      state.activeTourStep = 0;
      syncTourHighlight();
      state.window = parseInt(dom.windowRange.value, 10) || 4;
      syncSliderCss(dom.windowRange);
      updateTelemetryAndInspector();
      updateNarrativeBanner();
      renderAllCanvases();
    });

    dom.itemSelect.addEventListener('change', function () {
      state.activeTourStep = 0;
      syncTourHighlight();
      state.selectedItemIndex = parseInt(dom.itemSelect.value, 10) || 0;
      state.customQuery = '';
      dom.customInput.value = '';
      dom.customBadge.textContent = 'Content-only quantizer';
      updateTelemetryAndInspector();
      updateNarrativeBanner();
      renderAllCanvases();
    });

    dom.customInput.addEventListener('input', function () {
      state.activeTourStep = 4;
      syncTourHighlight();
      state.customQuery = dom.customInput.value.trim();
      dom.customBadge.textContent = state.customQuery ? 'Day-0 synthesized' : 'Content-only quantizer';
      updateTelemetryAndInspector();
      updateNarrativeBanner();
      renderAllCanvases();
    });

    dom.clearCustomBtn.addEventListener('click', function () {
      state.customQuery = '';
      dom.customInput.value = '';
      dom.customBadge.textContent = 'Content-only quantizer';
      updateTelemetryAndInspector();
      updateNarrativeBanner();
      renderAllCanvases();
    });

    dom.playTimelineBtn.addEventListener('click', function () {
      toggleTimelinePlayback(false);
    });

    dom.decodeModeBtn.addEventListener('click', function () {
      state.decodeMode = state.decodeMode === 'trie' ? 'mtp' : 'trie';
      dom.decodeModeBtn.textContent = state.decodeMode === 'trie'
        ? 'Mode: Trie Beam (B=16)'
        : 'Mode: 1-Pass MTP-Rank';
      updateTelemetryAndInspector();
      renderAllCanvases();
    });

    dom.pauseMotionBtn.textContent = state.autoOrbit ? 'Pause Rotation' : 'Resume Rotation';
    dom.pauseMotionBtn.addEventListener('click', function () {
      state.autoOrbit = !state.autoOrbit;
      dom.pauseMotionBtn.textContent = state.autoOrbit ? 'Pause Rotation' : 'Resume Rotation';
      renderAllCanvases();
    });

    var downX = 0;
    var downY = 0;
    dom.manifoldCanvas.addEventListener('pointerdown', function (e) {
      state.isDraggingOrbit = true;
      state.dragStartX = e.clientX;
      state.dragStartY = e.clientY;
      downX = e.clientX;
      downY = e.clientY;
      if (dom.manifoldCanvas.setPointerCapture) dom.manifoldCanvas.setPointerCapture(e.pointerId);
    });

    dom.manifoldCanvas.addEventListener('pointermove', function (e) {
      if (!state.isDraggingOrbit) return;
      var dx = e.clientX - state.dragStartX;
      var dy = e.clientY - state.dragStartY;
      state.dragStartX = e.clientX;
      state.dragStartY = e.clientY;
      state.yaw += dx * 0.0085;
      state.pitch = Math.max(-1.1, Math.min(1.1, state.pitch + dy * 0.0085));
      renderManifoldCanvas();
    });

    dom.manifoldCanvas.addEventListener('pointerup', function (e) {
      state.isDraggingOrbit = false;
      var moved = Math.hypot(e.clientX - downX, e.clientY - downY);
      if (moved < 5 && state.projectedPoints.length > 0) {
        var rect = dom.manifoldCanvas.getBoundingClientRect();
        var cx = e.clientX - rect.left;
        var cy = e.clientY - rect.top;
        var bestIdx = -1;
        var bestDist = 18;
        for (var i = 0; i < state.projectedPoints.length; i++) {
          var pt = state.projectedPoints[i];
          var dist = Math.hypot(pt.p.x - cx, pt.p.y - cy);
          if (dist < bestDist) {
            bestDist = dist;
            bestIdx = pt.origIndex;
          }
        }
        if (bestIdx >= 0) {
          state.activeTourStep = 0;
          syncTourHighlight();
          state.selectedItemIndex = bestIdx;
          state.customQuery = '';
          dom.customInput.value = '';
          dom.itemSelect.value = String(bestIdx);
          updateTelemetryAndInspector();
          updateNarrativeBanner();
          renderAllCanvases();
        }
      }
    });

    function scrubCurveFromEvent(e) {
      var rect = dom.curveCanvas.getBoundingClientRect();
      var x = e.clientX - rect.left;
      var padL = 48;
      var padR = 132;
      var plotW = Math.max(80, rect.width - padL - padR);
      var clamped = Math.max(4, Math.min(12, Math.round(4 + ((x - padL) / plotW) * 8)));
      if (clamped !== state.window) {
        stopTimelinePlayback();
        state.activeTourStep = 0;
        syncTourHighlight();
        state.window = clamped;
        dom.windowRange.value = String(clamped);
        syncSliderCss(dom.windowRange);
        updateTelemetryAndInspector();
        updateNarrativeBanner();
        renderAllCanvases();
      }
    }

    var draggingCurve = false;
    dom.curveCanvas.addEventListener('pointerdown', function (e) {
      draggingCurve = true;
      scrubCurveFromEvent(e);
    });
    window.addEventListener('pointermove', function (e) {
      if (draggingCurve) scrubCurveFromEvent(e);
    });
    window.addEventListener('pointerup', function () {
      draggingCurve = false;
    });

    dom.shareBtn.addEventListener('click', function () {
      var shareUrl = buildShareUrl();
      if (window.history && window.history.replaceState) {
        window.history.replaceState(null, '', shareUrl);
      }
      var activeItem = getActiveItem();
      var activeSid = getItemSid(activeItem);
      dom.shareText.textContent = [
        'Semantic-ID & Catalog-Drift State (' + DOMAIN_LABELS[state.domain] + ')',
        'Tokenizer: ' + TOKENIZER_META[state.tokenizer].fullLabel + ' | Policy: ' + dom.policySelect.options[dom.policySelect.selectedIndex].text,
        'Window T' + state.window + ' Collision: ' + dom.metricCollPct.textContent + ' | Downstream: ' + dom.metricLifecycleImpact.textContent,
        'Item: "' + activeItem.title + '" \u2192 ' + formatSid(activeSid),
        'Interactive model: ' + shareUrl
      ].join('\n');
      if (typeof dom.shareDialog.showModal === 'function') dom.shareDialog.showModal();
    });

    dom.closeDialogBtn.addEventListener('click', function () { dom.shareDialog.close(); });

    if (!('closedBy' in HTMLDialogElement.prototype)) {
      dom.shareDialog.addEventListener('click', function (e) {
        if (e.target !== dom.shareDialog) return;
        var rect = dom.shareDialog.getBoundingClientRect();
        var inside = e.clientX >= rect.left && e.clientX <= rect.right && e.clientY >= rect.top && e.clientY <= rect.bottom;
        if (!inside) dom.shareDialog.close();
      });
    }

    dom.copyLinkBtn.addEventListener('click', function () {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(dom.shareText.textContent).then(function () {
          dom.copyLinkBtn.textContent = 'Copied to Clipboard';
          setTimeout(function () { dom.copyLinkBtn.textContent = 'Copy Summary & URL'; }, 1800);
        });
      }
    });

    dom.downloadPngBtn.addEventListener('click', function () {
      var out = document.createElement('canvas');
      out.width = 2400;
      out.height = 1350;
      drawSocialVideoFrame(out.getContext('2d'), 2400, 1350);
      var a = document.createElement('a');
      a.download = 'semantic-id-drift-' + state.domain + '-T' + state.window + '.png';
      a.href = out.toDataURL('image/png');
      a.click();
    });

    if (window.LabSocialRecorder) {
      window.LabSocialRecorder.create({
        barEl: dom.recBar,
        statusEl: dom.recStatus,
        aspectSelectEl: dom.recAspect,
        guidedBtnEl: dom.recGuidedBtn,
        manualBtnEl: dom.recManualBtn,
        modalBtnEl: dom.modalRecordBtn,
        closeModalFn: function () { dom.shareDialog.close(); },
        filePrefix: 'driftsid-semantic-id-lab',
        drawFrame: drawSocialVideoFrame,
        runGuidedScript: runGuided20sRecording
      });
    }

    if (dom.stageWrap) {
      if ('contentVisibility' in document.documentElement.style) {
        dom.stageWrap.addEventListener('contentvisibilityautostatechange', function (e) {
          state.isStageVisible = !e.skipped;
        });
      } else if ('IntersectionObserver' in window) {
        var io = new IntersectionObserver(function (entries) {
          entries.forEach(function (entry) { state.isStageVisible = entry.isIntersecting; });
        });
        io.observe(dom.stageWrap);
      }
    }

    if ('ResizeObserver' in window) {
      var ro = new ResizeObserver(function () { renderAllCanvases(); });
      ro.observe(dom.stageWrap);
    }
  }

  function init() {
    parseQueryState();
    bindEvents();

    fetch(DATA_URL)
      .then(function (res) { return res.json(); })
      .then(function (json) {
        state.data = json;
        populateItemDropdown();
        if (!state.hasUrlParams) {
          applyTourStep(1);
        } else {
          syncControlsFromState();
          updateTelemetryAndInspector();
          updateNarrativeBanner();
          renderAllCanvases();
        }
        requestAnimationFrame(tick);
      })
      .catch(function (err) {
        dom.inspectorItemTitle.textContent = 'Unable to load DriftSID-Bench sample: ' + err.message;
      });
  }

  init();
})();
