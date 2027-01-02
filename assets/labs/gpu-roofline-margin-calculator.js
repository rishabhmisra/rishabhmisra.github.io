/* ==========================================================================
   Lab 04: GPU Roofline, Prefix-Cache & Agent Gross-Margin Simulator (v2 Hardened)
   First-Principles Silicon Roofline + Pure #FFFFFF ZLab Vector Compositor
   ========================================================================== */
(function () {
  'use strict';

  var root = document.getElementById('grcLabRoot');
  if (!root) return;

  var GPUS = {
    h100: { name: 'H100 SXM5 (80 GB)', short: 'H100', vramTotal: 80, vramUsable: 76.5, bwTbs: 3.35, fp16Tflops: 989, fp8Tflops: 1979, rateHr: 2.85 },
    h200: { name: 'H200 SXM (141 GB)', short: 'H200', vramTotal: 141, vramUsable: 135.0, bwTbs: 4.80, fp16Tflops: 989, fp8Tflops: 1979, rateHr: 3.60 },
    b200: { name: 'B200 SXM (192 GB)', short: 'B200', vramTotal: 192, vramUsable: 184.0, bwTbs: 8.00, fp16Tflops: 2250, fp8Tflops: 4500, rateHr: 5.40 },
    l40s: { name: 'L40S PCIe (48 GB)', short: 'L40S', vramTotal: 48, vramUsable: 45.0, bwTbs: 0.864, fp16Tflops: 362, fp8Tflops: 733, rateHr: 1.15 }
  };

  var MODELS = {
    dense70b: { name: '70B Dense GQA-8', totalParamsB: 70.0, activeParamsB: 70.0, isMoe: false, kvFp16Kb: 328, layers: 80, dModel: 8192, outToks: 260 },
    moe235b: { name: '235B MoE (22B Active)', totalParamsB: 235.0, activeParamsB: 22.0, isMoe: true, kvFp16Kb: 72, layers: 64, dModel: 7168, outToks: 280 },
    dense8b: { name: '8B Dense GQA-8', totalParamsB: 8.0, activeParamsB: 8.0, isMoe: false, kvFp16Kb: 131, layers: 32, dModel: 4096, outToks: 220 }
  };

  var DEFAULT_SEAT_USD = 40;
  var DEFAULT_TASKS_PER_DAY = 101; // 101/workday * 22 workdays = 2,222 tasks/mo -> $18.00 / 1K tasks at $40/mo seat
  var SLM_FAST_PATH_PER_1K_USD = 0.24;
  var ONLINE_DUTY_UTILIZATION = 0.42; // Realistic p99 SLA burst headroom factor on production GPU fleets

  var dom = {
    stepBtns: [
      document.getElementById('grcStep1'),
      document.getElementById('grcStep2'),
      document.getElementById('grcStep3'),
      document.getElementById('grcStep4'),
      document.getElementById('grcStep5')
    ],
    byodDrawer: document.getElementById('grcByodDrawer'),
    narrativeTitle: document.getElementById('grcNarrativeTitle'),
    narrativeText: document.getElementById('grcNarrativeText'),
    narrativeActionWrap: document.getElementById('grcNarrativeActionWrap'),
    quickFixBtn: document.getElementById('grcQuickFixBtn'),
    jumpUploadBtn: document.getElementById('grcJumpUploadBtn'),
    dropzone: document.getElementById('grcDropzone'),
    uploadTitle: document.getElementById('grcUploadTitle'),
    uploadStatus: document.getElementById('grcUploadStatus'),
    fileInput: document.getElementById('grcFileInput'),
    browseFileBtn: document.getElementById('grcBrowseFileBtn'),
    downloadTemplateBtn: document.getElementById('grcDownloadTemplateBtn'),
    resetBuiltinBtn: document.getElementById('grcResetBuiltinBtn'),
    metricIntensity: document.getElementById('grcMetricIntensity'),
    metricRegime: document.getElementById('grcMetricRegime'),
    metricStep: document.getElementById('grcMetricStep'),
    metricTput: document.getElementById('grcMetricTput'),
    metricCost: document.getElementById('grcMetricCost'),
    metricNaiveCost: document.getElementById('grcMetricNaiveCost'),
    metricMargin: document.getElementById('grcMetricMargin'),
    metricBudget: document.getElementById('grcMetricBudget'),
    roofCanvas: document.getElementById('grcRoofCanvas'),
    batchCanvas: document.getElementById('grcBatchCanvas'),
    marginCanvas: document.getElementById('grcMarginCanvas'),
    roofMeta: document.getElementById('grcRoofMeta'),
    batchMeta: document.getElementById('grcBatchMeta'),
    marginBadge: document.getElementById('grcMarginBadge'),
    gpuSelect: document.getElementById('grcGpuSelect'),
    modelSelect: document.getElementById('grcModelSelect'),
    precSelect: document.getElementById('grcPrecSelect'),
    batchRange: document.getElementById('grcBatchRange'),
    batchVal: document.getElementById('grcBatchVal'),
    ctxRange: document.getElementById('grcCtxRange'),
    ctxVal: document.getElementById('grcCtxVal'),
    hopsRange: document.getElementById('grcHopsRange'),
    hopsVal: document.getElementById('grcHopsVal'),
    cacheRange: document.getElementById('grcCacheRange'),
    cacheVal: document.getElementById('grcCacheVal'),
    routerRange: document.getElementById('grcRouterRange'),
    routerVal: document.getElementById('grcRouterVal'),
    seatRange: document.getElementById('grcSeatRange'),
    seatVal: document.getElementById('grcSeatVal'),
    tasksDayRange: document.getElementById('grcTasksDayRange'),
    tasksDayVal: document.getElementById('grcTasksDayVal'),
    inspectorTitle: document.getElementById('grcInspectorTitle'),
    inspectorSub: document.getElementById('grcInspectorSub'),
    inspectorBox: document.getElementById('grcInspectorBox'),
    shareBtn: document.getElementById('grcShareBtn'),
    shareDialog: document.getElementById('grcShareDialog'),
    closeDialogBtn: document.getElementById('grcCloseDialogBtn'),
    shareText: document.getElementById('grcShareText'),
    copyLinkBtn: document.getElementById('grcCopyLinkBtn'),
    downloadPngBtn: document.getElementById('grcDownloadPngBtn'),
    modalRecordBtn: document.getElementById('grcModalRecordBtn'),
    recorderBar: document.getElementById('grcRecorderBar'),
    recStatus: document.getElementById('grcRecStatus'),
    recAspect: document.getElementById('grcRecAspect'),
    recGuidedBtn: document.getElementById('grcRecGuidedBtn'),
    recManualBtn: document.getElementById('grcRecManualBtn')
  };

  var state = {
    gpu: 'h100',
    model: 'dense70b',
    prec: 'fp16',
    batch: 8,
    ctx: 3072,
    hops: 1,
    cachePct: 0,
    routerPct: 0,
    seatUsd: DEFAULT_SEAT_USD,
    tasksPerDay: DEFAULT_TASKS_PER_DAY,
    customOutToks: null,
    uploadedLabel: '',
    customPresetTitle: '',
    activeStep: 1,
    calc: null
  };

  function getMonthlyTasks() {
    return Math.max(1, state.tasksPerDay * 22);
  }

  function getRevenuePer1K() {
    return Math.round(((state.seatUsd / getMonthlyTasks()) * 1000) * 100) / 100;
  }

  function syncRangeVars(el, text) {
    if (!el) return;
    el.style.setProperty('--attr-min', el.min || '0');
    el.style.setProperty('--attr-max', el.max || '100');
    el.style.setProperty('--control-value', el.value);
    if (text) el.setAttribute('aria-valuetext', text);
  }

  function bytesPerWeight(prec) {
    if (prec === 'fp16') return 2.0;
    if (prec === 'fp8') return 1.0;
    return 0.55;
  }

  function kvBytesPerTok(mod, prec) {
    var baseBytes = mod.kvFp16Kb * 1024;
    return prec === 'fp8' ? baseBytes * 0.5 : baseBytes;
  }

  function snapTp(rawGpus) {
    var valid = [1, 2, 4, 8, 16, 32];
    for (var i = 0; i < valid.length; i++) {
      if (valid[i] >= rawGpus) return valid[i];
    }
    return 32;
  }

  function chooseGpuCount(gpu, mod, prec, batch, ctx, cachePct) {
    var weightGb = (mod.totalParamsB * 1e9 * bytesPerWeight(prec)) / 1e9;
    var sharedFrac = (cachePct / 100) * 0.72;
    var effectiveSeqs = 1 + (batch - 1) * (1 - sharedFrac);
    var fullSeqGb = (ctx * kvBytesPerTok(mod, prec) * 1.04) / 1e9;
    var kvGb = effectiveSeqs * fullSeqGb;
    var totalVramGb = weightGb + kvGb;
    var tp = snapTp(Math.max(1, Math.ceil(totalVramGb / gpu.vramUsable)));
    var minWeightTp = snapTp(Math.max(1, Math.ceil((weightGb + fullSeqGb) / gpu.vramUsable)));

    var availGb = tp * gpu.vramUsable - weightGb;
    var maxBatchSameNode = availGb < fullSeqGb
      ? 1
      : (1 + Math.floor((availGb - fullSeqGb) / Math.max(1e-6, fullSeqGb * (1 - sharedFrac))));

    return {
      tp: tp,
      minWeightTp: minWeightTp,
      weightGb: weightGb,
      kvGb: kvGb,
      totalVramGb: totalVramGb,
      maxBatchSameNode: Math.max(1, maxBatchSameNode)
    };
  }

  function evalDecodePoint(gpu, mod, prec, batch, ctx, cachePct, minComparisonTp) {
    var sizing = chooseGpuCount(gpu, mod, prec, batch, ctx, cachePct);
    var tp = minComparisonTp ? Math.max(minComparisonTp, sizing.minWeightTp) : sizing.tp;
    var commEff = tp === 1 ? 0.92 : (tp === 2 ? 0.88 : (tp === 4 ? 0.84 : 0.79));
    if (gpu.short === 'L40S' && tp > 1) commEff *= 0.84;

    var effBwBytesPerSec = tp * gpu.bwTbs * 1e12 * commEff;
    var rawPeakTflops = prec === 'fp8' ? (tp * gpu.fp8Tflops) : (tp * gpu.fp16Tflops);
    var unpackCeilingFactor = prec === 'w4a16' ? 0.68 : 1.0;
    var effPeakFlops = rawPeakTflops * 1e12 * commEff * unpackCeilingFactor;

    var paramsReadB = mod.activeParamsB;
    if (mod.isMoe) {
      var sharedB = 4.0;
      var expertPoolB = mod.totalParamsB - sharedB;
      var perTokRoutedFrac = (mod.activeParamsB - sharedB) / expertPoolB;
      var unionFrac = 1 - Math.pow(1 - perTokRoutedFrac, batch);
      paramsReadB = sharedB + expertPoolB * unionFrac;
    }

    var sharedFrac = (cachePct / 100) * 0.72;
    var effKvBatch = 1 + (batch - 1) * (1 - sharedFrac);
    var weightBytes = paramsReadB * 1e9 * bytesPerWeight(prec);
    var kvBytes = effKvBatch * ctx * kvBytesPerTok(mod, prec);
    var totalBytes = weightBytes + kvBytes;

    var matmulFlops = 2 * batch * mod.activeParamsB * 1e9;
    var attnFlops = 4 * batch * ctx * mod.dModel * mod.layers;
    var totalFlops = matmulFlops + attnFlops;

    var intensity = totalFlops / Math.max(1, totalBytes);
    var ridgePoint = effPeakFlops / effBwBytesPerSec;

    var memTimeSec = totalBytes / effBwBytesPerSec;
    var compTimeSec = totalFlops / effPeakFlops;
    // Per-batch SRAM INT4->FP16 register dequantization ALU tax on W4A16 + sharp L4 roofline knee
    var sramUnpackSec = prec === 'w4a16' ? (0.000060 * batch * (mod.activeParamsB / 70.0) * (2.0 / Math.max(1, tp))) : 0;
    var launchSec = 0.0009 + (tp > 1 ? 0.0004 * Math.log2(tp) : 0);
    var kneeSec = Math.pow(Math.pow(memTimeSec, 4) + Math.pow(compTimeSec + sramUnpackSec, 4), 0.25);
    var stepSec = kneeSec + launchSec;
    var attainedTflops = (totalFlops / stepSec) / 1e12;

    return {
      tp: tp,
      weightGb: sizing.weightGb,
      kvGb: sizing.kvGb,
      totalVramGb: sizing.totalVramGb,
      maxBatchSameNode: sizing.maxBatchSameNode,
      intensity: intensity,
      ridgePoint: ridgePoint,
      effBwTbs: effBwBytesPerSec / 1e12,
      effPeakTflops: effPeakFlops / 1e12,
      attainedTflops: attainedTflops,
      stepMs: stepSec * 1000,
      tokPerSec: batch / stepSec
    };
  }

  function computeTaskCostPer1K(gpu, mod, prec, batch, ctx, hops, cachePct, routerPct) {
    var pt = evalDecodePoint(gpu, mod, prec, batch, ctx, cachePct, null);
    var effectiveNodeCostPerSec = (pt.tp * gpu.rateHr) / (3600 * ONLINE_DUTY_UTILIZATION);

    var uncachedBasePrefix = ctx * (1 - (cachePct / 100));
    var totalPrefillToks = 0;
    for (var h = 1; h <= hops; h++) {
      totalPrefillToks += uncachedBasePrefix + (h - 1) * 1050;
    }
    var outPerHop = state.customOutToks || mod.outToks;
    var totalDecodeToks = hops * outPerHop;

    var decodeCostPerTok = effectiveNodeCostPerSec / Math.max(1, pt.tokPerSec);
    var prefillThroughputTokSec = (pt.effPeakTflops * 1e12 * 0.56) / (2 * mod.activeParamsB * 1e9);
    var prefillCostPerTok = effectiveNodeCostPerSec / Math.max(1, prefillThroughputTokSec);

    var heavyTaskUsd = totalPrefillToks * prefillCostPerTok + totalDecodeToks * decodeCostPerTok;
    var heavyPer1K = heavyTaskUsd * 1000;

    var slmShare = routerPct / 100;
    var blendedPer1K = slmShare * SLM_FAST_PATH_PER_1K_USD + (1 - slmShare) * heavyPer1K;
    var revCap = getRevenuePer1K();
    return {
      point: pt,
      heavyPer1K: heavyPer1K,
      blendedPer1K: blendedPer1K,
      seatMonthlyCogsUsd: (blendedPer1K / 1000) * getMonthlyTasks(),
      grossMarginPct: ((revCap - blendedPer1K) / Math.max(0.01, revCap)) * 100
    };
  }

  function recomputeState() {
    var gpu = GPUS[state.gpu];
    var mod = MODELS[state.model];

    // Row 1 evaluates unoptimized naive serving (FP16 at moderate naive batch<=16, 0% cache, 0% SLM) so stacking continuous batching + FP8 in Row 3 shows true savings!
    var naiveBatch = Math.min(state.batch, 16);
    var r1Naive = computeTaskCostPer1K(gpu, mod, 'fp16', naiveBatch, state.ctx, state.hops, 0, 0);
    var r2Cache = computeTaskCostPer1K(gpu, mod, 'fp16', naiveBatch, state.ctx, state.hops, state.cachePct, 0);
    var r3Prec = computeTaskCostPer1K(gpu, mod, state.prec, state.batch, state.ctx, state.hops, state.cachePct, 0);
    var r4Active = computeTaskCostPer1K(gpu, mod, state.prec, state.batch, state.ctx, state.hops, state.cachePct, state.routerPct);

    // Find genuine W4A16 -> FP8 crossover batch (must have W4A16 faster at low batch first!)
    var compTp = r4Active.point.tp;
    var w4WinsLow = false;
    var crossBatch = null;
    for (var b = 1; b <= 160; b++) {
      var w4Ms = evalDecodePoint(gpu, mod, 'w4a16', b, state.ctx, state.cachePct, compTp).stepMs;
      var fp8Ms = evalDecodePoint(gpu, mod, 'fp8', b, state.ctx, state.cachePct, compTp).stepMs;
      if (w4Ms < fp8Ms - 0.15) w4WinsLow = true;
      if (w4WinsLow && fp8Ms < w4Ms) {
        crossBatch = b;
        break;
      }
    }

    state.calc = {
      gpu: gpu,
      mod: mod,
      compTp: compTp,
      active: r4Active,
      waterfall: [
        { lbl: '1. Unrouted FP16 baseline (0% cache)', usd: r1Naive.blendedPer1K },
        { lbl: '2. + Copy-on-Write prefix cache (' + state.cachePct + '%)', usd: r2Cache.blendedPer1K },
        { lbl: '3. + ' + state.prec.toUpperCase() + ' @ Batch ' + state.batch + ' & Paged KV', usd: r3Prec.blendedPer1K },
        { lbl: '4. + 15 ms SLM router (' + state.routerPct + '% deflected)', usd: r4Active.blendedPer1K }
      ],
      crossBatch: crossBatch
    };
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
     Pure-Vector ZLab Scene 1: Log-Log Silicon Roofline
     ------------------------------------------------------------------------ */
  function drawRooflineScene(ctx, w, h) {
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, w, h);

    var cObj = state.calc;
    if (!cObj) return;
    var pt = cObj.active.point;
    var tp = pt.tp;

    var padL = 64;
    var padR = 22;
    var padT = 22;
    var padB = 42;
    var pw = w - padL - padR;
    var ph = h - padT - padB;

    var minLogX = Math.log10(1);
    var maxLogX = Math.log10(2048);
    var minLogY = Math.log10(4);
    var maxLogY = Math.log10(32768);

    function xForI(val) {
      var lv = Math.log10(Math.max(1, Math.min(2048, val)));
      return padL + ((lv - minLogX) / (maxLogX - minLogX)) * pw;
    }
    function yForT(val) {
      var lv = Math.log10(Math.max(4, Math.min(32768, val)));
      return padT + (1 - (lv - minLogY) / (maxLogY - minLogY)) * ph;
    }

    var xRidge = xForI(pt.ridgePoint);
    ctx.fillStyle = '#FAF9F6';
    ctx.fillRect(xRidge, padT, Math.max(0, padL + pw - xRidge), ph);

    // Rotated Y-axis label with physical units
    ctx.save();
    ctx.translate(15, padT + ph * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = '#111111';
    ctx.font = '11px Arial, Helvetica, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Attained compute (TFLOP/s)', 0, 0);
    ctx.restore();

    var yTicks = [10, 100, 1000, 10000];
    ctx.font = '10.5px Arial, Helvetica, sans-serif';
    ctx.textAlign = 'right';
    for (var yi = 0; yi < yTicks.length; yi++) {
      var ty = yForT(yTicks[yi]);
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
      var yLbl = yTicks[yi] >= 1000 ? ((yTicks[yi] / 1000) + 'k') : String(yTicks[yi]);
      ctx.fillText(yLbl, padL - 7, ty + 3.5);
    }

    var xTicks = [2, 8, 32, 128, 512, 1024];
    ctx.textAlign = 'center';
    for (var xi = 0; xi < xTicks.length; xi++) {
      var tx = xForI(xTicks[xi]);
      ctx.save();
      ctx.setLineDash([3, 2.5]);
      ctx.strokeStyle = '#E2E8F0';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(tx, padT);
      ctx.lineTo(tx, padT + ph);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = '#334155';
      ctx.fillText(String(xTicks[xi]), tx, padT + ph + 17);
    }

    ctx.fillStyle = '#111111';
    ctx.font = '11px Arial, Helvetica, sans-serif';
    ctx.fillText('Operational intensity (FLOP / Byte, log scale)', padL + pw * 0.5, h - 7);

    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = '#64748B';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(xRidge, padT);
    ctx.lineTo(xRidge, padT + ph);
    ctx.stroke();
    ctx.restore();

    var fp16Point = evalDecodePoint(cObj.gpu, cObj.mod, 'fp16', state.batch, state.ctx, state.cachePct, tp);
    var w4Point = evalDecodePoint(cObj.gpu, cObj.mod, 'w4a16', state.batch, state.ctx, state.cachePct, tp);
    var fp8Point = evalDecodePoint(cObj.gpu, cObj.mod, 'fp8', state.batch, state.ctx, state.cachePct, tp);

    var roofs = [
      { key: 'fp8', peak: fp8Point.effPeakTflops, bw: fp8Point.effBwTbs, col: '#1b76d2', dash: state.prec === 'fp8' ? [] : [4, 3], lbl: 'Native FP8 ceiling', dy: -5 },
      { key: 'fp16', peak: fp16Point.effPeakTflops, bw: fp16Point.effBwTbs, col: '#483e8c', dash: state.prec === 'fp16' ? [] : [4, 3], lbl: 'FP16 ceiling', dy: -4 },
      { key: 'w4a16', peak: w4Point.effPeakTflops, bw: w4Point.effBwTbs, col: '#64748B', dash: state.prec === 'w4a16' ? [] : [3, 2.5], lbl: 'W4A16 (unpack cap)', dy: 12 }
    ];

    for (var ri = 0; ri < roofs.length; ri++) {
      var rf = roofs[ri];
      var isAct = rf.key === state.prec;
      ctx.save();
      ctx.strokeStyle = rf.col;
      ctx.lineWidth = isAct ? 2.3 : 1.35;
      ctx.setLineDash(rf.dash);
      ctx.beginPath();
      for (var s = 0; s <= 64; s++) {
        var intensityVal = Math.pow(10, minLogX + (s / 64) * (maxLogX - minLogX));
        var roofTflops = Math.min(rf.peak, intensityVal * rf.bw);
        var px = xForI(intensityVal);
        var py = yForT(roofTflops);
        if (s === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = rf.col;
      ctx.font = isAct ? 'bold 10.5px Arial, Helvetica, sans-serif' : '10px Arial, Helvetica, sans-serif';
      ctx.textAlign = 'right';
      var lblY = Math.max(padT + 11, Math.min(padT + ph - 6, yForT(rf.peak) + rf.dy));
      ctx.fillText(rf.lbl, padL + pw - 6, lblY);
    }

    // Despined open ZLab L-axes (left + bottom only)
    ctx.strokeStyle = '#111111';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(padL, padT);
    ctx.lineTo(padL, padT + ph);
    ctx.lineTo(padL + pw, padT + ph);
    ctx.stroke();

    var ox = xForI(pt.intensity);
    var oy = yForT(pt.attainedTflops);

    ctx.save();
    ctx.setLineDash([2.5, 2.5]);
    ctx.strokeStyle = '#C2410C';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(ox, oy);
    ctx.lineTo(ox, padT + ph);
    ctx.stroke();
    ctx.restore();

    ctx.beginPath();
    ctx.arc(ox, oy, 6.2, 0, Math.PI * 2);
    ctx.fillStyle = '#C2410C';
    ctx.fill();
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 1.6;
    ctx.stroke();

    var tag = 'Batch ' + state.batch + ': ' + Math.round(pt.attainedTflops) + ' TFLOP/s';
    ctx.font = 'bold 11px Arial, Helvetica, sans-serif';
    var tw = ctx.measureText(tag).width + 10;
    var labelSafeRight = padL + pw - 134;
    var bx;
    if (ox + 10 + tw <= labelSafeRight) {
      bx = ox + 10;
    } else if (ox - tw - 10 >= padL + 6) {
      bx = ox - tw - 10;
    } else {
      bx = Math.max(padL + 6, Math.min(padL + pw - tw - 6, ox - tw / 2));
    }
    var minSafeY = bx + tw > labelSafeRight ? Math.max(padT + 16, yForT(w4Point.effPeakTflops) + 22) : padT + 16;
    var by = Math.max(minSafeY, Math.min(padT + ph - 30, oy + (bx + tw > labelSafeRight ? 10 : -11)));
    ctx.fillStyle = 'rgba(255, 255, 255, 0.92)';
    ctx.fillRect(bx, by, tw, 19);
    ctx.fillStyle = '#9A3412';
    ctx.textAlign = 'left';
    ctx.fillText(tag, bx + 5, by + 13.5);

    ctx.fillStyle = '#475569';
    ctx.font = '10.5px Arial, Helvetica, sans-serif';
    ctx.fillText('HBM bandwidth-bound (< ridge)', padL + 10, padT + 16);
  }

  /* ------------------------------------------------------------------------
     Pure-Vector ZLab Scene 2: Per-Token Latency Crossover & KV-OOM Boundary
     ------------------------------------------------------------------------ */
  function drawBatchCrossoverScene(ctx, w, h) {
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, w, h);

    var cObj = state.calc;
    if (!cObj) return;
    var compTp = cObj.compTp;

    var padL = 52;
    var padR = 126;
    var padT = 22;
    var padB = 42;
    var pw = w - padL - padR;
    var ph = h - padT - padB;

    var fp16End = evalDecodePoint(cObj.gpu, cObj.mod, 'fp16', 160, state.ctx, state.cachePct, compTp).stepMs;
    var w4End = evalDecodePoint(cObj.gpu, cObj.mod, 'w4a16', 160, state.ctx, state.cachePct, compTp).stepMs;
    var peakMs = Math.max(fp16End, w4End);

    var tiers = [40, 60, 80, 120, 240, 480, 960, 1600];
    var yMax = 1600;
    for (var tIdx = 0; tIdx < tiers.length; tIdx++) {
      if (peakMs <= tiers[tIdx] * 0.94) { yMax = tiers[tIdx]; break; }
    }
    var stepY = yMax / 4;
    var yTicks = [stepY, stepY * 2, stepY * 3, yMax];

    function xForB(b) {
      return padL + ((b - 1) / 159) * pw;
    }
    function yForMs(ms) {
      var cl = Math.max(0, Math.min(yMax, ms));
      return padT + (1 - cl / yMax) * ph;
    }

    if (cObj.crossBatch && cObj.crossBatch > 2 && cObj.crossBatch < 156) {
      var xCross = xForB(cObj.crossBatch);
      ctx.fillStyle = '#EEF4FA';
      ctx.fillRect(xCross, padT, padL + pw - xCross, ph);
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = '#1b76d2';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(xCross, padT);
      ctx.lineTo(xCross, padT + ph);
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = '#1b76d2';
      ctx.font = 'bold 10.5px Arial, Helvetica, sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText('B\u2265' + cObj.crossBatch + ': FP8 beats W4A16', Math.min(xCross + 6, padL + pw - 124), padT + 15);
    }

    var maxB = cObj.active.point.maxBatchSameNode;
    var xOom = null;
    if (maxB < 158) {
      xOom = xForB(Math.max(1, maxB));
      ctx.save();
      ctx.setLineDash([3, 2]);
      ctx.strokeStyle = '#9A3412';
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(xOom, padT);
      ctx.lineTo(xOom, padT + ph);
      ctx.stroke();
      ctx.restore();
    }

    ctx.font = '10.5px Arial, Helvetica, sans-serif';
    ctx.textAlign = 'right';
    for (var ti = 0; ti < yTicks.length; ti++) {
      var ty = yForMs(yTicks[ti]);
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
      ctx.fillText(Math.round(yTicks[ti]) + ' ms', padL - 6, ty + 3.5);
    }

    var xTicks = [1, 32, 64, 96, 128, 160];
    ctx.textAlign = 'center';
    for (var xi = 0; xi < xTicks.length; xi++) {
      ctx.fillStyle = '#334155';
      ctx.fillText(String(xTicks[xi]), xForB(xTicks[xi]), padT + ph + 17);
    }
    ctx.fillStyle = '#111111';
    ctx.font = '11px Arial, Helvetica, sans-serif';
    ctx.fillText('Concurrent active decode batch size', padL + pw * 0.5, h - 7);

    // Despined open ZLab L-axes (left + bottom only)
    ctx.strokeStyle = '#111111';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(padL, padT);
    ctx.lineTo(padL, padT + ph);
    ctx.lineTo(padL + pw, padT + ph);
    ctx.stroke();

    var curves = [
      { key: 'fp16', col: '#483e8c', dash: [4, 3], lbl: 'FP16' },
      { key: 'w4a16', col: '#C2410C', dash: [], lbl: 'W4A16 INT4' },
      { key: 'fp8', col: '#1b76d2', dash: [], lbl: 'Native FP8' }
    ];

    var endLabels = [];
    for (var ci = 0; ci < curves.length; ci++) {
      var cv = curves[ci];
      var isAct = cv.key === state.prec;
      ctx.save();
      ctx.strokeStyle = cv.col;
      ctx.lineWidth = isAct ? 2.4 : 1.5;
      ctx.setLineDash(cv.dash);
      ctx.beginPath();
      var lastMs = 0;
      for (var b = 1; b <= 160; b += 3) {
        var ptC = evalDecodePoint(cObj.gpu, cObj.mod, cv.key, b, state.ctx, state.cachePct, compTp);
        lastMs = ptC.stepMs;
        var px = xForB(b);
        var py = yForMs(lastMs);
        if (b === 1) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      var endPt = evalDecodePoint(cObj.gpu, cObj.mod, cv.key, 160, state.ctx, state.cachePct, compTp);
      lastMs = endPt.stepMs;
      ctx.lineTo(xForB(160), yForMs(lastMs));
      ctx.stroke();
      ctx.restore();
      var tpSuffix = endPt.tp > compTp ? (' [' + endPt.tp + 'x]') : '';
      endLabels.push({ y: yForMs(lastMs), text: cv.lbl + tpSuffix + ' (' + Math.round(lastMs) + 'ms)', col: cv.col, bold: isAct });
    }

    endLabels.sort(function (a, b) { return a.y - b.y; });
    for (var li = 1; li < endLabels.length; li++) {
      if (endLabels[li].y - endLabels[li - 1].y < 14) endLabels[li].y = endLabels[li - 1].y + 14;
    }
    ctx.textAlign = 'left';
    for (var eli = 0; eli < endLabels.length; eli++) {
      ctx.font = endLabels[eli].bold ? 'bold 10.5px Arial, Helvetica, sans-serif' : '10.5px Arial, Helvetica, sans-serif';
      ctx.fillStyle = endLabels[eli].col;
      ctx.fillText(endLabels[eli].text, padL + pw + 7, endLabels[eli].y + 3.5);
    }

    var curX = xForB(state.batch);
    var curY = yForMs(cObj.active.point.stepMs);
    ctx.strokeStyle = '#111111';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(curX, padT);
    ctx.lineTo(curX, padT + ph);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(curX, curY, 5.2, 0, Math.PI * 2);
    ctx.fillStyle = '#C2410C';
    ctx.fill();
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 1.4;
    ctx.stroke();

    if (xOom !== null) {
      var oomTxt = compTp + 'x ' + cObj.gpu.short + ' KV ceiling';
      ctx.font = '10px Arial, Helvetica, sans-serif';
      var oomW = ctx.measureText(oomTxt).width + 10;
      var oomRight = Math.max(padL + oomW + 4, xOom - 4);
      var oomX = oomRight - oomW;
      var oomY = padT + ph - 21;
      ctx.fillStyle = '#FFFFFF';
      ctx.strokeStyle = '#FECACA';
      ctx.lineWidth = 1;
      ctx.fillRect(oomX, oomY, oomW, 15);
      ctx.strokeRect(oomX, oomY, oomW, 15);
      ctx.fillStyle = '#991B1B';
      ctx.textAlign = 'left';
      ctx.fillText(oomTxt, oomX + 5, oomY + 11);
    }
  }

  /* ------------------------------------------------------------------------
     Pure-Vector ZLab Scene 3: Gross-Margin Unit-Economics Waterfall
     ------------------------------------------------------------------------ */
  function drawMarginWaterfallScene(ctx, w, h) {
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, w, h);

    var cObj = state.calc;
    if (!cObj) return;

    var padL = 290;
    var padR = 154;
    var padT = 28; // Generous top margin so ceiling label sits ABOVE plot frame (never overlapped by Row 1 bar!)
    var padB = 30;
    var pw = w - padL - padR;
    var ph = h - padT - padB;

    var revPer1K = getRevenuePer1K();
    var maxBarUsd = 0;
    for (var i = 0; i < cObj.waterfall.length; i++) {
      if (cObj.waterfall[i].usd > maxBarUsd) maxBarUsd = cObj.waterfall[i].usd;
    }
    var xMax = Math.max(25, Math.ceil(Math.max(maxBarUsd * 1.08, revPer1K * 1.3) / 10) * 10);

    function xForUsd(usd) {
      var cl = Math.max(0, Math.min(xMax, usd));
      return padL + (cl / xMax) * pw;
    }

    var xRev = xForUsd(revPer1K);
    ctx.fillStyle = '#FAF2EE';
    ctx.fillRect(xRev, padT, padL + pw - xRev, ph);

    var stepUsd = xMax <= 30 ? 5 : (xMax <= 60 ? 10 : (xMax <= 120 ? 20 : 40));
    ctx.font = '10.5px Arial, Helvetica, sans-serif';
    ctx.textAlign = 'center';
    for (var tick = 0; tick <= xMax; tick += stepUsd) {
      var tx = xForUsd(tick);
      ctx.save();
      ctx.setLineDash([3, 2.5]);
      ctx.strokeStyle = '#CBD5E1';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(tx, padT);
      ctx.lineTo(tx, padT + ph);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = '#334155';
      ctx.fillText('$' + tick, tx, padT + ph + 18);
    }

    ctx.save();
    ctx.setLineDash([5, 3]);
    ctx.strokeStyle = '#111111';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(xRev, padT - 4);
    ctx.lineTo(xRev, padT + ph);
    ctx.stroke();
    ctx.restore();

    // Label cleanly ABOVE the top border so Row 1 bar can never paint over it!
    ctx.fillStyle = '#111111';
    ctx.font = 'bold 11px Arial, Helvetica, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('$' + revPer1K.toFixed(0) + ' / 1K ($' + state.seatUsd + '/mo seat ceiling, negative margin right \u2192)', Math.min(padL + pw - 155, Math.max(padL + 155, xRev)), 16);

    // Despined open ZLab L-axes (left + bottom only)
    ctx.strokeStyle = '#111111';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(padL, padT);
    ctx.lineTo(padL, padT + ph);
    ctx.lineTo(padL + pw, padT + ph);
    ctx.stroke();

    var rows = cObj.waterfall;
    var rowH = ph / rows.length;
    var barH = Math.min(19, rowH * 0.56);
    var barColors = ['#dc8969', '#483e8c', '#64748B', cObj.active.grossMarginPct >= 55 ? '#1b76d2' : (cObj.active.grossMarginPct >= 0 ? '#D97706' : '#C2410C')];

    for (var ri = 0; ri < rows.length; ri++) {
      var r = rows[ri];
      var cy = padT + (ri + 0.5) * rowH;
      var bw = Math.max(3, xForUsd(r.usd) - padL);

      ctx.textAlign = 'right';
      ctx.fillStyle = '#111111';
      ctx.font = ri === 3 ? 'bold 11.5px Arial, Helvetica, sans-serif' : '11.5px Arial, Helvetica, sans-serif';
      ctx.fillText(r.lbl, padL - 12, cy + 4);

      ctx.fillStyle = barColors[ri];
      ctx.fillRect(padL, cy - barH * 0.5, bw, barH);
      ctx.strokeStyle = '#111111';
      ctx.lineWidth = 1.05;
      ctx.strokeRect(padL, cy - barH * 0.5, bw, barH);

      var gm = ((revPer1K - r.usd) / Math.max(0.01, revPer1K)) * 100;
      ctx.textAlign = 'left';
      ctx.fillStyle = gm >= 55 ? '#1b76d2' : (gm >= 0 ? '#92400E' : '#9A3412');
      ctx.font = ri === 3 ? 'bold 11.5px "JetBrains Mono", monospace' : '11px "JetBrains Mono", monospace';
      ctx.fillText('$' + r.usd.toFixed(2) + ' (' + (gm >= 0 ? '+' : '') + gm.toFixed(0) + '% GM)', padL + pw + 10, cy + 4);
    }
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
    var cObj = state.calc;
    var pt = cObj.active.point;
    var act = cObj.active;

    if (state.activeStep === 1) {
      dom.narrativeTitle.textContent = 'Preset 1: Why 70B FP16 decode is starved by HBM bandwidth, not FLOPs';
      dom.narrativeText.textContent = 'At Batch 8 on ' + pt.tp + 'x H100 SXM5, streaming 140 GB of FP16 weights yields an operational intensity of ' + pt.intensity.toFixed(1) + ' FLOP/Byte vs. H100\'s ' + Math.round(pt.ridgePoint) + ' FLOP/Byte ridge point - leaving Tensor Cores ~97% idle.';
      dom.quickFixBtn.textContent = 'Apply Full Production Stack (+90% GM)';
      dom.narrativeActionWrap.hidden = false;
    } else if (state.activeStep === 2) {
      dom.narrativeTitle.textContent = 'Preset 2: Past Batch ~' + (cObj.crossBatch || 64) + ', W4A16 SRAM unpacking loses to Native FP8';
      dom.narrativeText.textContent = 'In Figure (b), W4A16 (terracotta) beats FP8 at low concurrency, yet at Batch ' + state.batch + ' kernels cross into compute saturation and INT4-to-FP16 bit unpacking trails native Hopper FP8 Tensor Cores (blue).';
      dom.quickFixBtn.textContent = 'Apply Full Production Stack (+90% GM)';
      dom.narrativeActionWrap.hidden = false;
    } else if (state.activeStep === 3) {
      dom.narrativeTitle.textContent = 'Preset 3: Power-user multi-hop SaaS seat inversion (' + act.grossMarginPct.toFixed(0) + '% GM on $' + state.seatUsd + '/mo seat)';
      dom.narrativeText.textContent = 'A top-decile power user running ' + state.tasksPerDay + ' 5-hop workflows/workday (' + getMonthlyTasks().toLocaleString() + '/mo) over 11K+ uncached tokens burns $' + act.seatMonthlyCogsUsd.toFixed(2) + '/seat/month ($' + act.blendedPer1K.toFixed(2) + '/1K vs. $' + getRevenuePer1K().toFixed(2) + '/1K seat ceiling).';
      dom.quickFixBtn.textContent = 'Apply Full Production Stack (+90% GM)';
      dom.narrativeActionWrap.hidden = false;
    } else if (state.activeStep === 4) {
      var cutX = (cObj.waterfall[0].usd / Math.max(0.05, act.blendedPer1K)).toFixed(1);
      dom.narrativeTitle.textContent = 'Preset 4: 75% CoW prefix cache + Native FP8 + 15 ms SLM gate restores +' + act.grossMarginPct.toFixed(0) + '% gross margin';
      dom.narrativeText.textContent = 'Keeping the exact same 5-hop power-seat workload (Row 1 still shows $' + cObj.waterfall[0].usd.toFixed(2) + '/1K naive burn), ordering tool schemas first, batching in FP8, and routing 80% routine queries via a 15 ms SLM cuts cost ' + cutX + 'x to $' + act.seatMonthlyCogsUsd.toFixed(2) + '/seat/month ($' + act.blendedPer1K.toFixed(2) + '/1K).';
      dom.narrativeActionWrap.hidden = true;
    } else if (state.activeStep === 5) {
      dom.narrativeTitle.textContent = 'Preset 5: Post-MCP $40/mo Seat Trap (18K upfront tool schemas x 6 reasoning hops @ 25% Byte-0 cache)';
      dom.narrativeText.textContent = 'Unpruned 50-tool MCP prefix + 2,200 reasoning/output tokens per hop across ' + state.tasksPerDay + ' workflows/workday (' + getMonthlyTasks().toLocaleString() + '/mo) burns $' + act.seatMonthlyCogsUsd.toFixed(2) + '/seat/mo (' + act.grossMarginPct.toFixed(0) + '% GM on a $' + state.seatUsd + ' seat). Click to prune to top-5 tools + 85% immutable Byte-0 cache + 80% 15 ms SLM gate.';
      dom.quickFixBtn.textContent = 'Apply Above-the-MCP-Line Stack';
      dom.narrativeActionWrap.hidden = false;
    } else {
      var prefixLbl = state.uploadedLabel
        ? ('Uploaded Log (' + state.uploadedLabel + ') - ')
        : (state.customPresetTitle ? (state.customPresetTitle + ': ') : 'Custom Configuration: ');
      dom.narrativeTitle.textContent = prefixLbl + pt.tp + 'x ' + cObj.gpu.short + ', ' + cObj.mod.name + ' (' + state.prec.toUpperCase() + ', Batch ' + state.batch + ')';
      dom.narrativeText.textContent = 'Intensity: ' + pt.intensity.toFixed(1) + ' Ops/Byte (' + pt.stepMs.toFixed(1) + ' ms/tok), ' + state.hops + ' hop(s), ' + state.cachePct + '% prefix cache, ' + state.routerPct + '% SLM -> $' + act.seatMonthlyCogsUsd.toFixed(2) + '/seat/mo ($' + act.blendedPer1K.toFixed(2) + '/1K, ' + (act.grossMarginPct >= 0 ? '+' : '') + act.grossMarginPct.toFixed(1) + '% GM).';
      dom.quickFixBtn.textContent = 'Apply Full Production Stack';
      dom.narrativeActionWrap.hidden = act.grossMarginPct >= 75;
    }
  }

  function updateHud() {
    var cObj = state.calc;
    var pt = cObj.active.point;
    var act = cObj.active;

    dom.batchVal.textContent = 'Batch ' + state.batch;
    dom.ctxVal.textContent = state.ctx.toLocaleString() + ' tok';
    dom.hopsVal.textContent = state.hops + (state.hops === 1 ? ' hop (RAG)' : ' hops (Agent)');
    dom.cacheVal.textContent = state.cachePct + '% cached';
    dom.routerVal.textContent = state.routerPct + '% routed';
    if (dom.seatVal) dom.seatVal.textContent = '$' + state.seatUsd + ' / mo';
    if (dom.tasksDayVal) dom.tasksDayVal.textContent = state.tasksPerDay + '/d (' + getMonthlyTasks().toLocaleString() + '/mo)';

    syncRangeVars(dom.batchRange, 'Batch size ' + state.batch);
    syncRangeVars(dom.ctxRange, state.ctx + ' context tokens');
    syncRangeVars(dom.hopsRange, state.hops + ' agent reasoning hops');
    syncRangeVars(dom.cacheRange, state.cachePct + ' percent prefix cache');
    syncRangeVars(dom.routerRange, state.routerPct + ' percent SLM routing');
    syncRangeVars(dom.seatRange, state.seatUsd + ' dollars per month');
    syncRangeVars(dom.tasksDayRange, state.tasksPerDay + ' workflows per workday');

    dom.metricIntensity.textContent = pt.intensity.toFixed(1) + ' Ops/B';
    var isCompBound = pt.intensity >= pt.ridgePoint * 0.55 || (state.prec === 'w4a16' && cObj.crossBatch && state.batch >= cObj.crossBatch);
    dom.metricIntensity.className = 'ds-stat-value ' + (isCompBound ? 'stat-tone-warn' : '');
    dom.metricRegime.textContent = (isCompBound ? 'Compute/unpack-bound' : 'Memory-bound') + ' (ridge: ' + Math.round(pt.ridgePoint) + ' Ops/B)';

    dom.metricStep.textContent = pt.stepMs.toFixed(1) + ' ms / tok';
    dom.metricTput.textContent = Math.round(pt.tokPerSec).toLocaleString() + ' tok/s on ' + pt.tp + 'x ' + cObj.gpu.short + ' (' + pt.totalVramGb.toFixed(0) + ' GB)';

    var revCap = getRevenuePer1K();
    dom.metricCost.textContent = '$' + act.blendedPer1K.toFixed(2) + ' / 1K';
    dom.metricCost.className = 'ds-stat-value ' + (act.blendedPer1K <= revCap * 0.39 ? 'stat-tone-good' : (act.blendedPer1K <= revCap ? 'stat-tone-warn' : 'stat-tone-bad'));
    var naiveUsd = cObj.waterfall[0].usd;
    var cutFactor = naiveUsd / Math.max(0.05, act.blendedPer1K);
    dom.metricNaiveCost.textContent = cutFactor >= 1.15
      ? (cutFactor.toFixed(1) + 'x cheaper than $' + naiveUsd.toFixed(2) + ' baseline')
      : ('Baseline FP16 unrouted: $' + naiveUsd.toFixed(2) + ' / 1K');

    var gm = act.grossMarginPct;
    dom.metricMargin.textContent = (gm >= 0 ? '+' : '') + gm.toFixed(1) + '%';
    dom.metricMargin.className = 'ds-stat-value ' + (gm >= 65 ? 'stat-tone-good' : (gm >= 15 ? 'stat-tone-warn' : 'stat-tone-bad'));
    dom.metricBudget.textContent = 'Seat COGS $' + act.seatMonthlyCogsUsd.toFixed(2) + '/mo vs $' + state.seatUsd + ' ($' + revCap.toFixed(2) + '/1K)';

    dom.roofMeta.textContent = pt.tp + 'x ' + cObj.gpu.short + ' (' + pt.effBwTbs.toFixed(1) + ' TB/s eff.)';
    dom.batchMeta.textContent = cObj.crossBatch ? ('FP8 overtakes W4A16 @ Batch ' + cObj.crossBatch) : 'W4A16 memory-bound across range';

    if (gm >= 65) {
      dom.marginBadge.textContent = 'Software-Grade Margin (' + gm.toFixed(0) + '%)';
      dom.marginBadge.className = 'lab-status-pill';
    } else if (gm >= 0) {
      dom.marginBadge.textContent = 'Compressed Margin (' + gm.toFixed(0) + '%)';
      dom.marginBadge.className = 'lab-status-pill is-warn';
    } else {
      dom.marginBadge.textContent = 'Negative Margin Bleed (' + gm.toFixed(0) + '%)';
      dom.marginBadge.className = 'lab-status-pill is-bad';
    }

    syncTourButtons();
    updateDynamicNarrative();

    dom.inspectorTitle.textContent =
      pt.tp + 'x ' + cObj.gpu.name + ' required (' + pt.weightGb.toFixed(1) + ' GB weights + ' + pt.kvGb.toFixed(1) + ' GB Paged KV)';
    var precAdvice;
    if (state.prec === 'w4a16' && cObj.crossBatch && state.batch >= cObj.crossBatch) {
      precAdvice = 'Regime alert: at Batch ' + state.batch + ' (>= Batch ' + cObj.crossBatch + '), W4A16 SRAM bit-unpacking trails Native FP8. Switch precision dropdown to Native FP8.';
    } else if (state.prec === 'fp16' && state.batch < 48) {
      precAdvice = 'Bandwidth alert: Tensor Cores are >90% idle waiting on FP16 HBM reads. Switch to W4A16 INT4 or Native FP8 to shrink weight transfers 2x-4x.';
    } else {
      precAdvice = 'Precision fit: ' + state.prec.toUpperCase() + ' aligns cleanly with Batch ' + state.batch + ' operational intensity (' + pt.intensity.toFixed(1) + ' FLOP/Byte).';
    }
    if (state.cachePct > 0 && state.cachePct < 22) {
      precAdvice += ' | Cache write-fee warning: ' + state.cachePct + '% hit rate sits below the 21.7% API prompt-cache write-fee breakeven (1.25x write vs 0.10x read).';
    }
    dom.inspectorSub.textContent = precAdvice;

    dom.inspectorBox.textContent =
      'Max non-OOM batch on ' + pt.tp + 'x ' + cObj.gpu.short + ': Batch ' + pt.maxBatchSameNode +
      ' | Dedicated node rate: $' + (pt.tp * cObj.gpu.rateHr).toFixed(2) + '/hr.';
    dom.inspectorBox.style.backgroundColor = gm >= 65 ? '#ECFDF5' : (gm >= 0 ? '#FFFBEB' : '#FEF2F2');
    dom.inspectorBox.style.borderColor = gm >= 65 ? '#A7F3D0' : (gm >= 0 ? '#FDE68A' : '#FECACA');
    dom.inspectorBox.style.color = gm >= 65 ? '#065F46' : (gm >= 0 ? '#92400E' : '#991B1B');
  }

  function renderAll() {
    recomputeState();
    updateHud();

    var s1 = prepCanvas(dom.roofCanvas, 540, 320);
    drawRooflineScene(s1.ctx, s1.w, s1.h);

    var s2 = prepCanvas(dom.batchCanvas, 540, 320);
    drawBatchCrossoverScene(s2.ctx, s2.w, s2.h);

    var s3 = prepCanvas(dom.marginCanvas, 1100, 232);
    drawMarginWaterfallScene(s3.ctx, s3.w, s3.h);
  }

  function syncControlsFromState() {
    dom.gpuSelect.value = state.gpu;
    dom.modelSelect.value = state.model;
    dom.precSelect.value = state.prec;
    dom.batchRange.value = String(state.batch);
    dom.ctxRange.value = String(state.ctx);
    dom.hopsRange.value = String(state.hops);
    dom.cacheRange.value = String(state.cachePct);
    dom.routerRange.value = String(state.routerPct);
    if (dom.seatRange) dom.seatRange.value = String(state.seatUsd);
    if (dom.tasksDayRange) dom.tasksDayRange.value = String(state.tasksPerDay);
  }

  function applyStep(stepNum) {
    state.activeStep = stepNum;
    state.customOutToks = null;
    state.uploadedLabel = '';
    state.customPresetTitle = '';
    state.seatUsd = DEFAULT_SEAT_USD;
    state.tasksPerDay = DEFAULT_TASKS_PER_DAY;

    if (stepNum === 1) {
      state.gpu = 'h100';
      state.model = 'dense70b';
      state.prec = 'fp16';
      state.batch = 8;
      state.ctx = 3072; // Fits cleanly on 2x H100 (148.5 GB)!
      state.hops = 1;
      state.cachePct = 0;
      state.routerPct = 0;
    } else if (stepNum === 2) {
      state.gpu = 'h100';
      state.model = 'dense70b';
      state.prec = 'w4a16';
      state.batch = 96;
      state.ctx = 3072;
      state.hops = 1;
      state.cachePct = 40;
      state.routerPct = 0;
    } else if (stepNum === 3) {
      state.gpu = 'h100';
      state.model = 'dense70b';
      state.prec = 'fp16';
      state.batch = 16;
      state.ctx = 11264;
      state.hops = 5;
      state.cachePct = 0;
      state.routerPct = 0;
    } else if (stepNum === 4) {
      state.gpu = 'h100';
      state.model = 'dense70b';
      state.prec = 'fp8';
      state.batch = 64;
      state.ctx = 11264; // Same 5-hop workload as Step 3 so Row 1 stays at $49.86/1K!
      state.hops = 5;
      state.cachePct = 75;
      state.routerPct = 80;
    } else if (stepNum === 5) {
      state.gpu = 'h100';
      state.model = 'dense70b';
      state.prec = 'fp16';
      state.batch = 8;
      state.ctx = 18432;
      state.hops = 6;
      state.cachePct = 25;
      state.routerPct = 0;
      state.seatUsd = 40;
      state.tasksPerDay = 20;
      state.customOutToks = 2200;
    }

    if (window.history && window.history.replaceState) {
      var u = new URL(window.location.href);
      if (stepNum === 5) u.searchParams.set('preset', 'post-mcp-40-seat');
      else u.searchParams.delete('preset');
      window.history.replaceState({}, '', u.toString());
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
    if (!state.calc) recomputeState();
    var cObj = state.calc;
    var pt = cObj.active.point;
    var gm = cObj.active.grossMarginPct;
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
    c.fillText('Sculpting Intelligence by Afterdays - Silicon Roofline & Post-MCP Unit Economics', pad, 31);

    c.fillStyle = '#475569';
    c.font = '13px Arial, Helvetica, sans-serif';
    c.textAlign = 'right';
    c.fillText(pt.tp + 'x ' + cObj.gpu.name + ', ' + cObj.mod.name + ' (' + state.prec.toUpperCase() + ')', LW - pad, 31, LW * 0.48);
    c.textAlign = 'left';

    c.fillStyle = '#0F172A';
    c.font = 'bold ' + (isPortrait ? '27px' : '29px') + ' Arial, Helvetica, sans-serif';
    c.fillText('GPU Roofline, Prefix-Cache & Agent Gross-Margin Simulator', pad, 62);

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
      { k: 'Operational intensity', v: dom.metricIntensity.textContent, col: '#0F172A' },
      { k: 'Decode step latency', v: dom.metricStep.textContent, col: '#1b76d2' },
      { k: 'Serving cost / 1K tasks', v: dom.metricCost.textContent, col: cObj.active.blendedPer1K <= 7 ? '#047857' : '#B45309' },
      { k: 'Implied AI gross margin', v: dom.metricMargin.textContent, col: gm >= 60 ? '#047857' : (gm >= 0 ? '#B45309' : '#B91C1C') }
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
      drawExportSubpanel(c, pad, 180, contentW, 390, '(a) Log-Log GPU Silicon Roofline (TFLOP/s vs. Ops/Byte)', dom.roofMeta.textContent, 740, 290, drawRooflineScene);
      drawExportSubpanel(c, pad, 586, contentW, 390, '(b) Precision Crossover & KV-OOM Boundary Across Batch', dom.batchMeta.textContent, 740, 290, drawBatchCrossoverScene);
      drawExportSubpanel(c, pad, 992, contentW, 300, '(c) Unit-Economics Waterfall ($ / 1,000 User Tasks)', dom.marginBadge.textContent, 1100, 232, drawMarginWaterfallScene);
    } else {
      var gap = 16;
      var halfW = (contentW - gap) * 0.5;
      drawExportSubpanel(c, pad, 178, halfW, 392, '(a) Log-Log GPU Silicon Roofline (TFLOP/s vs. Ops/Byte)', dom.roofMeta.textContent, 540, 320, drawRooflineScene);
      drawExportSubpanel(c, pad + halfW + gap, 178, halfW, 392, '(b) Precision Crossover & KV-OOM Boundary Across Batch', dom.batchMeta.textContent, 540, 320, drawBatchCrossoverScene);
      drawExportSubpanel(c, pad, 584, contentW, 266, '(c) Unit-Economics Waterfall: Serving Cost per 1,000 User Tasks vs. SaaS Revenue Ceiling', dom.marginBadge.textContent, 1100, 232, drawMarginWaterfallScene);
    }

    c.textBaseline = 'alphabetic';
    c.fillStyle = '#475569';
    c.font = '13.5px Arial, Helvetica, sans-serif';
    c.textAlign = 'left';
    c.fillText('rishabhmisra.github.io/labs/gpu-roofline-margin-calculator/', pad, LH - 16);
    c.fillStyle = '#0F172A';
    c.font = 'bold 13.5px Arial, Helvetica, sans-serif';
    c.textAlign = 'right';
    c.fillText('Rishabh Misra - Sculpting Intelligence by Afterdays', LW - pad, LH - 16);
    c.restore();
  }

  function buildShareSummary() {
    var cObj = state.calc;
    var pt = cObj.active.point;
    var url = new URL(window.location.href);
    url.searchParams.set('gpu', state.gpu);
    url.searchParams.set('model', state.model);
    url.searchParams.set('prec', state.prec);
    url.searchParams.set('batch', String(state.batch));
    url.searchParams.set('ctx', String(state.ctx));
    url.searchParams.set('hops', String(state.hops));
    url.searchParams.set('cache', String(state.cachePct));
    url.searchParams.set('router', String(state.routerPct));
    url.searchParams.set('seat', String(state.seatUsd));
    url.searchParams.set('tpd', String(state.tasksPerDay));
    url.searchParams.delete('record');

    return [
      'GPU Roofline & Unit-Economics Audit (' + pt.tp + 'x ' + cObj.gpu.name + ', ' + cObj.mod.name + ')',
      '- Precision & Concurrency: ' + state.prec.toUpperCase() + ' @ Batch ' + state.batch + ' (' + pt.intensity.toFixed(1) + ' Ops/Byte, ' + pt.stepMs.toFixed(1) + ' ms/tok)',
      '- Workload: ' + state.hops + ' hop(s) x ' + state.ctx.toLocaleString() + ' ctx | CoW prefix cache: ' + state.cachePct + '% | 15ms SLM router: ' + state.routerPct + '%',
      '- Unit cost: $' + cObj.active.blendedPer1K.toFixed(2) + ' / 1K tasks ($' + cObj.active.seatMonthlyCogsUsd.toFixed(2) + '/seat/mo vs. $' + state.seatUsd + '/mo seat)',
      '- Implied AI Gross Margin (@ $' + getRevenuePer1K().toFixed(2) + '/1K seat ceiling): ' + (cObj.active.grossMarginPct >= 0 ? '+' : '') + cObj.active.grossMarginPct.toFixed(1) + '%',
      'Reproducible preset: ' + url.toString()
    ].join('\n');
  }

  function downloadScorecardPng() {
    var out = document.createElement('canvas');
    out.width = 2400;
    out.height = 1350;
    drawSocialFrame(out.getContext('2d'), 2400, 1350);
    var a = document.createElement('a');
    a.download = 'gpu-roofline-margin-' + state.gpu + '-' + state.model + '.png';
    a.href = out.toDataURL('image/png');
    a.click();
  }

  function runGuided20sRecording(doneCb) {
    var timers = [];
    applyStep(1);
    timers.push(setTimeout(function () { applyStep(2); }, 5000));
    timers.push(setTimeout(function () { applyStep(3); }, 10000));
    timers.push(setTimeout(function () { applyStep(4); }, 15000));
    timers.push(setTimeout(doneCb, 20000));
    return function cleanup() {
      for (var i = 0; i < timers.length; i++) clearTimeout(timers[i]);
    };
  }

  /* ------------------------------------------------------------------------
     Interactive Event Listeners & Exact Log-X / Linear-B Drag Scrubbing
     ------------------------------------------------------------------------ */
  for (var si = 0; si < dom.stepBtns.length; si++) {
    (function (stepNum) {
      if (dom.stepBtns[stepNum - 1]) {
        dom.stepBtns[stepNum - 1].addEventListener('click', function () { applyStep(stepNum); });
      }
    })(si + 1);
  }
  dom.quickFixBtn.addEventListener('click', function () {
    if (state.activeStep === 5) {
      state.activeStep = 0;
      state.prec = 'fp8';
      state.batch = 64;
      state.ctx = 3072;
      state.hops = 4;
      state.cachePct = 85;
      state.routerPct = 80;
      state.customOutToks = 1100;
      state.uploadedLabel = '';
      state.customPresetTitle = 'Above-the-MCP-Line Stack (Top-5 lazy tools, 85% Byte-0 cache, 80% 15ms SLM)';
      syncControlsFromState();
      renderAll();
      return;
    }
    applyStep(4);
  });

  function onManualParamChange(fn) {
    return function () {
      state.activeStep = 0;
      state.customPresetTitle = '';
      fn();
      renderAll();
    };
  }

  dom.gpuSelect.addEventListener('change', onManualParamChange(function () { state.gpu = dom.gpuSelect.value; }));
  dom.modelSelect.addEventListener('change', onManualParamChange(function () { state.model = dom.modelSelect.value; }));
  dom.precSelect.addEventListener('change', onManualParamChange(function () { state.prec = dom.precSelect.value; }));
  dom.batchRange.addEventListener('input', onManualParamChange(function () { state.batch = parseInt(dom.batchRange.value, 10) || 8; }));
  dom.ctxRange.addEventListener('input', onManualParamChange(function () { state.ctx = parseInt(dom.ctxRange.value, 10) || 3072; }));
  dom.hopsRange.addEventListener('input', onManualParamChange(function () { state.hops = parseInt(dom.hopsRange.value, 10) || 1; }));
  dom.cacheRange.addEventListener('input', onManualParamChange(function () { state.cachePct = parseInt(dom.cacheRange.value, 10) || 0; }));
  dom.routerRange.addEventListener('input', onManualParamChange(function () { state.routerPct = parseInt(dom.routerRange.value, 10) || 0; }));
  if (dom.seatRange) {
    dom.seatRange.addEventListener('input', onManualParamChange(function () { state.seatUsd = parseInt(dom.seatRange.value, 10) || DEFAULT_SEAT_USD; }));
  }
  if (dom.tasksDayRange) {
    dom.tasksDayRange.addEventListener('input', onManualParamChange(function () { state.tasksPerDay = parseInt(dom.tasksDayRange.value, 10) || DEFAULT_TASKS_PER_DAY; }));
  }

  /* ------------------------------------------------------------------------
     100% Client-Side API / LiteLLM / vLLM Token-Log Dropzone Parser
     ------------------------------------------------------------------------ */
  function pickNum(obj, keys) {
    for (var i = 0; i < keys.length; i++) {
      var v = obj[keys[i]];
      if (v === undefined && obj.usage && obj.usage[keys[i]] !== undefined) v = obj.usage[keys[i]];
      if (v !== undefined && v !== null && String(v).trim() !== '') {
        var n = parseFloat(v);
        if (!isNaN(n) && n >= 0) return n;
      }
    }
    return null;
  }

  function parseUsageLogText(rawText, fileName) {
    var trimmed = String(rawText || '').trim();
    if (!trimmed) throw new Error('File is empty.');

    // Support zero-PII MCP tools/list JSON manifests directly (no raw prompt logs required)
    if (trimmed[0] === '{' || trimmed[0] === '[') {
      try {
        var parsedJson = JSON.parse(trimmed);
        var mcpTools = Array.isArray(parsedJson)
          ? (parsedJson.length > 0 && parsedJson[0] && (parsedJson[0].inputSchema || parsedJson[0].input_schema) ? parsedJson : null)
          : (parsedJson && Array.isArray(parsedJson.tools) ? parsedJson.tools : null);
        if (mcpTools && mcpTools.length > 0) {
          var serialized = JSON.stringify(mcpTools);
          var utf8Bytes = typeof TextEncoder !== 'undefined' ? new TextEncoder().encode(serialized).length : serialized.length;
          var estTokens = Math.max(256, Math.round(utf8Bytes / 2.5));
          var naiveTokens = Math.max(1, Math.round(serialized.length / 4));
          var missingRo = 0;
          for (var t = 0; t < mcpTools.length; t++) {
            var ann = mcpTools[t] && mcpTools[t].annotations;
            if (!ann || !ann.readOnlyHint) missingRo++;
          }
          var snappedMcpCtx = Math.max(1024, Math.min(32768, Math.round(estTokens / 1024) * 1024));
          var queueRisk = estTokens > 15000 ? 'HIGH (>15K sticky-KV queue pinning risk)' : (estTokens > 2500 ? 'MODERATE (prune to <=2.5K top-5 tools)' : 'LOW (<=2.5K pruned)');

          state.activeStep = 0;
          state.ctx = snappedMcpCtx;
          state.hops = 6;
          state.cachePct = 25;
          state.routerPct = 0;
          state.seatUsd = 40;
          state.tasksPerDay = 20;
          state.customOutToks = 2200;
          state.uploadedLabel = fileName + ' (MCP manifest: ' + mcpTools.length + ' tools, ~' + estTokens.toLocaleString() + ' tok)';

          if (dom.byodDrawer) { dom.byodDrawer.hidden = false; dom.byodDrawer.open = true; }
          if (dom.resetBuiltinBtn) dom.resetBuiltinBtn.hidden = false;
          if (dom.uploadTitle) {
            dom.uploadTitle.textContent = 'MCP Manifest Audited Locally: ' + mcpTools.length + ' tools -> ~' + estTokens.toLocaleString() + ' upfront tokens (vs. ' + naiveTokens.toLocaleString() + ' naive chars/4) | ' + missingRo + '/' + mcpTools.length + ' missing readOnlyHint';
          }
          if (dom.uploadStatus) {
            dom.uploadStatus.textContent = 'Sticky-KV Queue Risk: ' + queueRisk + '. Zero PII ingested. Click Apply Full Production Stack above or adjust SLM routing and prefix cache sliders below.';
          }
          syncControlsFromState();
          renderAll();
          return;
        }
      } catch (_) {}
    }

    var objs = [];
    if (trimmed[0] === '[') {
      objs = JSON.parse(trimmed);
    } else if (trimmed[0] === '{') {
      var lines = trimmed.split(/\r?\n/);
      for (var j = 0; j < lines.length; j++) {
        if (lines[j].trim()) objs.push(JSON.parse(lines[j]));
      }
    } else {
      var cLines = trimmed.split(/\r?\n/).filter(function (l) { return l.trim().length > 0; });
      if (cLines.length < 2) throw new Error('CSV needs a header row and at least 1 row.');
      var delim = cLines[0].indexOf('\t') !== -1 && cLines[0].indexOf(',') === -1 ? '\t' : ',';
      var hdrs = cLines[0].split(delim).map(function (h) { return h.trim().replace(/^"|"$/g, '').toLowerCase(); });
      for (var r = 1; r < cLines.length; r++) {
        var cols = cLines[r].split(delim);
        var rowObj = {};
        for (var c = 0; c < hdrs.length; c++) {
          rowObj[hdrs[c]] = cols[c] !== undefined ? cols[c].trim().replace(/^"|"$/g, '') : '';
        }
        objs.push(rowObj);
      }
    }

    var totalIn = 0;
    var totalCached = 0;
    var totalOut = 0;
    var totalHops = 0;
    var validCalls = 0;
    var wfCounts = {};
    var hasWfIds = false;

    for (var i = 0; i < objs.length; i++) {
      var o = objs[i];
      var inTok = pickNum(o, ['input_tokens', 'prompt_tokens', 'total_input_tokens', 'context_tokens']);
      var cacheRead = pickNum(o, ['cache_read_input_tokens', 'cached_tokens', 'prefix_cache_tokens', 'cache_hit_tokens']) || 0;
      var cacheWrite = pickNum(o, ['cache_creation_input_tokens', 'cache_write_tokens']) || 0;
      var outTok = pickNum(o, ['output_tokens', 'completion_tokens', 'generated_tokens']);
      if (inTok === null && outTok === null) continue;

      var fullIn = (inTok || 0) + (inTok !== null && inTok < cacheRead ? cacheRead : 0) + cacheWrite;
      if (fullIn <= 0) fullIn = 2048;
      validCalls++;
      totalIn += fullIn;
      totalCached += Math.min(fullIn, cacheRead);
      totalOut += (outTok !== null ? outTok : 240);

      var hopField = pickNum(o, ['hops', 'agent_hops', 'num_steps']);
      if (hopField !== null && hopField >= 1) totalHops += hopField;

      var wf = o.workflow_id || o.trace_id || o.session_id;
      if (wf) {
        hasWfIds = true;
        wfCounts[wf] = (wfCounts[wf] || 0) + 1;
      }
    }

    if (validCalls < 1) {
      throw new Error('No rows found with input_tokens / prompt_tokens or output_tokens.');
    }

    var inferredHops = 1;
    if (totalHops > 0) {
      inferredHops = Math.round(totalHops / validCalls);
    } else if (hasWfIds) {
      var wfKeys = Object.keys(wfCounts);
      inferredHops = Math.round(validCalls / Math.max(1, wfKeys.length));
    }
    inferredHops = Math.max(1, Math.min(6, inferredHops));

    var meanInPerCall = totalIn / validCalls;
    var snappedCtx = Math.max(1024, Math.min(32768, Math.round(meanInPerCall / 1024) * 1024));
    var empiricalCachePct = Math.max(0, Math.min(90, Math.round(((totalCached / Math.max(1, totalIn)) * 100) / 5) * 5));
    var meanOutPerCall = Math.max(32, Math.min(4096, Math.round(totalOut / validCalls)));

    state.activeStep = 0;
    state.ctx = snappedCtx;
    state.hops = inferredHops;
    state.cachePct = empiricalCachePct;
    state.customOutToks = meanOutPerCall;
    state.uploadedLabel = fileName + ', N=' + validCalls;

    if (dom.byodDrawer) { dom.byodDrawer.hidden = false; dom.byodDrawer.open = true; }
    if (dom.resetBuiltinBtn) dom.resetBuiltinBtn.hidden = false;
    if (dom.uploadTitle) {
      dom.uploadTitle.textContent = 'Auditing ' + fileName + ' locally (' + validCalls + ' LLM calls -> ' + snappedCtx.toLocaleString() + ' ctx, ' + inferredHops + ' hop(s), ' + empiricalCachePct + '% cache hit)';
    }
    if (dom.uploadStatus) {
      dom.uploadStatus.textContent = 'Mean output: ' + meanOutPerCall + ' tok/hop. Adjust precision, batch, 15 ms SLM deflection, or seat price below to simulate migration savings.';
    }
    syncControlsFromState();
    renderAll();
  }

  function handleUsageFile(file) {
    if (!file) return;
    var reader = new FileReader();
    reader.onload = function (ev) {
      try {
        parseUsageLogText(ev.target.result, file.name);
      } catch (err) {
        if (dom.uploadStatus) dom.uploadStatus.textContent = 'Parse error: ' + err.message + ' Click Download Sample JSONL to view expected token fields.';
      }
      if (dom.fileInput) dom.fileInput.value = '';
    };
    reader.readAsText(file);
  }

  function downloadSampleUsageJsonl() {
    var sampleRows = [];
    for (var w = 1; w <= 5; w++) {
      for (var h = 1; h <= 4; h++) {
        sampleRows.push(JSON.stringify({
          workflow_id: 'wf_enterprise_' + w,
          hop: h,
          input_tokens: 7800 + (h - 1) * 1150,
          cache_read_input_tokens: h === 1 ? 1200 : 4800,
          cache_creation_input_tokens: h === 1 ? 3600 : 0,
          output_tokens: 255 + (w * 12)
        }));
      }
    }
    var blob = new Blob([sampleRows.join('\n') + '\n'], { type: 'application/jsonl;charset=utf-8' });
    var url = URL.createObjectURL(blob);
    var a = document.createElement('a');
    a.href = url;
    a.download = 'sample_agent_token_usage.jsonl';
    a.click();
    setTimeout(function () { URL.revokeObjectURL(url); }, 4000);
  }

  if (dom.jumpUploadBtn && dom.dropzone) {
    dom.jumpUploadBtn.addEventListener('click', function () {
      if (dom.byodDrawer) {
        if (!dom.byodDrawer.hidden && dom.byodDrawer.open) {
          dom.byodDrawer.hidden = true;
          return;
        }
        dom.byodDrawer.hidden = false;
        dom.byodDrawer.open = true;
      }
      dom.dropzone.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    });
  }
  if (dom.byodDrawer) {
    dom.byodDrawer.addEventListener('toggle', function () {
      if (!dom.byodDrawer.open && !state.uploadedLabel) {
        dom.byodDrawer.hidden = true;
      }
    });
  }
  window.addEventListener('dragenter', function () {
    if (dom.byodDrawer) {
      dom.byodDrawer.hidden = false;
      dom.byodDrawer.open = true;
    }
  });
  if (dom.browseFileBtn && dom.fileInput) {
    dom.browseFileBtn.addEventListener('click', function () { dom.fileInput.click(); });
    dom.fileInput.addEventListener('change', function () {
      if (dom.fileInput.files && dom.fileInput.files[0]) handleUsageFile(dom.fileInput.files[0]);
    });
  }
  if (dom.downloadTemplateBtn) {
    dom.downloadTemplateBtn.addEventListener('click', downloadSampleUsageJsonl);
  }
  if (dom.resetBuiltinBtn) {
    dom.resetBuiltinBtn.addEventListener('click', function () {
      dom.resetBuiltinBtn.hidden = true;
      if (dom.uploadTitle) dom.uploadTitle.textContent = 'Audit your own API, LiteLLM, or vLLM token logs (100% local in-browser computation)';
      if (dom.uploadStatus) dom.uploadStatus.textContent = 'Drop a .jsonl or .csv with input_tokens (or prompt_tokens), cache_read_input_tokens, output_tokens, and optional hops or workflow_id. Zero bytes leave your browser.';
      applyStep(1);
    });
  }
  if (dom.dropzone) {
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
        handleUsageFile(e.dataTransfer.files[0]);
      }
    });
  }

  var dragTarget = null;
  function scrubLogRoofFromCanvas(clientX) {
    var rect = dom.roofCanvas.getBoundingClientRect();
    var vx = ((clientX - rect.left) / rect.width) * 540;
    var frac = Math.max(0, Math.min(1, (vx - 64) / (540 - 64 - 22)));
    var targetLogI = frac * Math.log10(2048);
    var gpu = GPUS[state.gpu];
    var mod = MODELS[state.model];
    var bestB = 1;
    var bestDiff = 1e9;
    for (var b = 1; b <= 160; b++) {
      var pt = evalDecodePoint(gpu, mod, state.prec, b, state.ctx, state.cachePct, null);
      var diff = Math.abs(Math.log10(Math.max(1, pt.intensity)) - targetLogI);
      if (diff < bestDiff) { bestDiff = diff; bestB = b; }
    }
    state.activeStep = 0;
    state.batch = bestB;
    dom.batchRange.value = String(bestB);
    renderAll();
  }

  function scrubLinearBatchFromCanvas(clientX) {
    var rect = dom.batchCanvas.getBoundingClientRect();
    var vx = ((clientX - rect.left) / rect.width) * 540;
    var frac = Math.max(0, Math.min(1, (vx - 52) / (540 - 52 - 126)));
    state.activeStep = 0;
    state.batch = Math.max(1, Math.min(160, Math.round(1 + frac * 159)));
    dom.batchRange.value = String(state.batch);
    renderAll();
  }

  dom.roofCanvas.addEventListener('pointerdown', function (e) { dragTarget = 'roof'; scrubLogRoofFromCanvas(e.clientX); });
  dom.batchCanvas.addEventListener('pointerdown', function (e) { dragTarget = 'batch'; scrubLinearBatchFromCanvas(e.clientX); });
  window.addEventListener('pointermove', function (e) {
    if (dragTarget === 'roof') scrubLogRoofFromCanvas(e.clientX);
    if (dragTarget === 'batch') scrubLinearBatchFromCanvas(e.clientX);
  });
  window.addEventListener('pointerup', function () { dragTarget = null; });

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
  dom.downloadPngBtn.addEventListener('click', downloadScorecardPng);

  var qp = new URLSearchParams(window.location.search);
  var hasExplicitParam = false;
  var namedPreset = (qp.get('preset') || '').toLowerCase();
  if (qp.get('gpu') && GPUS[qp.get('gpu')]) { state.gpu = qp.get('gpu'); hasExplicitParam = true; }
  if (qp.get('model') && MODELS[qp.get('model')]) { state.model = qp.get('model'); hasExplicitParam = true; }
  if (qp.get('prec') && (qp.get('prec') === 'fp16' || qp.get('prec') === 'w4a16' || qp.get('prec') === 'fp8')) { state.prec = qp.get('prec'); hasExplicitParam = true; }
  if (qp.get('batch')) { state.batch = Math.max(1, Math.min(160, parseInt(qp.get('batch'), 10) || 8)); hasExplicitParam = true; }
  if (qp.get('ctx')) { state.ctx = Math.max(1024, Math.min(32768, parseInt(qp.get('ctx'), 10) || 3072)); hasExplicitParam = true; }
  if (qp.get('hops')) { state.hops = Math.max(1, Math.min(6, parseInt(qp.get('hops'), 10) || 1)); hasExplicitParam = true; }
  if (qp.get('cache')) { state.cachePct = Math.max(0, Math.min(90, parseInt(qp.get('cache'), 10) || 0)); hasExplicitParam = true; }
  if (qp.get('router')) { state.routerPct = Math.max(0, Math.min(90, parseInt(qp.get('router'), 10) || 0)); hasExplicitParam = true; }
  if (qp.get('seat')) { state.seatUsd = Math.max(20, Math.min(200, parseInt(qp.get('seat'), 10) || DEFAULT_SEAT_USD)); hasExplicitParam = true; }
  if (qp.get('tpd')) { state.tasksPerDay = Math.max(10, Math.min(150, parseInt(qp.get('tpd'), 10) || DEFAULT_TASKS_PER_DAY)); hasExplicitParam = true; }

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
      filePrefix: 'gpu-roofline-margin-simulator',
      drawFrame: drawSocialFrame,
      runGuidedScript: runGuided20sRecording
    });
  }

  if (namedPreset === 'post-mcp-40-seat' && !hasExplicitParam) {
    applyStep(5);
  } else if (hasExplicitParam) {
    state.activeStep = 0;
    syncControlsFromState();
    renderAll();
  } else {
    applyStep(1);
  }
})();
