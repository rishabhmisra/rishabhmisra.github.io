/* ==========================================================================
   Inline Blog "Executable Figures" (Pure #FFFFFF Princeton ZLab Standard)
   Powers interactive figures embedded inside LLM inference & systems articles:
   1. kv-cache-math        (/kv-cache-silent-killer/)
   2. paged-attention      (/pagedattention-vllm/)
   3. quantization-crossover (/quantization-tradeoffs-unpacking-tax/)
   4. speculative-alpha    (/speculative-decoding-acceptance-rate/)
   ========================================================================== */
(function () {
  'use strict';

  function syncRangeVars(el, valueText) {
    if (!el) return;
    el.style.setProperty('--attr-min', el.min || '0');
    el.style.setProperty('--attr-max', el.max || '100');
    el.style.setProperty('--control-value', el.value);
    if (valueText) el.setAttribute('aria-valuetext', valueText);
  }

  function prepCanvas(canvas, vw, vh) {
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var rect = canvas.getBoundingClientRect();
    var cssW = Math.max(520, Math.round(rect.width || vw));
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
     1. KV-Cache Byte Math & Contiguous Fragmentation (/kv-cache-silent-killer/)
     ------------------------------------------------------------------------ */
  function initKvCacheMath() {
    var canvas = document.getElementById('efKvCanvas');
    if (!canvas) return;

    var ctxRange = document.getElementById('efKvCtx');
    var batchRange = document.getElementById('efKvBatch');
    var modeSel = document.getElementById('efKvMode');
    var ctxVal = document.getElementById('efKvCtxVal');
    var batchVal = document.getElementById('efKvBatchVal');
    var perReqEl = document.getElementById('efKvPerReq');
    var totalEl = document.getElementById('efKvTotal');
    var gpusEl = document.getElementById('efKvGpus');

    var WEIGHTS_GB = 140.0; // 70B FP16 weights

    function compute() {
      var seqLen = parseInt(ctxRange.value, 10) || 8192;
      var batch = parseInt(batchRange.value, 10) || 16;
      var mode = modeSel.value;

      // 70B: L=80, d_head=128. MHA H_kv=64 -> 2,621,440 B/tok. GQA H_kv=8 -> 327,680 B/tok.
      var bytesPerTok = 327680;
      var wasteRatio = 0.035;
      if (mode === 'mha_contig') {
        bytesPerTok = 2621440;
        wasteRatio = 0.52;
      } else if (mode === 'gqa_contig') {
        bytesPerTok = 327680;
        wasteRatio = 0.52;
      } else if (mode === 'gqa_paged') {
        bytesPerTok = 327680;
        wasteRatio = 0.035;
      } else if (mode === 'gqa_fp8') {
        bytesPerTok = 163840;
        wasteRatio = 0.035;
      }

      var perReqGb = (seqLen * bytesPerTok) / 1e9;
      var activeKvGb = perReqGb * batch;
      // Contiguous pre-allocates worst-case ceiling slots (~52% stranded empty capacity relative to reserved KV)
      var wasteGb = wasteRatio > 0.1 ? activeKvGb * (wasteRatio / (1 - wasteRatio)) : activeKvGb * wasteRatio;
      var totalGb = WEIGHTS_GB + activeKvGb + wasteGb;

      ctxVal.textContent = seqLen.toLocaleString() + ' tok';
      batchVal.textContent = batch + (batch === 1 ? ' user' : ' users');
      syncRangeVars(ctxRange, seqLen.toLocaleString() + ' tokens');
      syncRangeVars(batchRange, batch + ' concurrent sessions');

      perReqEl.textContent = perReqGb >= 1 ? perReqGb.toFixed(2) + ' GB' : (perReqGb * 1024).toFixed(0) + ' MB';
      totalEl.textContent = totalGb.toFixed(1) + ' GB';

      var gpusNeeded = Math.ceil(totalGb / 76); // ~76 GB usable per 80 GB H100 after CUDA runtime
      var topo = gpusNeeded <= 2 ? '2x H100 (160 GB)' : (gpusNeeded <= 4 ? '4x H100 (320 GB)' : (gpusNeeded <= 8 ? '8x H100 (640 GB)' : gpusNeeded + 'x H100 (Multi-Node!)'));
      gpusEl.textContent = topo;
      gpusEl.className = 'exec-fig-stat-v ' + (gpusNeeded <= 2 ? 'stat-tone-good' : (gpusNeeded <= 4 ? 'stat-tone-warn' : 'stat-tone-bad'));

      var surf = prepCanvas(canvas, 760, 196);
      var c = surf.ctx;
      var w = surf.w;
      var h = surf.h;

      c.fillStyle = '#FFFFFF';
      c.fillRect(0, 0, w, h);

      var padL = 22;
      var padR = 26;
      var barX = padL;
      var barW = w - padL - padR;
      var maxAxisGb = Math.max(660, Math.ceil(totalGb / 160) * 160);

      function xForGb(gb) {
        return barX + Math.min(1, gb / maxAxisGb) * barW;
      }

      // Draw H100 node capacity markers (160, 320, 640 GB) ending cleanly at y=112 above legend row
      var caps = [
        { gb: 160, lbl: '2x H100 (160 GB)' },
        { gb: 320, lbl: '4x H100 (320 GB)' },
        { gb: 640, lbl: '8x H100 (640 GB)' }
      ];
      c.font = '11px Arial, Helvetica, sans-serif';
      var lastLblRight = -999;
      for (var i = 0; i < caps.length; i++) {
        if (caps[i].gb > maxAxisGb) continue;
        var cx = xForGb(caps[i].gb);
        c.save();
        c.setLineDash([4, 3]);
        c.strokeStyle = totalGb > caps[i].gb ? '#B91C1C' : '#64748B';
        c.lineWidth = 1.2;
        c.beginPath();
        c.moveTo(cx, 28);
        c.lineTo(cx, 112);
        c.stroke();
        c.restore();

        if (maxAxisGb > 1800 && caps[i].gb < 640) continue;
        var lblW = c.measureText(caps[i].lbl).width;
        var lx = Math.max(barX + lblW * 0.5, cx);
        if (lx - lblW * 0.5 < lastLblRight + 10) continue;
        lastLblRight = lx + lblW * 0.5;
        c.fillStyle = totalGb > caps[i].gb ? '#991B1B' : '#334155';
        c.textAlign = 'center';
        c.fillText(caps[i].lbl, lx, 20);
      }

      // Main stacked sharp-corner horizontal bar (ZLab rule: 90-degree sharp rectangular bars)
      var by = 56;
      var bh = 48;
      c.fillStyle = '#F8FAFC';
      c.fillRect(barX, by, barW, bh);

      var wPx = Math.max(2, (WEIGHTS_GB / maxAxisGb) * barW);
      var kvPx = Math.max(0, (activeKvGb / maxAxisGb) * barW);
      var wastePx = Math.max(0, (wasteGb / maxAxisGb) * barW);

      // 1. Static weights (#111111)
      c.fillStyle = '#111111';
      c.fillRect(barX, by, wPx, bh);

      // 2. Active KV state (#1b76d2)
      c.fillStyle = '#1b76d2';
      c.fillRect(barX + wPx, by, kvPx, bh);

      // 3. Stranded fragmentation waste (#dc8969)
      c.fillStyle = '#dc8969';
      c.fillRect(barX + wPx + kvPx, by, wastePx, bh);

      // Crisp black frame around entire capacity track
      c.strokeStyle = '#111111';
      c.lineWidth = 1.4;
      c.strokeRect(barX, by, barW, bh);

      if (wPx > 88) {
        c.fillStyle = '#FFFFFF';
        c.font = '11px Arial, Helvetica, sans-serif';
        c.textAlign = 'center';
        c.fillText('70B weights (140 GB)', barX + wPx * 0.5, by + 28);
      }
      if (kvPx > 86) {
        c.fillStyle = '#FFFFFF';
        c.font = '11px Arial, Helvetica, sans-serif';
        c.textAlign = 'center';
        c.fillText('Active KV (' + activeKvGb.toFixed(0) + ' GB)', barX + wPx + kvPx * 0.5, by + 28);
      }
      if (wastePx > 78) {
        c.fillStyle = '#111111';
        c.font = '11px Arial, Helvetica, sans-serif';
        c.textAlign = 'center';
        c.fillText('Waste (' + wasteGb.toFixed(0) + ' GB)', barX + wPx + kvPx + wastePx * 0.5, by + 28);
      }

      // Direct inline breakdown callouts beneath bar (zero detached dot-legend clutter)
      c.textAlign = 'left';
      c.font = '11.5px Arial, Helvetica, sans-serif';
      var legY = 134;
      c.fillStyle = '#111111';
      c.fillRect(barX, legY - 9, 10, 10);
      c.fillText('Static FP16 weights: 140.0 GB', barX + 15, legY);

      c.fillStyle = '#1b76d2';
      c.fillRect(barX + 215, legY - 9, 10, 10);
      c.fillStyle = '#111111';
      c.fillText('Live KV tensors: ' + activeKvGb.toFixed(1) + ' GB', barX + 230, legY);

      c.fillStyle = '#dc8969';
      c.fillRect(barX + 430, legY - 9, 10, 10);
      c.fillStyle = '#111111';
      c.fillText('Fragmentation waste: ' + wasteGb.toFixed(1) + ' GB', barX + 445, legY);

      c.fillStyle = '#475569';
      c.font = '11px Arial, Helvetica, sans-serif';
      c.fillText(
        mode.indexOf('contig') !== -1
          ? 'Contiguous max-length buffers strand >50% of reserved KV VRAM idle -> switch dropdown above to PagedAttention.'
          : 'PagedAttention packs KV into non-contiguous 16-token blocks, cutting stranded waste under 4%.',
        barX, 174
      );
    }

    ctxRange.addEventListener('input', compute);
    batchRange.addEventListener('input', compute);
    modeSel.addEventListener('change', compute);
    window.addEventListener('resize', compute);
    compute();
  }

  /* ------------------------------------------------------------------------
     2. PagedAttention + Copy-on-Write Block Map (/pagedattention-vllm/)
     ------------------------------------------------------------------------ */
  function initPagedAttention() {
    var canvas = document.getElementById('efPaCanvas');
    if (!canvas) return;

    var reqRange = document.getElementById('efPaReqs');
    var prefRange = document.getElementById('efPaPrefix');
    var blkSel = document.getElementById('efPaBlock');
    var reqVal = document.getElementById('efPaReqsVal');
    var prefVal = document.getElementById('efPaPrefixVal');
    var contigWasteEl = document.getElementById('efPaContigWaste');
    var pagedSaveEl = document.getElementById('efPaPagedSave');
    var fragEl = document.getElementById('efPaFrag');

    function compute() {
      var nReq = parseInt(reqRange.value, 10) || 12;
      var sharedPrefix = parseInt(prefRange.value, 10) || 0;
      var blkSize = parseInt(blkSel.value, 10) || 16;

      var MAX_LEN = 4096;
      var avgUniqueGen = 340; // realistic heterogeneous output lengths

      var contigReservedToks = nReq * MAX_LEN;
      var contigUsedToks = nReq * Math.min(MAX_LEN, sharedPrefix + avgUniqueGen);
      var contigWastePct = Math.max(0, (1 - contigUsedToks / contigReservedToks) * 100);

      var sharedBlocks = Math.ceil(sharedPrefix / blkSize);
      var uniqueBlocksPerReq = Math.ceil(avgUniqueGen / blkSize);
      var pagedPhysicalToks = (sharedBlocks + nReq * uniqueBlocksPerReq) * blkSize;
      var trueLogicalUniqueToks = sharedPrefix + nReq * avgUniqueGen;
      var trailingWasteToks = nReq * (blkSize * 0.5);
      var internalFragPct = (trailingWasteToks / Math.max(1, pagedPhysicalToks)) * 100;
      var compressionRatio = contigReservedToks / Math.max(1, pagedPhysicalToks);

      reqVal.textContent = nReq + ' seqs';
      prefVal.textContent = sharedPrefix.toLocaleString() + ' tok';
      syncRangeVars(reqRange, nReq + ' active sequences');
      syncRangeVars(prefRange, sharedPrefix + ' shared prefix tokens');

      contigWasteEl.textContent = contigWastePct.toFixed(1) + '% stranded';
      pagedSaveEl.textContent = compressionRatio.toFixed(1) + 'x less VRAM';
      fragEl.textContent = internalFragPct.toFixed(1) + '% (' + Math.round(blkSize / 2) + ' tok/seq)';
      fragEl.className = 'exec-fig-stat-v ' + (internalFragPct <= 4.5 ? 'stat-tone-good' : 'stat-tone-warn');

      var surf = prepCanvas(canvas, 760, 204);
      var c = surf.ctx;
      var w = surf.w;
      var h = surf.h;

      c.fillStyle = '#FFFFFF';
      c.fillRect(0, 0, w, h);

      var panelW = 346;
      var panelH = 152;
      var leftX = 16;
      var rightX = w - panelW - 16;
      var topY = 30;

      // Short sharp arrow between panels
      c.strokeStyle = '#111111';
      c.lineWidth = 1.5;
      c.beginPath();
      c.moveTo(leftX + panelW + 8, topY + panelH * 0.5);
      c.lineTo(rightX - 10, topY + panelH * 0.5);
      c.stroke();
      c.fillStyle = '#111111';
      c.beginPath();
      c.moveTo(rightX - 8, topY + panelH * 0.5);
      c.lineTo(rightX - 15, topY + panelH * 0.5 - 3.5);
      c.lineTo(rightX - 15, topY + panelH * 0.5 + 3.5);
      c.closePath();
      c.fill();

      function drawGridPanel(px, title, isPaged) {
        c.fillStyle = '#FFFFFF';
        c.strokeStyle = '#111111';
        c.lineWidth = 1.4;
        c.strokeRect(px, topY, panelW, panelH);

        c.fillStyle = '#111111';
        c.font = '11.5px Arial, Helvetica, sans-serif';
        c.textAlign = 'left';
        c.fillText(title, px, 20);

        var cols = 16;
        var rows = 6;
        var totalCells = cols * rows; // 96 physical VRAM blocks
        var cellW = 17;
        var cellH = 16;
        var gx = px + 14;
        var gy = topY + 14;

        var usedFrac = isPaged ? Math.min(0.95, pagedPhysicalToks / contigReservedToks) : 1.0;
        var activeCells = Math.max(4, Math.round(totalCells * usedFrac));
        var sharedCells = isPaged && sharedPrefix > 0
          ? Math.min(activeCells - 2, Math.max(2, Math.round((sharedBlocks * blkSize / Math.max(1, pagedPhysicalToks)) * activeCells)))
          : 0;

        for (var r = 0; r < rows; r++) {
          for (var col = 0; col < cols; col++) {
            var idx = r * cols + col;
            var cx = gx + col * (cellW + 3);
            var cy = gy + r * (cellH + 3);

            if (!isPaged) {
              // Contiguous: each row represents 2 requests reserving 8 slots each
              var slotInReq = idx % 8;
              var prefSlots = Math.round((sharedPrefix / MAX_LEN) * 8);
              var genSlots = Math.max(1, Math.round((avgUniqueGen / MAX_LEN) * 8));
              if (slotInReq < prefSlots) {
                c.fillStyle = '#483e8c'; // duplicated prefix
              } else if (slotInReq < prefSlots + genSlots) {
                c.fillStyle = '#1b76d2'; // active decode tokens
              } else {
                c.fillStyle = '#dc8969'; // stranded reservation waste
              }
            } else {
              if (idx < sharedCells) {
                c.fillStyle = '#483e8c'; // single CoW shared prefix pool (ref_count = N)
              } else if (idx < activeCells - 1) {
                c.fillStyle = '#1b76d2'; // compact non-contiguous physical pages
              } else if (idx === activeCells - 1) {
                c.fillStyle = '#dc8969'; // tiny trailing partial block waste
              } else {
                c.fillStyle = '#ECFDF5'; // reclaimed free HBM ready for continuous batching!
              }
            }
            c.fillRect(cx, cy, cellW, cellH);
            if (isPaged && idx >= activeCells) {
              c.strokeStyle = '#A7F3D0';
              c.lineWidth = 0.8;
              c.strokeRect(cx, cy, cellW, cellH);
            }
          }
        }

        c.font = '10.5px Arial, Helvetica, sans-serif';
        c.fillStyle = isPaged ? '#065F46' : '#991B1B';
        var foot = isPaged
          ? ('CoW prefix (ref=' + nReq + ') + green free blocks unlocked (' + compressionRatio.toFixed(1) + 'x capacity)')
          : ('Duplicated prefixes + terracotta empty reservations (' + contigWastePct.toFixed(0) + '% waste)');
        c.fillText(foot, gx, topY + panelH - 10, panelW - 24);
      }

      drawGridPanel(leftX, '(a) Contiguous static slots (max_len = 4,096)', false);
      drawGridPanel(rightX, '(b) PagedAttention (B = ' + blkSize + ') + CoW prefix sharing', true);
    }

    reqRange.addEventListener('input', compute);
    prefRange.addEventListener('input', compute);
    blkSel.addEventListener('change', compute);
    window.addEventListener('resize', compute);
    compute();
  }

  /* ------------------------------------------------------------------------
     3. W4A16 Unpacking Tax vs. Native FP8 Crossover (/quantization-tradeoffs-unpacking-tax/)
     ------------------------------------------------------------------------ */
  function initQuantizationCrossover() {
    var canvas = document.getElementById('efQtCanvas');
    if (!canvas) return;

    var batchRange = document.getElementById('efQtBatch');
    var kernelSel = document.getElementById('efQtKernel');
    var metricSel = document.getElementById('efQtMetric');
    var batchVal = document.getElementById('efQtBatchVal');
    var w4El = document.getElementById('efQtW4');
    var fp8El = document.getElementById('efQtFp8');
    var winEl = document.getElementById('efQtWinner');

    // Realistic 70B decode step time (ms) on 2x H100 SXM5 (effective ~5.8 TB/s combined HBM + Tensor Core compute + SRAM unpack)
    function stepMs(precision, b, kernel) {
      var kvReadMs = 0.11 * b; // GQA KV read scaling with batch
      if (precision === 'fp16') {
        var hbm16 = 24.5;
        var comp16 = 0.34 * b;
        return Math.max(hbm16 + kvReadMs, comp16 + 4.2) + 0.05 * b;
      }
      if (precision === 'fp8') {
        var hbm8 = 12.6;
        var comp8 = 0.175 * b; // 2x FP8 Tensor Core rate, zero unpack tax
        return Math.max(hbm8 + kvReadMs * 0.75, comp8 + 3.1) + 0.035 * b;
      }
      // W4A16 INT4: calibrated so fused Marlin crosses Native FP8 at Batch 58 on Hopper
      var hbm4 = 6.6;
      var unpackLaunch = kernel === 'unfused' ? 18.5 : 0.7;
      var unpackSlope = kernel === 'unfused' ? 0.44 * b : 0.215 * b; // SRAM INT4->FP16 ALU unpacking tax
      return Math.max(hbm4 + unpackLaunch + kvReadMs, 3.8 + unpackSlope) + 0.042 * b;
    }

    function compute() {
      var batch = parseInt(batchRange.value, 10) || 24;
      var kernel = kernelSel.value;
      var metric = metricSel.value;

      batchVal.textContent = 'Batch ' + batch;
      syncRangeVars(batchRange, 'Batch size ' + batch);

      var msW4 = stepMs('w4a16', batch, kernel);
      var msFp8 = stepMs('fp8', batch, kernel);
      var msFp16 = stepMs('fp16', batch, kernel);

      if (metric === 'latency') {
        w4El.textContent = msW4.toFixed(1) + ' ms / step';
        fp8El.textContent = msFp8.toFixed(1) + ' ms / step';
      } else {
        w4El.textContent = Math.round((batch * 1000) / msW4).toLocaleString() + ' tok/s';
        fp8El.textContent = Math.round((batch * 1000) / msFp8).toLocaleString() + ' tok/s';
      }

      if (msW4 < msFp8) {
        winEl.textContent = 'W4A16 (' + (msFp8 / msW4).toFixed(2) + 'x faster)';
        winEl.className = 'exec-fig-stat-v stat-tone-good';
      } else {
        winEl.textContent = 'Native FP8 (' + (msW4 / msFp8).toFixed(2) + 'x faster)';
        winEl.className = 'exec-fig-stat-v stat-tone-warn';
      }

      // Find exact crossover batch between W4A16 and FP8
      var crossB = null;
      for (var cb = 1; cb <= 128; cb++) {
        if (stepMs('w4a16', cb, kernel) >= stepMs('fp8', cb, kernel)) {
          crossB = cb;
          break;
        }
      }

      var surf = prepCanvas(canvas, 760, 214);
      var c = surf.ctx;
      var w = surf.w;
      var h = surf.h;
      c.fillStyle = '#FFFFFF';
      c.fillRect(0, 0, w, h);

      var padL = 56;
      var padR = 132;
      var padT = 18;
      var padB = 34;
      var pw = w - padL - padR;
      var ph = h - padT - padB;

      var isLat = metric === 'latency';
      var yMin = 0;
      var yMax = isLat ? 80 : 6000;
      var yTicks = isLat ? [20, 40, 60, 80] : [1500, 3000, 4500, 6000];

      function xForB(b) {
        return padL + ((b - 1) / 127) * pw;
      }
      function yForVal(v) {
        var clamped = Math.max(yMin, Math.min(yMax, v));
        return padT + (1 - (clamped - yMin) / (yMax - yMin)) * ph;
      }
      function valAt(prec, b) {
        var m = stepMs(prec, b, kernel);
        return isLat ? m : (b * 1000) / m;
      }

      // Shaded compute-bound FP8 advantage zone
      if (crossB && crossB < 126) {
        var cxCross = xForB(crossB);
        c.fillStyle = '#FFF7ED';
        c.fillRect(cxCross, padT, padL + pw - cxCross, ph);
        c.save();
        c.setLineDash([4, 3]);
        c.strokeStyle = '#C2410C';
        c.lineWidth = 1.2;
        c.beginPath();
        c.moveTo(cxCross, padT);
        c.lineTo(cxCross, padT + ph);
        c.stroke();
        c.restore();

        c.fillStyle = '#9A3412';
        c.font = '10.5px Arial, Helvetica, sans-serif';
        c.textAlign = 'left';
        c.fillText(
          crossB === 1 ? 'Unfused W4A16 loses at Batch 1+' : ('Batch ' + crossB + '+ FP8 wins (0 unpack tax)'),
          Math.min(cxCross + 6, padL + pw - 178),
          padT + 14
        );
      }

      // Manual round Y-ticks & faint dashed gridlines
      c.font = '10.5px Arial, Helvetica, sans-serif';
      c.textAlign = 'right';
      for (var ti = 0; ti < yTicks.length; ti++) {
        var ty = yForVal(yTicks[ti]);
        c.save();
        c.setLineDash([3, 2.5]);
        c.strokeStyle = '#E2E8F0';
        c.lineWidth = 1;
        c.beginPath();
        c.moveTo(padL, ty);
        c.lineTo(padL + pw, ty);
        c.stroke();
        c.restore();
        c.fillStyle = '#334155';
        c.fillText(isLat ? (yTicks[ti] + ' ms') : ((yTicks[ti] / 1000).toFixed(1) + 'k'), padL - 7, ty + 3.5);
      }

      // X-axis round batch ticks
      var xTicks = [1, 16, 32, 64, 96, 128];
      c.textAlign = 'center';
      for (var xi = 0; xi < xTicks.length; xi++) {
        var tx = xForB(xTicks[xi]);
        c.fillStyle = '#334155';
        c.fillText('B=' + xTicks[xi], tx, padT + ph + 18);
      }

      c.strokeStyle = '#111111';
      c.lineWidth = 1.35;
      c.strokeRect(padL, padT, pw, ph);

      // Curves: FP16 (#64748B), W4A16 (#1b76d2), Native FP8 (#047857)
      var series = [
        { key: 'fp16', col: '#64748B', lw: 1.6, dash: [4, 3], lbl: 'FP16 (140 GB)' },
        { key: 'w4a16', col: '#1b76d2', lw: 2.2, dash: [], lbl: 'W4A16 INT4' },
        { key: 'fp8', col: '#047857', lw: 2.2, dash: [], lbl: 'Native FP8' }
      ];

      var endLabels = [];
      for (var si = 0; si < series.length; si++) {
        var s = series[si];
        c.save();
        c.strokeStyle = s.col;
        c.lineWidth = s.lw;
        c.setLineDash(s.dash);
        c.beginPath();
        for (var b = 1; b <= 128; b += 2) {
          var px = xForB(b);
          var py = yForVal(valAt(s.key, b));
          if (b === 1) c.moveTo(px, py);
          else c.lineTo(px, py);
        }
        var lastY = yForVal(valAt(s.key, 128));
        c.lineTo(xForB(128), lastY);
        c.stroke();
        c.restore();
        endLabels.push({ y: lastY, text: s.lbl, col: s.col });
      }

      // Collision-free direct right-edge labels
      endLabels.sort(function (a, b) { return a.y - b.y; });
      for (var li = 1; li < endLabels.length; li++) {
        if (endLabels[li].y - endLabels[li - 1].y < 14) {
          endLabels[li].y = endLabels[li - 1].y + 14;
        }
      }
      c.font = '11px Arial, Helvetica, sans-serif';
      c.textAlign = 'left';
      for (var eli = 0; eli < endLabels.length; eli++) {
        c.fillStyle = endLabels[eli].col;
        c.fillText(endLabels[eli].text, padL + pw + 7, endLabels[eli].y + 3.5);
      }

      // Current batch vertical cursor
      var curX = xForB(batch);
      c.strokeStyle = '#111111';
      c.lineWidth = 1.2;
      c.beginPath();
      c.moveTo(curX, padT);
      c.lineTo(curX, padT + ph);
      c.stroke();

      var pts = [
        { v: valAt('w4a16', batch), col: '#1b76d2' },
        { v: valAt('fp8', batch), col: '#047857' }
      ];
      for (var pi = 0; pi < pts.length; pi++) {
        c.beginPath();
        c.arc(curX, yForVal(pts[pi].v), 4.2, 0, Math.PI * 2);
        c.fillStyle = pts[pi].col;
        c.fill();
        c.strokeStyle = '#FFFFFF';
        c.lineWidth = 1.2;
        c.stroke();
      }
    }

    // Allow scrubbing directly on canvas!
    var dragging = false;
    function scrubFromEvent(e) {
      var rect = canvas.getBoundingClientRect();
      var relX = ((e.clientX - rect.left) / rect.width) * 760;
      var frac = Math.max(0, Math.min(1, (relX - 56) / (760 - 56 - 132)));
      batchRange.value = String(Math.max(1, Math.min(128, Math.round(1 + frac * 127))));
      compute();
    }
    canvas.style.cursor = 'pointer';
    canvas.addEventListener('pointerdown', function (e) { dragging = true; scrubFromEvent(e); });
    window.addEventListener('pointermove', function (e) { if (dragging) scrubFromEvent(e); });
    window.addEventListener('pointerup', function () { dragging = false; });

    batchRange.addEventListener('input', compute);
    kernelSel.addEventListener('change', compute);
    metricSel.addEventListener('change', compute);
    window.addEventListener('resize', compute);
    compute();
  }

  /* ------------------------------------------------------------------------
     4. Speculative Decoding Acceptance Rate Math (/speculative-decoding-acceptance-rate/)
     ------------------------------------------------------------------------ */
  function initSpeculativeAlpha() {
    var canvas = document.getElementById('efSpCanvas');
    if (!canvas) return;

    var alphaRange = document.getElementById('efSpAlpha');
    var gammaRange = document.getElementById('efSpGamma');
    var draftSel = document.getElementById('efSpDraft');
    var alphaVal = document.getElementById('efSpAlphaVal');
    var gammaVal = document.getElementById('efSpGammaVal');
    var yieldEl = document.getElementById('efSpYield');
    var costEl = document.getElementById('efSpCost');
    var speedEl = document.getElementById('efSpSpeedup');

    function calcSpeedup(a, g, mode) {
      var expectedTokens = (1 - Math.pow(a, g + 1)) / Math.max(1e-6, 1 - a);
      var cRatio = mode === '7b_low' ? 0.14 : 0.04;
      // Under Batch 48 saturation, verifying (g+1) tokens saturates Tensor Cores and stretches target verification pass!
      var verifyPenalty = mode === 'eagle_high' ? (1 + 0.24 * g) : 1.0;
      var cycleCost = verifyPenalty + g * cRatio;
      return {
        yieldTok: expectedTokens,
        cost: cycleCost,
        speedup: expectedTokens / cycleCost
      };
    }

    function compute() {
      var alpha = parseFloat(alphaRange.value) || 0.80;
      var gamma = parseInt(gammaRange.value, 10) || 5;
      var mode = draftSel.value;

      alphaVal.textContent = '\u03b1 = ' + alpha.toFixed(2);
      gammaVal.textContent = '\u03b3 = ' + gamma + ' tokens';
      syncRangeVars(alphaRange, 'Acceptance rate ' + alpha.toFixed(2));
      syncRangeVars(gammaRange, gamma + ' draft lookahead tokens');

      var cur = calcSpeedup(alpha, gamma, mode);
      yieldEl.textContent = cur.yieldTok.toFixed(2) + ' tokens';
      costEl.textContent = cur.cost.toFixed(2) + 'x target pass';
      speedEl.textContent = cur.speedup.toFixed(2) + 'x ' + (cur.speedup >= 1.0 ? 'speedup' : 'slowdown!');
      speedEl.className = 'exec-fig-stat-v ' + (cur.speedup >= 1.25 ? 'stat-tone-good' : (cur.speedup >= 1.0 ? 'stat-tone-warn' : 'stat-tone-bad'));

      var surf = prepCanvas(canvas, 760, 214);
      var c = surf.ctx;
      var w = surf.w;
      var h = surf.h;
      c.fillStyle = '#FFFFFF';
      c.fillRect(0, 0, w, h);

      var padL = 52;
      var padR = 140;
      var padT = 18;
      var padB = 34;
      var pw = w - padL - padR;
      var ph = h - padT - padB;

      var yMin = 0.5;
      var yMax = gamma <= 5 ? 4.5 : 6.0;
      var yTicks = gamma <= 5 ? [1.0, 2.0, 3.0, 4.0] : [1.0, 2.0, 4.0, 6.0];

      function xForA(a) {
        return padL + ((a - 0.20) / 0.74) * pw;
      }
      function yForS(s) {
        var cl = Math.max(yMin, Math.min(yMax, s));
        return padT + (1 - (cl - yMin) / (yMax - yMin)) * ph;
      }

      // Shaded rose slowdown zone (< 1.0x)
      var yBreakEven = yForS(1.0);
      c.fillStyle = '#FEF2F2';
      c.fillRect(padL, yBreakEven, pw, padT + ph - yBreakEven);

      c.font = '10.5px Arial, Helvetica, sans-serif';
      c.textAlign = 'right';
      for (var ti = 0; ti < yTicks.length; ti++) {
        var ty = yForS(yTicks[ti]);
        c.save();
        c.setLineDash([3, 2.5]);
        c.strokeStyle = yTicks[ti] === 1.0 ? '#B91C1C' : '#E2E8F0';
        c.lineWidth = yTicks[ti] === 1.0 ? 1.25 : 1;
        c.beginPath();
        c.moveTo(padL, ty);
        c.lineTo(padL + pw, ty);
        c.stroke();
        c.restore();
        c.fillStyle = yTicks[ti] === 1.0 ? '#991B1B' : '#334155';
        c.fillText(yTicks[ti].toFixed(1) + 'x', padL - 7, ty + 3.5);
      }

      c.fillStyle = '#991B1B';
      c.textAlign = 'right';
      c.fillText('< 1.0x net slowdown zone (disable speculation)', padL + pw - 8, padT + ph - 6);

      var aTicks = [0.20, 0.35, 0.50, 0.65, 0.80, 0.94];
      c.textAlign = 'center';
      for (var ai = 0; ai < aTicks.length; ai++) {
        c.fillStyle = '#334155';
        c.fillText('\u03b1=' + aTicks[ai].toFixed(2), xForA(aTicks[ai]), padT + ph + 18);
      }

      c.strokeStyle = '#111111';
      c.lineWidth = 1.35;
      c.strokeRect(padL, padT, pw, ph);

      var curves = [
        { key: 'eagle_low', col: '#047857', lw: mode === 'eagle_low' ? 2.4 : 1.5, dash: [], lbl: 'EAGLE 150M (low batch)' },
        { key: '7b_low', col: '#1b76d2', lw: mode === '7b_low' ? 2.4 : 1.5, dash: [4, 3], lbl: '7B draft (c=0.14)' },
        { key: 'eagle_high', col: '#C2410C', lw: mode === 'eagle_high' ? 2.4 : 1.5, dash: [2.5, 2.5], lbl: 'Batch 48 saturation' }
      ];

      var endLbls = [];
      for (var ci = 0; ci < curves.length; ci++) {
        var cv = curves[ci];
        c.save();
        c.strokeStyle = cv.col;
        c.lineWidth = cv.lw;
        c.setLineDash(cv.dash);
        c.beginPath();
        for (var step = 0; step <= 74; step++) {
          var aVal = 0.20 + step * 0.01;
          var sp = calcSpeedup(aVal, gamma, cv.key).speedup;
          var px = xForA(aVal);
          var py = yForS(sp);
          if (step === 0) c.moveTo(px, py);
          else c.lineTo(px, py);
        }
        c.stroke();
        c.restore();
        endLbls.push({ y: yForS(calcSpeedup(0.94, gamma, cv.key).speedup), text: cv.lbl, col: cv.col });
      }

      endLbls.sort(function (a, b) { return a.y - b.y; });
      for (var li = 1; li < endLbls.length; li++) {
        if (endLbls[li].y - endLbls[li - 1].y < 14) endLbls[li].y = endLbls[li - 1].y + 14;
      }
      c.font = '10.5px Arial, Helvetica, sans-serif';
      c.textAlign = 'left';
      for (var eli = 0; eli < endLbls.length; eli++) {
        c.fillStyle = endLbls[eli].col;
        c.fillText(endLbls[eli].text, padL + pw + 7, endLbls[eli].y + 3.5);
      }

      // Active cursor
      var curX = xForA(alpha);
      var curY = yForS(cur.speedup);
      c.strokeStyle = '#111111';
      c.lineWidth = 1.2;
      c.beginPath();
      c.moveTo(curX, padT);
      c.lineTo(curX, padT + ph);
      c.stroke();

      c.beginPath();
      c.arc(curX, curY, 4.8, 0, Math.PI * 2);
      c.fillStyle = cur.speedup >= 1.0 ? '#047857' : '#B91C1C';
      c.fill();
      c.strokeStyle = '#FFFFFF';
      c.lineWidth = 1.4;
      c.stroke();
    }

    var dragging = false;
    function scrub(e) {
      var rect = canvas.getBoundingClientRect();
      var relX = ((e.clientX - rect.left) / rect.width) * 760;
      var frac = Math.max(0, Math.min(1, (relX - 52) / (760 - 52 - 140)));
      alphaRange.value = (0.20 + frac * 0.74).toFixed(2);
      compute();
    }
    canvas.style.cursor = 'pointer';
    canvas.addEventListener('pointerdown', function (e) { dragging = true; scrub(e); });
    window.addEventListener('pointermove', function (e) { if (dragging) scrub(e); });
    window.addEventListener('pointerup', function () { dragging = false; });

    alphaRange.addEventListener('input', compute);
    gammaRange.addEventListener('input', compute);
    draftSel.addEventListener('change', compute);
    window.addEventListener('resize', compute);
    compute();
  }

  function bootAll() {
    initKvCacheMath();
    initPagedAttention();
    initQuantizationCrossover();
    initSpeculativeAlpha();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', bootAll);
  } else {
    bootAll();
  }
})();
