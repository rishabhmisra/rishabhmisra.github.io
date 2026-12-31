/* ==========================================================================
   Inline Blog "Executable Figures" (Pure #FFFFFF Princeton ZLab Standard)
   Powers 6 interactive figures embedded inside LLM inference, routing & eval essays:
   1. kv-cache-math            (/kv-cache-silent-killer/)
   2. paged-attention          (/pagedattention-vllm/)
   3. quantization-crossover   (/quantization-tradeoffs-unpacking-tax/)
   4. speculative-alpha        (/speculative-decoding-acceptance-rate/)
   5. agent-reliability-router (/when-not-to-use-an-agent-complexity-router/)
   6. rogan-gladen-judge       (/offline-metric-mirage-llm-judge-evals/)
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
    var availW = Math.max(320, Math.round(rect.width || vw));
    // Keep effective logical width compact on narrow mobile screens so >=12px Arial stays legible
    var logicalW = availW < 480 ? 560 : vw;
    var scale = availW / logicalW;
    var cssH = Math.round(vh * scale);
    canvas.style.height = cssH + 'px';
    var targetW = Math.round(availW * dpr);
    var targetH = Math.round(cssH * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    var ctx = canvas.getContext('2d');
    ctx.setTransform(dpr * scale, 0, 0, dpr * scale, 0, 0);
    return { ctx: ctx, w: logicalW, h: vh };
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

    var WEIGHTS_GB = 140.0; // 70B FP16 weights (decimal SI GB)

    function compute() {
      var seqLen = parseInt(ctxRange.value, 10) || 8192;
      var batch = parseInt(batchRange.value, 10) || 16;
      var mode = modeSel.value;

      // 70B: L=80, d_head=128. Decimal SI bytes/tok: MHA=2,621,440; GQA-8=327,680; FP8=163,840; MLA=92,160.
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
      } else if (mode === 'mla_paged') {
        bytesPerTok = 92160;
        wasteRatio = 0.035;
      }

      var perReqGb = (seqLen * bytesPerTok) / 1e9;
      var activeKvGb = perReqGb * batch;
      var wasteGb = wasteRatio > 0.1 ? activeKvGb * (wasteRatio / (1 - wasteRatio)) : activeKvGb * wasteRatio;
      var totalGb = WEIGHTS_GB + activeKvGb + wasteGb;

      ctxVal.textContent = seqLen.toLocaleString() + ' tok';
      batchVal.textContent = batch + (batch === 1 ? ' user' : ' users');
      syncRangeVars(ctxRange, seqLen.toLocaleString() + ' tokens');
      syncRangeVars(batchRange, batch + ' concurrent sessions');

      perReqEl.textContent = perReqGb >= 1 ? perReqGb.toFixed(2) + ' GB' : (perReqGb * 1000).toFixed(0) + ' MB';
      totalEl.textContent = totalGb.toFixed(1) + ' GB';

      var gpusNeeded = Math.ceil(totalGb / 76); // ~76 GB usable per 80 GB H100 after CUDA runtime
      var topo = gpusNeeded <= 2 ? '2x H100 (160 GB)' : (gpusNeeded <= 4 ? '4x H100 (320 GB)' : (gpusNeeded <= 8 ? '8x H100 (640 GB)' : gpusNeeded + 'x H100 (Multi-Node)'));
      gpusEl.textContent = topo;
      gpusEl.className = 'exec-fig-stat-v ' + (gpusNeeded <= 2 ? 'stat-tone-good' : (gpusNeeded <= 4 ? 'stat-tone-warn' : 'stat-tone-bad'));

      var surf = prepCanvas(canvas, 760, 202);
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

      var caps = [
        { gb: 160, lbl: '2x H100 (160 GB)' },
        { gb: 320, lbl: '4x H100 (320 GB)' },
        { gb: 640, lbl: '8x H100 (640 GB)' }
      ];
      c.font = '12px Arial, Helvetica, sans-serif';
      var lastLblRight = -999;
      for (var i = 0; i < caps.length; i++) {
        if (caps[i].gb > maxAxisGb) continue;
        var cx = xForGb(caps[i].gb);
        c.save();
        c.setLineDash([4, 3]);
        c.strokeStyle = totalGb > caps[i].gb ? '#B91C1C' : '#64748B';
        c.lineWidth = 1.2;
        c.beginPath();
        c.moveTo(cx, 30);
        c.lineTo(cx, 114);
        c.stroke();
        c.restore();

        if (maxAxisGb > 1800 && caps[i].gb < 640) continue;
        var lblW = c.measureText(caps[i].lbl).width;
        var lx = Math.max(barX + lblW * 0.5, Math.min(barX + barW - lblW * 0.5, cx));
        if (lx - lblW * 0.5 < lastLblRight + 10) continue;
        lastLblRight = lx + lblW * 0.5;
        c.fillStyle = totalGb > caps[i].gb ? '#991B1B' : '#334155';
        c.textAlign = 'center';
        c.fillText(caps[i].lbl, lx, 21);
      }

      var by = 56;
      var bh = 48;
      c.fillStyle = '#F8FAFC';
      c.fillRect(barX, by, barW, bh);

      var wPx = Math.max(2, (WEIGHTS_GB / maxAxisGb) * barW);
      var kvPx = Math.max(0, (activeKvGb / maxAxisGb) * barW);
      var wastePx = Math.max(0, (wasteGb / maxAxisGb) * barW);

      c.fillStyle = '#111111';
      c.fillRect(barX, by, wPx, bh);
      c.fillStyle = '#1b76d2';
      c.fillRect(barX + wPx, by, kvPx, bh);
      c.fillStyle = '#dc8969';
      c.fillRect(barX + wPx + kvPx, by, wastePx, bh);

      c.strokeStyle = '#111111';
      c.lineWidth = 1.4;
      c.strokeRect(barX, by, barW, bh);

      c.font = '12px Arial, Helvetica, sans-serif';
      c.textAlign = 'center';
      if (wPx > 102) {
        c.fillStyle = '#FFFFFF';
        c.fillText('70B FP16 (140 GB)', barX + wPx * 0.5, by + 28);
      }
      if (kvPx > 96) {
        c.fillStyle = '#FFFFFF';
        c.fillText('Live KV (' + activeKvGb.toFixed(0) + ' GB)', barX + wPx + kvPx * 0.5, by + 28);
      }
      if (wastePx > 90) {
        c.fillStyle = '#111111';
        c.fillText('Waste (' + wasteGb.toFixed(0) + ' GB)', barX + wPx + kvPx + wastePx * 0.5, by + 28);
      }

      // Dynamic non-overlapping legend spacing via measureText
      c.textAlign = 'left';
      c.font = '12px Arial, Helvetica, sans-serif';
      var legY = 138;
      var items = [
        { col: '#111111', txt: '70B FP16 weights: 140.0 GB' },
        { col: '#1b76d2', txt: 'Active KV: ' + activeKvGb.toFixed(1) + ' GB' },
        { col: '#dc8969', txt: 'Stranded waste: ' + wasteGb.toFixed(1) + ' GB' }
      ];
      var curLx = barX;
      for (var li = 0; li < items.length; li++) {
        var needW = 16 + c.measureText(items[li].txt).width + 18;
        if (curLx + needW > w - padR && li > 0) {
          legY += 20;
          curLx = barX;
        }
        c.fillStyle = items[li].col;
        c.fillRect(curLx, legY - 10, 11, 11);
        c.fillStyle = '#111111';
        c.fillText(items[li].txt, curLx + 16, legY);
        curLx += needW;
      }

      c.fillStyle = '#475569';
      c.font = '12px Arial, Helvetica, sans-serif';
      c.fillText(
        mode.indexOf('contig') !== -1
          ? 'Contiguous buffers strand >50% of reserved KV VRAM (76 GB usable/H100); switch above to PagedAttention.'
          : 'PagedAttention packs KV into non-contiguous pages (<4% waste; 76 GB usable per 80 GB H100).',
        barX, Math.min(h - 12, legY + 28), barW
      );
    }

    ctxRange.addEventListener('input', compute);
    batchRange.addEventListener('input', compute);
    modeSel.addEventListener('change', compute);
    window.addEventListener('resize', compute);
    compute();
  }

  /* ------------------------------------------------------------------------
     2. PagedAttention + Salted CoW Block Map (/pagedattention-vllm/)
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
      var avgUniqueGen = 340;

      var contigReservedToks = nReq * MAX_LEN;
      var contigUsedToks = nReq * Math.min(MAX_LEN, sharedPrefix + avgUniqueGen);
      var contigWastePct = Math.max(0, (1 - contigUsedToks / contigReservedToks) * 100);

      var sharedBlocks = Math.ceil(sharedPrefix / blkSize);
      var uniqueBlocksPerReq = Math.ceil(avgUniqueGen / blkSize);
      var pagedPhysicalToks = (sharedBlocks + nReq * uniqueBlocksPerReq) * blkSize;
      var trailingWasteToks = nReq * (blkSize * 0.5);
      var internalFragPct = (trailingWasteToks / Math.max(1, pagedPhysicalToks)) * 100;
      var compressionRatio = contigReservedToks / Math.max(1, pagedPhysicalToks);

      reqVal.textContent = nReq + ' seqs';
      prefVal.textContent = sharedPrefix.toLocaleString() + ' tok';
      syncRangeVars(reqRange, nReq + ' active sequences');
      syncRangeVars(prefRange, sharedPrefix + ' salted prefix tokens');

      contigWasteEl.textContent = contigWastePct.toFixed(1) + '% stranded';
      pagedSaveEl.textContent = compressionRatio.toFixed(1) + 'x less VRAM';
      fragEl.textContent = internalFragPct.toFixed(1) + '% (' + Math.round(blkSize / 2) + ' tok/seq)';
      fragEl.className = 'exec-fig-stat-v ' + (internalFragPct <= 4.5 ? 'stat-tone-good' : 'stat-tone-warn');

      var isMobileStack = Math.round(canvas.getBoundingClientRect().width || 760) < 520;
      var surf = isMobileStack ? prepCanvas(canvas, 440, 398) : prepCanvas(canvas, 760, 224);
      var c = surf.ctx;
      var w = surf.w;
      var h = surf.h;

      c.fillStyle = '#FFFFFF';
      c.fillRect(0, 0, w, h);

      var panelW = isMobileStack ? (w - 28) : Math.floor((w - 64) / 2);
      var panelH = 144;
      var leftX = 14;
      var rightX = isMobileStack ? 14 : (w - panelW - 14);
      var leftY = 28;
      var rightY = isMobileStack ? 212 : 28;

      c.strokeStyle = '#111111';
      c.lineWidth = 1.5;
      c.fillStyle = '#111111';
      if (isMobileStack) {
        var midX = Math.round(w * 0.5);
        c.beginPath();
        c.moveTo(midX, leftY + panelH + 4);
        c.lineTo(midX, rightY - 22);
        c.stroke();
        c.beginPath();
        c.moveTo(midX, rightY - 19);
        c.lineTo(midX - 4, rightY - 26);
        c.lineTo(midX + 4, rightY - 26);
        c.closePath();
        c.fill();
      } else {
        c.beginPath();
        c.moveTo(leftX + panelW + 6, leftY + panelH * 0.5);
        c.lineTo(rightX - 8, leftY + panelH * 0.5);
        c.stroke();
        c.beginPath();
        c.moveTo(rightX - 6, leftY + panelH * 0.5);
        c.lineTo(rightX - 13, leftY + panelH * 0.5 - 3.5);
        c.lineTo(rightX - 13, leftY + panelH * 0.5 + 3.5);
        c.closePath();
        c.fill();
      }

      var MAX_CAP_SEQS = 24;

      function drawGridPanel(px, py, title, isPaged) {
        c.fillStyle = '#FFFFFF';
        c.strokeStyle = '#111111';
        c.lineWidth = 1.4;
        c.strokeRect(px, py, panelW, panelH);

        c.fillStyle = '#111111';
        c.font = '12px Arial, Helvetica, sans-serif';
        c.textAlign = 'left';
        c.fillText(title, px, py - 8, panelW);

        var cols = 16;
        var rows = 6;
        var totalCells = cols * rows;
        var gap = 3;
        var cellW = Math.max(8, Math.floor((panelW - 24 - (cols - 1) * gap) / cols));
        var cellH = 14;
        var gx = px + 12;
        var gy = py + 11;

        var contigReservedCells = Math.round((nReq / MAX_CAP_SEQS) * totalCells);
        var pagedActiveCells = Math.max(2, Math.round((pagedPhysicalToks / (MAX_CAP_SEQS * MAX_LEN)) * totalCells));
        var sharedCells = isPaged && sharedPrefix > 0
          ? Math.min(pagedActiveCells - 1, Math.max(1, Math.round((sharedBlocks * blkSize / Math.max(1, pagedPhysicalToks)) * pagedActiveCells)))
          : 0;

        for (var r = 0; r < rows; r++) {
          for (var col = 0; col < cols; col++) {
            var idx = r * cols + col;
            var cx = gx + col * (cellW + gap);
            var cy = gy + r * (cellH + gap);

            if (!isPaged) {
              if (idx >= contigReservedCells) {
                c.fillStyle = '#ECFDF5';
              } else {
                var slotInReq = idx % 4;
                var prefFrac = sharedPrefix / MAX_LEN;
                var usedFrac = Math.min(1, (sharedPrefix + avgUniqueGen) / MAX_LEN);
                var cellPos = (slotInReq + 0.5) / 4;
                if (sharedPrefix > 0 && cellPos <= prefFrac + 0.12) {
                  c.fillStyle = '#483e8c';
                } else if (cellPos <= usedFrac + 0.15) {
                  c.fillStyle = '#1b76d2';
                } else {
                  c.fillStyle = '#dc8969';
                }
              }
            } else {
              if (idx < sharedCells) {
                c.fillStyle = '#483e8c';
              } else if (idx < pagedActiveCells - 1) {
                c.fillStyle = '#1b76d2';
              } else if (idx === pagedActiveCells - 1) {
                c.fillStyle = '#dc8969';
              } else {
                c.fillStyle = '#ECFDF5';
              }
            }
            c.fillRect(cx, cy, cellW, cellH);
            if ((!isPaged && idx >= contigReservedCells) || (isPaged && idx >= pagedActiveCells)) {
              c.strokeStyle = '#A7F3D0';
              c.lineWidth = 0.8;
              c.strokeRect(cx, cy, cellW, cellH);
            }
          }
        }

        c.font = '12px Arial, Helvetica, sans-serif';
        c.fillStyle = isPaged ? '#065F46' : '#991B1B';
        var foot = isPaged
          ? ('Salted CoW (ref=' + nReq + ') unlocks ' + compressionRatio.toFixed(1) + 'x capacity')
          : (nReq + ' static 4K slots (' + contigWastePct.toFixed(0) + '% stranded)');
        c.fillText(foot, gx, py + panelH - 9, panelW - 24);
      }

      drawGridPanel(leftX, leftY, '(a) Contiguous slots (' + nReq + ' x 4,096 tok)', false);
      drawGridPanel(rightX, rightY, '(b) PagedAttention (B=' + blkSize + ') + salted CoW', true);

      // Clean inline color key along bottom (auto-wraps onto 2 rows on narrow mobile)
      var keys = [
        { col: '#483e8c', stroke: null, lbl: 'Salted CoW prefix' },
        { col: '#1b76d2', stroke: null, lbl: 'Active decode pages' },
        { col: '#dc8969', stroke: null, lbl: 'Stranded reservation' },
        { col: '#ECFDF5', stroke: '#059669', lbl: 'Free HBM capacity' }
      ];
      c.font = '12px Arial, Helvetica, sans-serif';
      c.textAlign = 'left';
      var kx = leftX;
      var ky = isMobileStack ? (rightY + panelH + 20) : 204;
      for (var ki = 0; ki < keys.length; ki++) {
        var kw = 16 + c.measureText(keys[ki].lbl).width + 18;
        if (kx + kw > w - 14 && ki > 0) {
          kx = leftX;
          ky += 18;
        }
        c.fillStyle = keys[ki].col;
        c.fillRect(kx, ky - 10, 11, 11);
        if (keys[ki].stroke) {
          c.strokeStyle = keys[ki].stroke;
          c.lineWidth = 1;
          c.strokeRect(kx, ky - 10, 11, 11);
        }
        c.fillStyle = '#111111';
        c.fillText(keys[ki].lbl, kx + 15, ky);
        kx += kw;
      }
    }

    reqRange.addEventListener('input', compute);
    prefRange.addEventListener('input', compute);
    blkSel.addEventListener('change', compute);
    window.addEventListener('resize', compute);
    compute();
  }

  /* ------------------------------------------------------------------------
     3. W4A16 Unpacking Tax vs. Native FP8 Batch-64 Crossover (/quantization-tradeoffs-unpacking-tax/)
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

    function stepMs(precision, b, kernel) {
      var kvReadMs = 0.11 * b;
      if (precision === 'fp16') {
        var hbm16 = 24.5;
        var comp16 = 0.34 * b;
        return Math.max(hbm16 + kvReadMs, comp16 + 4.2) + 0.05 * b;
      }
      if (precision === 'fp8') {
        var hbm8 = 12.6;
        var comp8 = 0.175 * b;
        return Math.max(hbm8 + kvReadMs * 0.75, comp8 + 3.1) + 0.035 * b;
      }
      // Calibrated so fused Marlin crosses Native FP8 at exact Batch 64 on H100!
      var hbm4 = 6.6;
      var unpackLaunch = kernel === 'unfused' ? 18.5 : 0.7;
      var unpackSlope = kernel === 'unfused' ? 0.44 * b : 0.2132 * b;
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

      var crossB = null;
      for (var cb = 1; cb <= 128; cb++) {
        if (stepMs('w4a16', cb, kernel) >= stepMs('fp8', cb, kernel)) {
          crossB = cb;
          break;
        }
      }

      var surf = prepCanvas(canvas, 760, 220);
      var c = surf.ctx;
      var w = surf.w;
      var h = surf.h;
      c.fillStyle = '#FFFFFF';
      c.fillRect(0, 0, w, h);

      var padL = 58;
      var padR = 136;
      var padT = 18;
      var padB = 36;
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

      if (crossB && crossB < 126) {
        var cxCross = xForB(crossB);
        c.fillStyle = '#FFF7ED';
        c.fillRect(cxCross, padT, padL + pw - cxCross, ph);
        c.save();
        c.setLineDash([4, 3]);
        c.strokeStyle = '#C2410C';
        c.lineWidth = 1.3;
        c.beginPath();
        c.moveTo(cxCross, padT);
        c.lineTo(cxCross, padT + ph);
        c.stroke();
        c.restore();

        c.fillStyle = '#9A3412';
        c.font = '12px Arial, Helvetica, sans-serif';
        c.textAlign = 'left';
        c.fillText(
          crossB === 1 ? 'Unfused W4A16 loses at Batch 1+' : ('Batch ' + crossB + '+ FP8 wins (0 unpack)'),
          Math.min(cxCross + 6, padL + pw - 178),
          padT + 16
        );
      }

      c.font = '12px Arial, Helvetica, sans-serif';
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
        c.fillText(isLat ? (yTicks[ti] + ' ms') : ((yTicks[ti] / 1000).toFixed(1) + 'k'), padL - 7, ty + 4);
      }

      var xTicks = [1, 16, 32, 64, 96, 128];
      c.textAlign = 'center';
      for (var xi = 0; xi < xTicks.length; xi++) {
        var tx = xForB(xTicks[xi]);
        c.fillStyle = xTicks[xi] === 64 ? '#9A3412' : '#334155';
        c.fillText('B=' + xTicks[xi], tx, padT + ph + 20);
      }

      c.strokeStyle = '#111111';
      c.lineWidth = 1.35;
      c.strokeRect(padL, padT, pw, ph);

      var series = [
        { key: 'fp16', col: '#64748B', lw: 1.6, dash: [4, 3], lbl: 'FP16 (140 GB)' },
        { key: 'w4a16', col: '#1b76d2', lw: 2.3, dash: [], lbl: 'W4A16 INT4' },
        { key: 'fp8', col: '#047857', lw: 2.3, dash: [], lbl: 'Native FP8' }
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

      endLabels.sort(function (a, b) { return a.y - b.y; });
      for (var li = 1; li < endLabels.length; li++) {
        if (endLabels[li].y - endLabels[li - 1].y < 15) {
          endLabels[li].y = endLabels[li - 1].y + 15;
        }
      }
      c.font = '12px Arial, Helvetica, sans-serif';
      c.textAlign = 'left';
      for (var eli = 0; eli < endLabels.length; eli++) {
        c.fillStyle = endLabels[eli].col;
        c.fillText(endLabels[eli].text, padL + pw + 7, endLabels[eli].y + 4);
      }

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
        c.arc(curX, yForVal(pts[pi].v), 4.4, 0, Math.PI * 2);
        c.fillStyle = pts[pi].col;
        c.fill();
        c.strokeStyle = '#FFFFFF';
        c.lineWidth = 1.2;
        c.stroke();
      }
    }

    var dragging = false;
    function scrubFromEvent(e) {
      var rect = canvas.getBoundingClientRect();
      var lw = rect.width < 480 ? 560 : 760;
      var relX = ((e.clientX - rect.left) / rect.width) * lw;
      var frac = Math.max(0, Math.min(1, (relX - 58) / (lw - 58 - 136)));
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
     4. Speculative Decoding 2D Crossover (/speculative-decoding-acceptance-rate/)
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
      // At Batch 64 compute ridge, verifying (g+1) tokens in parallel saturates Tensor Cores!
      var psiVerify = mode === 'eagle_high' ? (1 + 0.34 * g) : (mode === '7b_low' ? 1.18 : 1.04);
      var cycleCost = psiVerify + g * cRatio;
      return {
        yieldTok: expectedTokens,
        cost: cycleCost,
        speedup: expectedTokens / cycleCost
      };
    }

    function compute() {
      var alpha = parseFloat(alphaRange.value) || 0.80;
      var gamma = parseInt(gammaRange.value, 10) || 4;
      var mode = draftSel.value;

      alphaVal.textContent = '\u03b1 = ' + alpha.toFixed(2);
      gammaVal.textContent = '\u03b3 = ' + gamma + ' tokens';
      syncRangeVars(alphaRange, 'Acceptance rate ' + alpha.toFixed(2));
      syncRangeVars(gammaRange, gamma + ' draft lookahead tokens');

      var cur = calcSpeedup(alpha, gamma, mode);
      yieldEl.textContent = cur.yieldTok.toFixed(2) + ' tokens';
      costEl.textContent = cur.cost.toFixed(2) + 'x target pass';
      speedEl.textContent = cur.speedup.toFixed(2) + 'x ' + (cur.speedup >= 1.0 ? 'speedup' : 'slowdown');
      speedEl.className = 'exec-fig-stat-v ' + (cur.speedup >= 1.25 ? 'stat-tone-good' : (cur.speedup >= 1.0 ? 'stat-tone-warn' : 'stat-tone-bad'));

      var surf = prepCanvas(canvas, 760, 220);
      var c = surf.ctx;
      var w = surf.w;
      var h = surf.h;
      c.fillStyle = '#FFFFFF';
      c.fillRect(0, 0, w, h);

      var padL = 54;
      var padR = 148;
      var padT = 18;
      var padB = 36;
      var pw = w - padL - padR;
      var ph = h - padT - padB;

      var yMin = 0.5;
      var yMax = gamma <= 5 ? 4.0 : 5.5;
      var yTicks = gamma <= 5 ? [1.0, 2.0, 3.0, 4.0] : [1.0, 2.5, 4.0, 5.5];

      function xForA(a) {
        return padL + ((a - 0.20) / 0.74) * pw;
      }
      function yForS(s) {
        var cl = Math.max(yMin, Math.min(yMax, s));
        return padT + (1 - (cl - yMin) / (yMax - yMin)) * ph;
      }

      var yBreakEven = yForS(1.0);
      c.fillStyle = '#FEF2F2';
      c.fillRect(padL, yBreakEven, pw, padT + ph - yBreakEven);

      c.font = '12px Arial, Helvetica, sans-serif';
      c.textAlign = 'right';
      for (var ti = 0; ti < yTicks.length; ti++) {
        var ty = yForS(yTicks[ti]);
        c.save();
        c.setLineDash([3, 2.5]);
        c.strokeStyle = yTicks[ti] === 1.0 ? '#B91C1C' : '#E2E8F0';
        c.lineWidth = yTicks[ti] === 1.0 ? 1.3 : 1;
        c.beginPath();
        c.moveTo(padL, ty);
        c.lineTo(padL + pw, ty);
        c.stroke();
        c.restore();
        c.fillStyle = yTicks[ti] === 1.0 ? '#991B1B' : '#334155';
        c.fillText(yTicks[ti].toFixed(1) + 'x', padL - 7, ty + 4);
      }

      c.fillStyle = '#991B1B';
      c.textAlign = 'right';
      c.fillText('< 1.0x slowdown zone (disable speculation)', padL + pw - 8, padT + ph - 6);

      var aTicks = [0.20, 0.35, 0.45, 0.65, 0.80, 0.94];
      c.textAlign = 'center';
      for (var ai = 0; ai < aTicks.length; ai++) {
        c.fillStyle = aTicks[ai] === 0.45 ? '#991B1B' : '#334155';
        c.fillText('\u03b1=' + aTicks[ai].toFixed(2), xForA(aTicks[ai]), padT + ph + 20);
      }

      c.strokeStyle = '#111111';
      c.lineWidth = 1.35;
      c.strokeRect(padL, padT, pw, ph);

      var curves = [
        { key: 'eagle_low', col: '#047857', lw: mode === 'eagle_low' ? 2.5 : 1.6, dash: [], lbl: 'EAGLE 150M (B<=24)' },
        { key: '7b_low', col: '#1b76d2', lw: mode === '7b_low' ? 2.5 : 1.6, dash: [4, 3], lbl: '7B draft (c=0.14)' },
        { key: 'eagle_high', col: '#C2410C', lw: mode === 'eagle_high' ? 2.5 : 1.6, dash: [2.5, 2.5], lbl: 'Batch 64 saturation' }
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
        if (endLbls[li].y - endLbls[li - 1].y < 15) endLbls[li].y = endLbls[li - 1].y + 15;
      }
      c.font = '12px Arial, Helvetica, sans-serif';
      c.textAlign = 'left';
      for (var eli = 0; eli < endLbls.length; eli++) {
        c.fillStyle = endLbls[eli].col;
        c.fillText(endLbls[eli].text, padL + pw + 7, endLbls[eli].y + 4);
      }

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
      var lw = rect.width < 480 ? 560 : 760;
      var relX = ((e.clientX - rect.left) / rect.width) * lw;
      var frac = Math.max(0, Math.min(1, (relX - 54) / (lw - 54 - 148)));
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

  /* ------------------------------------------------------------------------
     5. Multi-Hop Agent Reliability Decay & 15 ms SLM Router (/when-not-to-use-an-agent-complexity-router/)
     ------------------------------------------------------------------------ */
  function initAgentReliabilityRouter() {
    var canvas = document.getElementById('efArCanvas');
    if (!canvas) return;

    var stepsRange = document.getElementById('efArSteps');
    var relRange = document.getElementById('efArStepRel');
    var defRange = document.getElementById('efArDeflect');
    var stepsVal = document.getElementById('efArStepsVal');
    var relVal = document.getElementById('efArStepRelVal');
    var defVal = document.getElementById('efArDeflectVal');
    var unroutedEl = document.getElementById('efArUnrouted');
    var routedEl = document.getElementById('efArRouted');
    var cogsEl = document.getElementById('efArCogs');

    function compute() {
      var k = parseInt(stepsRange.value, 10) || 5;
      var p = parseFloat(relRange.value) || 0.90;
      var deflectPct = parseInt(defRange.value, 10);
      if (isNaN(deflectPct)) deflectPct = 85;
      var dFrac = deflectPct / 100.0;

      stepsVal.textContent = k + (k === 1 ? ' hop' : ' hops');
      relVal.textContent = (p * 100).toFixed(1) + '%';
      defVal.textContent = deflectPct + '% deflected';
      syncRangeVars(stepsRange, k + ' agent hops');
      syncRangeVars(relRange, (p * 100).toFixed(1) + '% per-step reliability');
      syncRangeVars(defRange, deflectPct + '% fast-path deflected');

      var unroutedPass = Math.pow(p, k);
      // 3-tier routed: deflected share hits 99.1% blended Tier-1 SQL (99.9%) + Tier-2 RAG (98.0%); tail (1 - dFrac) capped at min(k, 3) hops!
      var tailPass = Math.pow(p, Math.min(k, 3));
      var routedPass = dFrac * 0.991 + (1 - dFrac) * tailPass;

      // COGS / 1K queries: unrouted 5-hop baseline = $24.00 ($4.80/hop); deflected Tier-1/2 = $0.45/1K + $0.03 SLM gate
      var unroutedCogs = 4.80 * k;
      var routedCogs = 0.03 + dFrac * 0.45 + (1 - dFrac) * (4.80 * Math.min(k, 4.5));

      unroutedEl.textContent = (unroutedPass * 100).toFixed(1) + '% pass';
      unroutedEl.className = 'exec-fig-stat-v ' + (unroutedPass >= 0.85 ? 'stat-tone-good' : (unroutedPass >= 0.70 ? 'stat-tone-warn' : 'stat-tone-bad'));
      routedEl.textContent = (routedPass * 100).toFixed(1) + '% pass';
      cogsEl.textContent = '$' + routedCogs.toFixed(2) + ' (vs. $' + unroutedCogs.toFixed(2) + ')';

      var surf = prepCanvas(canvas, 760, 220);
      var c = surf.ctx;
      var w = surf.w;
      var h = surf.h;
      c.fillStyle = '#FFFFFF';
      c.fillRect(0, 0, w, h);

      var padL = 54;
      var padR = 150;
      var padT = 18;
      var padB = 36;
      var pw = w - padL - padR;
      var ph = h - padT - padB;

      function xForK(stepIdx) {
        return padL + ((stepIdx - 1) / 11) * pw;
      }
      function yForP(prob) {
        var cl = Math.max(0.2, Math.min(1.0, prob));
        return padT + (1 - (cl - 0.2) / 0.8) * ph;
      }

      // Shaded rose failure zone (< 70% completion)
      var y70 = yForP(0.70);
      c.fillStyle = '#FEF2F2';
      c.fillRect(padL, y70, pw, padT + ph - y70);

      var yTicks = [0.40, 0.60, 0.70, 0.80, 1.00];
      c.font = '12px Arial, Helvetica, sans-serif';
      c.textAlign = 'right';
      for (var ti = 0; ti < yTicks.length; ti++) {
        var ty = yForP(yTicks[ti]);
        c.save();
        c.setLineDash([3, 2.5]);
        c.strokeStyle = yTicks[ti] === 0.70 ? '#B91C1C' : '#E2E8F0';
        c.lineWidth = yTicks[ti] === 0.70 ? 1.25 : 1;
        c.beginPath();
        c.moveTo(padL, ty);
        c.lineTo(padL + pw, ty);
        c.stroke();
        c.restore();
        c.fillStyle = yTicks[ti] === 0.70 ? '#991B1B' : '#334155';
        c.fillText(Math.round(yTicks[ti] * 100) + '%', padL - 7, ty + 4);
      }

      c.fillStyle = '#991B1B';
      c.fillText('< 70% enterprise SLA failure zone', padL + pw - 8, padT + ph - 7);

      var kTicks = [1, 3, 5, 8, 10, 12];
      c.textAlign = 'center';
      for (var ki = 0; ki < kTicks.length; ki++) {
        c.fillStyle = kTicks[ki] === k ? '#9A3412' : '#334155';
        c.fillText('k=' + kTicks[ki], xForK(kTicks[ki]), padT + ph + 20);
      }

      c.strokeStyle = '#111111';
      c.lineWidth = 1.35;
      c.strokeRect(padL, padT, pw, ph);

      // Curve 1: 3-tier SLM-routed completion (#047857)
      c.strokeStyle = '#047857';
      c.lineWidth = 2.4;
      c.beginPath();
      for (var s1 = 1; s1 <= 12; s1++) {
        var rp = dFrac * 0.991 + (1 - dFrac) * Math.pow(p, Math.min(s1, 3));
        if (s1 === 1) c.moveTo(xForK(s1), yForP(rp));
        else c.lineTo(xForK(s1), yForP(rp));
      }
      c.stroke();

      // Curve 2: Unrouted autonomous p^k decay (#C2410C)
      c.strokeStyle = '#C2410C';
      c.lineWidth = 2.4;
      c.beginPath();
      for (var s2 = 1; s2 <= 12; s2++) {
        var up = Math.pow(p, s2);
        if (s2 === 1) c.moveTo(xForK(s2), yForP(up));
        else c.lineTo(xForK(s2), yForP(up));
      }
      c.stroke();

      // Active k cursor
      var curX = xForK(k);
      c.strokeStyle = '#111111';
      c.lineWidth = 1.2;
      c.beginPath();
      c.moveTo(curX, padT);
      c.lineTo(curX, padT + ph);
      c.stroke();

      var dots = [
        { y: yForP(routedPass), col: '#047857' },
        { y: yForP(unroutedPass), col: '#C2410C' }
      ];
      for (var di = 0; di < dots.length; di++) {
        c.beginPath();
        c.arc(curX, dots[di].y, 4.5, 0, Math.PI * 2);
        c.fillStyle = dots[di].col;
        c.fill();
        c.strokeStyle = '#FFFFFF';
        c.lineWidth = 1.3;
        c.stroke();
      }

      var yEndR = yForP(dFrac * 0.991 + (1 - dFrac) * Math.pow(p, 3));
      var yEndU = yForP(Math.pow(p, 12));
      if (Math.abs(yEndU - yEndR) < 16) yEndU = yEndR + 16;
      c.font = '12px Arial, Helvetica, sans-serif';
      c.textAlign = 'left';
      c.fillStyle = '#047857';
      c.fillText('15ms SLM + 3-tier', padL + pw + 7, yEndR + 4);
      c.fillStyle = '#C2410C';
      c.fillText('Unrouted p^k loop', padL + pw + 7, yEndU + 4);
    }

    stepsRange.addEventListener('input', compute);
    relRange.addEventListener('input', compute);
    defRange.addEventListener('input', compute);
    window.addEventListener('resize', compute);
    compute();
  }

  /* ------------------------------------------------------------------------
     6. Rogan-Gladen LLM-Judge Prevalence Debiaser (/offline-metric-mirage-llm-judge-evals/)
     ------------------------------------------------------------------------ */
  function initRoganGladenJudge() {
    var canvas = document.getElementById('efRgCanvas');
    if (!canvas) return;

    var obsRange = document.getElementById('efRgObs');
    var tprRange = document.getElementById('efRgTpr');
    var tnrRange = document.getElementById('efRgTnr');
    var obsVal = document.getElementById('efRgObsVal');
    var tprVal = document.getElementById('efRgTprVal');
    var tnrVal = document.getElementById('efRgTnrVal');
    var rawStat = document.getElementById('efRgRawStat');
    var trueStat = document.getElementById('efRgTrueStat');
    var deltaStat = document.getElementById('efRgDeltaStat');

    function roganGladen(pHat, s, cSpec) {
      var denom = Math.max(0.05, s + cSpec - 1.0);
      return Math.max(0.0, Math.min(1.0, (pHat + cSpec - 1.0) / denom));
    }

    function compute() {
      var pHat = parseFloat(obsRange.value) || 0.62;
      var s = parseFloat(tprRange.value) || 0.86;
      var cSpec = parseFloat(tnrRange.value) || 0.72;
      var theta = roganGladen(pHat, s, cSpec);
      var diffPp = (theta - pHat) * 100;

      obsVal.textContent = (pHat * 100).toFixed(1) + '%';
      tprVal.textContent = 's = ' + s.toFixed(2);
      tnrVal.textContent = 'c = ' + cSpec.toFixed(2);
      syncRangeVars(obsRange, 'Observed win rate ' + (pHat * 100).toFixed(1) + '%');
      syncRangeVars(tprRange, 'Judge sensitivity ' + s.toFixed(2));
      syncRangeVars(tnrRange, 'Judge specificity ' + cSpec.toFixed(2));

      rawStat.textContent = (pHat * 100).toFixed(1) + '%';
      trueStat.textContent = (theta * 100).toFixed(1) + '%';
      var absPp = Math.abs(diffPp).toFixed(1);
      if (Math.abs(diffPp) < 0.4) {
        deltaStat.textContent = '0.0 pp (well-calibrated)';
        deltaStat.className = 'exec-fig-stat-v stat-tone-good';
      } else if (diffPp < 0) {
        deltaStat.textContent = '-' + absPp + ' pp false inflation';
        deltaStat.className = 'exec-fig-stat-v stat-tone-warn';
      } else {
        deltaStat.textContent = '+' + absPp + ' pp under-credit';
        deltaStat.className = 'exec-fig-stat-v stat-tone-warn';
      }

      var surf = prepCanvas(canvas, 760, 220);
      var c = surf.ctx;
      var w = surf.w;
      var h = surf.h;
      c.fillStyle = '#FFFFFF';
      c.fillRect(0, 0, w, h);

      var padL = 56;
      var padR = 152;
      var padT = 18;
      var padB = 36;
      var pw = w - padL - padR;
      var ph = h - padT - padB;

      function xForP(v) { return padL + v * pw; }
      function yForP(v) { return padT + (1 - v) * ph; }

      var ticks = [0.0, 0.25, 0.50, 0.75, 1.0];
      c.font = '12px Arial, Helvetica, sans-serif';
      c.textAlign = 'right';
      for (var ti = 0; ti < ticks.length; ti++) {
        var ty = yForP(ticks[ti]);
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
        c.fillText(Math.round(ticks[ti] * 100) + '%', padL - 7, ty + 4);
      }

      c.textAlign = 'center';
      for (var xi = 0; xi < ticks.length; xi++) {
        c.fillStyle = '#334155';
        c.fillText('p=' + Math.round(ticks[xi] * 100) + '%', xForP(ticks[xi]), padT + ph + 20);
      }

      // Shaded bias wedge between identity (naive p-hat) and calibrated Rogan-Gladen curve
      c.fillStyle = '#FFF7ED';
      c.beginPath();
      for (var st = 0; st <= 50; st++) {
        var pv = st / 50;
        if (st === 0) c.moveTo(xForP(pv), yForP(pv));
        else c.lineTo(xForP(pv), yForP(pv));
      }
      for (var st2 = 50; st2 >= 0; st2--) {
        var pv2 = st2 / 50;
        c.lineTo(xForP(pv2), yForP(roganGladen(pv2, s, cSpec)));
      }
      c.closePath();
      c.fill();

      c.strokeStyle = '#111111';
      c.lineWidth = 1.35;
      c.strokeRect(padL, padT, pw, ph);

      // Identity line (uncalibrated p-hat)
      c.save();
      c.setLineDash([4, 3]);
      c.strokeStyle = '#64748B';
      c.lineWidth = 1.6;
      c.beginPath();
      c.moveTo(xForP(0), yForP(0));
      c.lineTo(xForP(1), yForP(1));
      c.stroke();
      c.restore();

      // Rogan-Gladen calibrated curve (#1b76d2)
      c.strokeStyle = '#1b76d2';
      c.lineWidth = 2.4;
      c.beginPath();
      for (var k = 0; k <= 100; k++) {
        var pk = k / 100;
        var tk = roganGladen(pk, s, cSpec);
        if (k === 0) c.moveTo(xForP(pk), yForP(tk));
        else c.lineTo(xForP(pk), yForP(tk));
      }
      c.stroke();

      // Active cursor
      var cx = xForP(pHat);
      var cyRaw = yForP(pHat);
      var cyTrue = yForP(theta);
      c.strokeStyle = '#C2410C';
      c.lineWidth = 1.8;
      c.beginPath();
      c.moveTo(cx, cyRaw);
      c.lineTo(cx, cyTrue);
      c.stroke();

      c.beginPath();
      c.arc(cx, cyRaw, 4.0, 0, Math.PI * 2);
      c.fillStyle = '#64748B';
      c.fill();

      c.beginPath();
      c.arc(cx, cyTrue, 4.8, 0, Math.PI * 2);
      c.fillStyle = '#1b76d2';
      c.fill();
      c.strokeStyle = '#FFFFFF';
      c.lineWidth = 1.3;
      c.stroke();

      var yLblId = yForP(1.0) + 8;
      var yLblRg = yForP(roganGladen(1.0, s, cSpec)) + 4;
      if (Math.abs(yLblRg - yLblId) < 16) yLblRg = yLblId + 16;
      c.font = '12px Arial, Helvetica, sans-serif';
      c.textAlign = 'left';
      c.fillStyle = '#64748B';
      c.fillText('Naive observed p-hat', padL + pw + 7, yLblId);
      c.fillStyle = '#1b76d2';
      c.fillText('Rogan-Gladen true \u03b8', padL + pw + 7, yLblRg);
    }

    obsRange.addEventListener('input', compute);
    tprRange.addEventListener('input', compute);
    tnrRange.addEventListener('input', compute);
    window.addEventListener('resize', compute);
    compute();
  }

  function bootAll() {
    initKvCacheMath();
    initPagedAttention();
    initQuantizationCrossover();
    initSpeculativeAlpha();
    initAgentReliabilityRouter();
    initRoganGladenJudge();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', bootAll);
  } else {
    bootAll();
  }
})();
