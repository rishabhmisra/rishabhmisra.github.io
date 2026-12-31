/* ==========================================================================
   Lab 02: Survive 10M QPS - GPU & Agent Serving Simulator
   Princeton ZLab Figure Standard + Zero-Knowledge Start Overlay + 60-FPS Recorder
   ========================================================================== */
(function () {
  'use strict';

  var DURATION_SEC = 90;
  var SLA_CEILING_MS = 350;
  var prefersReducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function hashSeed(str) {
    var h = 2166136261 >>> 0;
    for (var i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  }

  var todaySeedStr = new Date().toISOString().slice(0, 10);

  var sim = {
    mode: 'challenge',
    seedStr: todaySeedStr,
    running: false,
    paused: false,
    finished: false,
    elapsed: 0,
    qpsM: 0.15,
    sandboxQpsM: 2.5,
    p99Ms: 118,
    grossMargin: 74.0,
    clusterHealth: 100.0,
    slaTicksGood: 1,
    slaTicksTotal: 1,
    peakQpsM: 0.15,
    sumP99: 118,
    samples: 1,
    batchSize: 18,
    alpha: 0.79,
    hbmPct: 34,
    kvWastePct: 42,
    visionBurstSec: 0,
    mcpStormSec: 0,
    sandboxHighEntropy: false,
    waveIndex: 1,
    waveName: 'Waiting to start - click Start 90-Second Simulation',
    activeAlert: '',
    waveBreachTicks: [0, 0, 0, 0, 0],
    waveTotalTicks: [0, 0, 0, 0, 0],
    p99History: [118],
    historyTimer: 0,
    particles: [],
    spawnAcc: 0,
    isStageVisible: true,
    lastTs: 0,
    defenses: {
      router: false,
      paged: false,
      fp8: false,
      eagle: false,
      mcp: false
    },
    traps: {
      fp8Trap: false,
      eagleTrap: false,
      holTrap: false,
      mcpTrap: false,
      marginTrap: false
    }
  };

  var dom = {
    stageWrap: document.getElementById('qpsStageWrap'),
    startOverlay: document.getElementById('qpsStartOverlay'),
    overlayStartBtn: document.getElementById('qpsOverlayStartBtn'),
    overlaySandboxBtn: document.getElementById('qpsOverlaySandboxBtn'),
    startBtn: document.getElementById('qpsStartBtn'),
    modeToggleBtn: document.getElementById('qpsModeToggleBtn'),
    openScoreBtn: document.getElementById('qpsOpenScoreBtn'),
    seedBadge: document.getElementById('qpsSeedBadge'),
    waveStatus: document.getElementById('qpsWaveStatus'),
    sandboxControls: document.getElementById('qpsSandboxControls'),
    sandboxRange: document.getElementById('qpsSandboxRange'),
    sandboxVal: document.getElementById('qpsSandboxVal'),
    chaosVisionBtn: document.getElementById('chaosVisionBtn'),
    chaosEntropyBtn: document.getElementById('chaosEntropyBtn'),
    chaosMcpBtn: document.getElementById('chaosMcpBtn'),
    pauseBtn: document.getElementById('qpsPauseBtn'),
    retryBtn: document.getElementById('qpsResetBtn'),
    metricLoad: document.getElementById('qpsMetricLoad'),
    metricClock: document.getElementById('qpsMetricClock'),
    metricP99: document.getElementById('qpsMetricP99'),
    metricSla: document.getElementById('qpsMetricSla'),
    metricBatch: document.getElementById('qpsMetricBatch'),
    metricHbm: document.getElementById('qpsMetricHbm'),
    metricMargin: document.getElementById('qpsMetricMargin'),
    metricHealth: document.getElementById('qpsMetricHealth'),
    hudAlertBadge: document.getElementById('qpsHudAlertBadge'),
    canvas: document.getElementById('qpsArenaCanvas'),
    defBtn1: document.getElementById('defBtn1'),
    defBtn2: document.getElementById('defBtn2'),
    defBtn3: document.getElementById('defBtn3'),
    defBtn4: document.getElementById('defBtn4'),
    defBtn5: document.getElementById('defBtn5'),
    defState1: document.getElementById('defState1'),
    defState2: document.getElementById('defState2'),
    defState3: document.getElementById('defState3'),
    defState4: document.getElementById('defState4'),
    defState5: document.getElementById('defState5'),
    scoreDialog: document.getElementById('qpsScoreDialog'),
    scoreEyebrow: document.getElementById('qpsScoreEyebrow'),
    scoreTitle: document.getElementById('qpsScoreTitle'),
    scoreDiagnosis: document.getElementById('qpsScoreDiagnosis'),
    scorePre: document.getElementById('qpsScorePre'),
    closeScoreBtn: document.getElementById('qpsCloseScoreBtn'),
    copyScoreBtn: document.getElementById('qpsCopyScoreBtn'),
    downloadCardBtn: document.getElementById('qpsDownloadCardBtn'),
    modalRecordBtn: document.getElementById('qpsModalRecordBtn'),
    playAgainBtn: document.getElementById('qpsPlayAgainBtn'),
    recBar: document.getElementById('qpsRecorderBar'),
    recStatus: document.getElementById('qpsRecStatus'),
    recAspect: document.getElementById('qpsRecAspect'),
    recGuidedBtn: document.getElementById('qpsRecGuidedBtn'),
    recManualBtn: document.getElementById('qpsRecManualBtn')
  };

  if (!dom.canvas) return;

  function syncSliderCss(input) {
    if (!input) return;
    var min = Number(input.min || 2);
    var max = Number(input.max || 100);
    var val = Number(input.value || 25);
    input.style.setProperty('--attr-min', String(min));
    input.style.setProperty('--attr-max', String(max));
    input.style.setProperty('--control-value', String(val));
    var qpsM = (val / 10).toFixed(1);
    input.setAttribute('aria-valuetext', qpsM + ' Million QPS');
    if (dom.sandboxVal) dom.sandboxVal.textContent = qpsM + 'M QPS';
  }

  function syncPlaybackChrome() {
    var activeOrSandbox = sim.running || sim.finished || sim.mode === 'sandbox';
    if (dom.startOverlay) dom.startOverlay.hidden = activeOrSandbox;
    // Hide Pause & Reset completely when idle so user is never confused by a Pause button when nothing is playing!
    if (dom.pauseBtn) dom.pauseBtn.hidden = !sim.running;
    if (dom.retryBtn) dom.retryBtn.hidden = !(sim.running || sim.finished || sim.mode === 'sandbox');
    dom.startBtn.textContent = sim.running ? 'Restart 90s Run' : 'Start 90-Second Simulation';
  }

  function resetSimulation(autoStart) {
    sim.running = !!autoStart;
    sim.paused = false;
    sim.finished = false;
    sim.elapsed = 0;
    sim.qpsM = sim.mode === 'sandbox' ? sim.sandboxQpsM : 0.15;
    sim.p99Ms = 118;
    sim.grossMargin = 74.0;
    sim.clusterHealth = 100.0;
    sim.slaTicksGood = 1;
    sim.slaTicksTotal = 1;
    sim.peakQpsM = sim.qpsM;
    sim.sumP99 = 118;
    sim.samples = 1;
    sim.batchSize = 18;
    sim.alpha = 0.79;
    sim.visionBurstSec = 0;
    sim.mcpStormSec = 0;
    sim.waveIndex = 1;
    sim.waveName = sim.mode === 'sandbox'
      ? 'Sandbox mode active - adjust traffic or click Switches 1-5'
      : (sim.running ? 'Wave 1 of 5: Morning Workspace & Jira Lookups (85% Tier-1 Routable)' : 'Waiting to start - click Start 90-Second Simulation');
    sim.activeAlert = '';
    sim.waveBreachTicks = [0, 0, 0, 0, 0];
    sim.waveTotalTicks = [0, 0, 0, 0, 0];
    sim.p99History = [118];
    sim.historyTimer = 0;
    sim.particles = [];
    sim.defenses = { router: false, paged: false, fp8: false, eagle: false, mcp: false };
    dom.pauseBtn.textContent = 'Pause';
    syncPlaybackChrome();
    stepPhysics(0.016);
    updateTelemetryDom();
    renderArena();
  }

  function syncDefenseButtons() {
    var d = sim.defenses;
    var t = sim.traps;

    dom.defBtn1.className = 'lab-def-card' + (d.router ? ' is-on' : (t.marginTrap ? ' is-trap' : ''));
    dom.defBtn1.setAttribute('aria-pressed', String(d.router));
    dom.defState1.textContent = d.router ? 'ON (-85%)' : (t.marginTrap ? 'TRAP' : 'OFF');

    dom.defBtn2.className = 'lab-def-card' + (d.paged ? ' is-on' : (t.holTrap ? ' is-trap' : ''));
    dom.defBtn2.setAttribute('aria-pressed', String(d.paged));
    dom.defState2.textContent = d.paged ? 'ON (256-tok)' : (t.holTrap ? 'STALL' : 'OFF');

    if (!d.fp8 && t.fp8Trap) {
      dom.defBtn3.className = 'lab-def-card is-trap';
      dom.defState3.textContent = 'Flip FP8';
    } else {
      dom.defBtn3.className = 'lab-def-card is-on';
      dom.defState3.textContent = d.fp8 ? 'Native FP8' : 'W4A16 INT4';
    }
    dom.defBtn3.setAttribute('aria-pressed', String(d.fp8));

    if (d.eagle && t.eagleTrap) {
      dom.defBtn4.className = 'lab-def-card is-trap';
      dom.defState4.textContent = 'Turn OFF';
    } else {
      dom.defBtn4.className = 'lab-def-card' + (d.eagle ? ' is-on' : '');
      dom.defState4.textContent = d.eagle ? 'ON (2.4x)' : 'OFF';
    }
    dom.defBtn4.setAttribute('aria-pressed', String(d.eagle));

    dom.defBtn5.className = 'lab-def-card' + (d.mcp ? ' is-on' : (t.mcpTrap ? ' is-trap' : ''));
    dom.defBtn5.setAttribute('aria-pressed', String(d.mcp));
    dom.defState5.textContent = d.mcp ? 'ON (Guarded)' : (t.mcpTrap ? '504 Storm' : 'OFF');
  }

  function stepPhysics(dt) {
    var d = sim.defenses;
    var visionActive = false;
    var mcpFaultActive = false;

    if (sim.mode === 'challenge') {
      if (!sim.running && !sim.finished) {
        sim.waveName = 'Waiting to start - click Start 90-Second Simulation';
        syncDefenseButtons();
        return;
      }
      var t = sim.elapsed;
      var waveJitter = 1 + Math.sin(t * 1.9 + (hashSeed(sim.seedStr) % 17)) * 0.04;

      if (t < 18) {
        sim.waveIndex = 1;
        sim.waveName = 'Wave 1 of 5: Morning Workspace & Jira Lookups (85% Tier-1 Routable)';
        sim.qpsM = (0.15 + (t / 18) * 1.35) * waveJitter;
        sim.alpha = 0.78;
      } else if (t < 38) {
        sim.waveIndex = 2;
        sim.waveName = 'Wave 2 of 5: Multimodal Architecture PDF Burst (2,048-Tok Prefill Stall)';
        sim.qpsM = (1.5 + ((t - 18) / 20) * 2.2) * waveJitter;
        sim.alpha = 0.76;
        visionActive = true;
      } else if (t < 56) {
        sim.waveIndex = 3;
        sim.waveName = 'Wave 3 of 5: Global Release Surge - Compute Ridge (Batch >= 64)';
        sim.qpsM = (3.7 + ((t - 38) / 18) * 2.7) * waveJitter;
        sim.alpha = 0.81;
        visionActive = (t % 7) < 2.4;
      } else if (t < 74) {
        sim.waveIndex = 4;
        sim.waveName = 'Wave 4 of 5: Incident Root-Cause Synthesis - High Entropy (\u03b1 = 0.31)';
        sim.qpsM = (6.4 + ((t - 56) / 18) * 2.0) * waveJitter;
        sim.alpha = 0.31;
        visionActive = true;
      } else {
        sim.waveIndex = 5;
        sim.waveName = 'Wave 5 of 5: 10.0M-QPS Peak + Downstream ERP/Billing MCP 504 Storm';
        sim.qpsM = Math.min(10.2, (8.4 + ((t - 74) / 16) * 1.65) * waveJitter);
        sim.alpha = 0.34;
        visionActive = true;
        mcpFaultActive = true;
      }
    } else {
      sim.qpsM = sim.sandboxQpsM;
      sim.visionBurstSec = Math.max(0, sim.visionBurstSec - dt);
      sim.mcpStormSec = Math.max(0, sim.mcpStormSec - dt);
      visionActive = sim.visionBurstSec > 0;
      mcpFaultActive = sim.mcpStormSec > 0;
      sim.alpha = sim.sandboxHighEntropy ? 0.31 : 0.79;
      sim.waveName = 'Sandbox: ' + [
        visionActive ? '2K Vision Burst' : null,
        mcpFaultActive ? 'MCP 504 Storm' : null,
        '\u03b1=' + sim.alpha.toFixed(2)
      ].filter(Boolean).join(', ');
    }

    sim.peakQpsM = Math.max(sim.peakQpsM, sim.qpsM);

    var gpuFraction = d.router ? 0.24 : 1.0;
    var retryMultiplier = (mcpFaultActive && !d.mcp) ? 2.15 : 1.0;
    var effectiveGpuLoadM = sim.qpsM * gpuFraction * retryMultiplier;

    var rawBatch = Math.round(12 + effectiveGpuLoadM * 25.5 + (visionActive && !d.paged ? 28 : 0));
    sim.batchSize = Math.min(192, Math.max(8, rawBatch));

    sim.kvWastePct = d.paged ? 4 : 42;
    var precisionBwFactor = d.fp8 ? 0.72 : (sim.batchSize < 64 ? 0.56 : 0.84);
    sim.hbmPct = Math.min(100, Math.round(
      18 + effectiveGpuLoadM * 17.5 * precisionBwFactor + (d.paged ? 0 : 22) + (visionActive && !d.paged ? 18 : 4)
    ));

    var targetP99 = 74 + effectiveGpuLoadM * 31 + (d.router ? 12 : 0);

    if (!d.paged) {
      targetP99 += 28 + effectiveGpuLoadM * 11;
      if (visionActive) targetP99 += 175;
    } else if (visionActive) {
      targetP99 += 22;
    }

    var fp8Trap = (!d.fp8 && sim.batchSize >= 64);
    if (fp8Trap) targetP99 *= 1.28;
    else if (!d.fp8 && sim.batchSize < 48) targetP99 *= 0.91;
    else if (d.fp8 && sim.batchSize >= 64) targetP99 *= 0.84;

    var eagleBatchTrap = (d.eagle && sim.batchSize >= 64);
    var eagleEntropyTrap = (d.eagle && sim.alpha < 0.45);
    var eagleTrap = eagleBatchTrap || eagleEntropyTrap;
    if (d.eagle) {
      if (eagleEntropyTrap) targetP99 *= 1.35;
      else if (eagleBatchTrap) targetP99 *= 1.24;
      else targetP99 *= 0.62;
    }

    if (mcpFaultActive && !d.mcp) targetP99 += 155;

    sim.p99Ms = sim.p99Ms + (targetP99 - sim.p99Ms) * Math.min(1, dt * 5.5);

    var targetGm = d.router ? 79.5 : Math.max(-18, 66 - sim.qpsM * 8.2);
    if (!d.paged) targetGm -= 8.5;
    if (fp8Trap) targetGm -= 6.5;
    if (eagleTrap) targetGm -= 7.5;
    if (mcpFaultActive && !d.mcp) targetGm -= 34.0;
    sim.grossMargin = sim.grossMargin + (targetGm - sim.grossMargin) * Math.min(1, dt * 3.8);

    sim.traps.marginTrap = (!d.router && sim.qpsM > 0.75);
    sim.traps.holTrap = (!d.paged && (visionActive || sim.hbmPct > 75));
    sim.traps.fp8Trap = fp8Trap;
    sim.traps.eagleTrap = eagleTrap;
    sim.traps.mcpTrap = (mcpFaultActive && !d.mcp);

    if (sim.traps.mcpTrap) {
      sim.activeAlert = 'Click Switch 5: MCP 504 Retry Storm';
    } else if (sim.traps.eagleTrap) {
      sim.activeAlert = sim.alpha < 0.45
        ? ('Click Switch 4 OFF: \u03b1=' + sim.alpha.toFixed(2) + ' < 0.45 Slowdown')
        : ('Click Switch 4 OFF: Batch ' + sim.batchSize + ' >= 64 Draft Saturation');
    } else if (sim.traps.fp8Trap) {
      sim.activeAlert = 'Click Switch 3: Batch ' + sim.batchSize + ' >= 64 W4A16 Tax';
    } else if (sim.traps.holTrap) {
      sim.activeAlert = 'Click Switch 2: 2K Vision Prefill Stall';
    } else if (sim.traps.marginTrap) {
      sim.activeAlert = 'Click Switch 1: Unrouted 70B Cost Drain';
    } else {
      sim.activeAlert = '';
    }

    if (sim.running && !sim.paused) {
      sim.slaTicksTotal += 1;
      var breached = sim.p99Ms > SLA_CEILING_MS || sim.grossMargin < 0;
      if (!breached) sim.slaTicksGood += 1;

      var wIdx = Math.max(0, Math.min(4, sim.waveIndex - 1));
      sim.waveTotalTicks[wIdx] += 1;
      if (breached) sim.waveBreachTicks[wIdx] += 1;

      sim.sumP99 += sim.p99Ms;
      sim.samples += 1;

      if (sim.p99Ms > SLA_CEILING_MS) {
        sim.clusterHealth = Math.max(0, sim.clusterHealth - dt * ((sim.p99Ms - SLA_CEILING_MS) / 28));
      } else {
        sim.clusterHealth = Math.min(100, sim.clusterHealth + dt * 1.8);
      }
      if (sim.grossMargin < 0) {
        sim.clusterHealth = Math.max(0, sim.clusterHealth - dt * 4.5);
      }

      sim.historyTimer += dt;
      if (sim.historyTimer >= 0.35) {
        sim.historyTimer = 0;
        sim.p99History.push(Math.round(sim.p99Ms));
        if (sim.p99History.length > 180) sim.p99History.shift();
      }

      if (sim.mode === 'challenge') {
        sim.elapsed += dt;
        if (sim.clusterHealth <= 0 || sim.elapsed >= DURATION_SEC) {
          finishChallengeRun();
        }
      }
    }

    stepParticles(dt, visionActive, mcpFaultActive);
    syncDefenseButtons();
  }

  function stepParticles(dt, visionActive, mcpFaultActive) {
    if (prefersReducedMotion || (!sim.running && sim.mode !== 'sandbox')) {
      sim.particles = [];
      return;
    }
    var rate = 4.5 + sim.qpsM * 2.8;
    sim.spawnAcc += dt * rate;
    while (sim.spawnAcc >= 1 && sim.particles.length < 95) {
      sim.spawnAcc -= 1;
      var r = Math.random();
      var kind = 'simple';
      if (mcpFaultActive && r < 0.22) kind = 'mcp';
      else if (visionActive && r < 0.38) kind = 'vision';
      else if (r > 0.82) kind = 'complex';

      sim.particles.push({
        kind: kind,
        x: 0.03,
        y: 0.31 + (Math.random() - 0.5) * 0.14,
        lane: 'main',
        speed: 0.26 + Math.random() * 0.07,
        chunked: false
      });
    }

    var stallFactor = sim.p99Ms > 350 ? 0.42 : (sim.p99Ms < 180 ? 1.15 : 0.85);

    for (var i = sim.particles.length - 1; i >= 0; i--) {
      var p = sim.particles[i];
      p.x += dt * p.speed * (p.lane === 'fast' ? 1.5 : stallFactor);

      if (p.lane === 'main' && p.x >= 0.19 && p.x <= 0.26) {
        if (sim.defenses.router && p.kind === 'simple') p.lane = 'fast';
      }

      if (p.lane === 'fast') {
        p.y += (0.115 - p.y) * Math.min(1, dt * 8);
      } else if (p.x > 0.33 && p.x < 0.73) {
        if (p.kind === 'vision' && sim.defenses.paged) p.chunked = true;
      } else if (p.x >= 0.79 && p.kind === 'mcp' && !sim.defenses.mcp && !p.retried) {
        p.retried = true;
        if (sim.particles.length < 100) {
          sim.particles.push({
            kind: 'mcp',
            x: 0.34,
            y: 0.33 + (Math.random() - 0.5) * 0.11,
            lane: 'main',
            speed: 0.30,
            retried: true
          });
        }
      }

      if (p.x > 0.97) sim.particles.splice(i, 1);
    }
  }

  function formatWaveAuditLine() {
    var parts = [];
    for (var i = 0; i < 5; i++) {
      var tot = sim.waveTotalTicks[i];
      var status = 'UNRUN';
      if (tot > 0) {
        var ratio = sim.waveBreachTicks[i] / tot;
        status = ratio < 0.12 ? 'PASS' : (ratio < 0.45 ? 'WARN' : 'FAIL');
      }
      parts.push('W' + (i + 1) + ':' + status);
    }
    return parts.join(' ');
  }

  function finishChallengeRun() {
    sim.running = false;
    sim.finished = true;
    syncPlaybackChrome();
    openScoreModal();
  }

  function getArchitectRank() {
    var slaPct = (sim.slaTicksGood / Math.max(1, sim.slaTicksTotal)) * 100;
    if (sim.clusterHealth <= 0) return 'SLA Exhausted (Cluster Runway Depleted)';
    if (slaPct >= 92 && sim.grossMargin >= 65) return 'Principal 10M-QPS Systems Architect';
    if (slaPct >= 78 && sim.grossMargin >= 45) return 'Staff Inference Architecture Lead';
    if (slaPct >= 55) return 'Senior Production ML Engineer';
    return 'Survived With P99 Tail Breaches';
  }

  function openScoreModal() {
    var slaPct = ((sim.slaTicksGood / Math.max(1, sim.slaTicksTotal)) * 100).toFixed(1);
    var avgP99 = Math.round(sim.sumP99 / Math.max(1, sim.samples));
    var rank = sim.mode === 'sandbox'
      ? 'Sandbox Architecture Snapshot'
      : (!sim.finished ? ('In-Progress Run (' + Math.round(sim.elapsed) + 's / 90s)') : getArchitectRank());

    var url = new URL(window.location.href);
    url.searchParams.delete('record');
    if (sim.mode === 'sandbox') {
      url.searchParams.set('mode', 'sandbox');
    } else {
      url.searchParams.set('seed', sim.seedStr);
      url.searchParams.delete('mode');
    }

    dom.scoreEyebrow.textContent = sim.mode === 'sandbox'
      ? 'Interactive Sandbox Telemetry'
      : ('Deterministic Seed ' + sim.seedStr);
    dom.scoreTitle.textContent = rank;

    if (sim.mode === 'sandbox') {
      dom.scoreDiagnosis.textContent = 'Current sandbox topology operating at ' + sim.qpsM.toFixed(2) + 'M QPS (Batch ' + sim.batchSize + ', \u03b1=' + sim.alpha.toFixed(2) + '). Switch to the 90-Second Simulation for a 5-wave graded evaluation.';
    } else if (!sim.finished) {
      dom.scoreDiagnosis.textContent = 'Snapshot captured at T+' + Math.round(sim.elapsed) + 's of 90s. Complete all five waves to lock your final Principal Architect rating.';
    } else if (sim.clusterHealth <= 0) {
      dom.scoreDiagnosis.textContent = 'Cluster depleted its SLA runway before 90s. Check Switch 3 (W4A16 \u2192 Native FP8 at Batch >= 64) and Switch 4 (turn EAGLE OFF when \u03b1=0.31).';
    } else {
      dom.scoreDiagnosis.textContent = 'Completed all five traffic waves up to ' + sim.peakQpsM.toFixed(2) + 'M QPS on an 8x H100 SXM5 topology.';
    }

    var secondLine = sim.mode === 'sandbox'
      ? ('Active Switches: ' + [
          sim.defenses.router ? 'SLM-Router' : null,
          sim.defenses.paged ? 'Chunked-PagedKV' : null,
          sim.defenses.fp8 ? 'Native-FP8' : 'W4A16-INT4',
          sim.defenses.eagle ? 'EAGLE-Draft' : null,
          sim.defenses.mcp ? 'MCP-Idempotency' : null
        ].filter(Boolean).join(', '))
      : ('Waves: ' + formatWaveAuditLine());

    dom.scorePre.textContent = [
      'Survive 10M QPS (' + (sim.mode === 'sandbox' ? 'Sandbox' : sim.seedStr) + ') | ' + rank,
      secondLine,
      'Peak Load: ' + sim.peakQpsM.toFixed(2) + 'M QPS | Avg P99: ' + avgP99 + ' ms | SLA: ' + slaPct + '% | Margin: ' + sim.grossMargin.toFixed(1) + '%',
      'Interactive simulator: ' + url.toString()
    ].join('\n');

    if (typeof dom.scoreDialog.showModal === 'function') dom.scoreDialog.showModal();
  }

  function updateTelemetryDom() {
    dom.metricLoad.textContent = sim.qpsM.toFixed(2) + 'M QPS';
    var podQps = Math.max(1, Math.round((sim.qpsM * 0.015 * (sim.defenses.router ? 0.15 : 1.0) * 1000000) / 250));
    if (sim.mode === 'challenge') {
      if (!sim.running && !sim.finished) {
        dom.metricClock.textContent = 'Ready (~' + podQps + ' QPS/pod across 250 pods)';
      } else {
        var rem = Math.max(0, DURATION_SEC - sim.elapsed).toFixed(1);
        dom.metricClock.textContent = 'T-' + rem + 's (W' + sim.waveIndex + '/5, ~' + podQps + ' QPS/pod)';
      }
    } else {
      dom.metricClock.textContent = 'Sandbox (~' + podQps + ' QPS/pod across 250 pods)';
    }

    var p99Round = Math.round(sim.p99Ms);
    dom.metricP99.textContent = p99Round + ' ms';
    dom.metricP99.className = 'ds-stat-value ' + (p99Round <= 240 ? 'stat-tone-good' : (p99Round <= SLA_CEILING_MS ? 'stat-tone-warn' : 'stat-tone-bad'));
    var slaPct = ((sim.slaTicksGood / Math.max(1, sim.slaTicksTotal)) * 100).toFixed(1);
    dom.metricSla.textContent = 'SLA compliance: ' + slaPct + '%';

    dom.metricBatch.textContent = 'Batch ' + sim.batchSize + ', \u03b1=' + sim.alpha.toFixed(2);
    dom.metricHbm.textContent = 'HBM3e ' + sim.hbmPct + '%, KV waste ' + sim.kvWastePct + '%';

    dom.metricMargin.textContent = sim.grossMargin.toFixed(1) + '%';
    dom.metricMargin.className = 'ds-stat-value ' + (sim.grossMargin >= 60 ? 'stat-tone-good' : (sim.grossMargin >= 20 ? 'stat-tone-warn' : 'stat-tone-bad'));
    var passPct = sim.defenses.router ? '98.4%' : '99.1%';
    dom.metricHealth.textContent = 'Runway: ' + Math.round(sim.clusterHealth) + '% (Pass ' + passPct + ')';

    dom.waveStatus.textContent = sim.waveName;

    if (sim.activeAlert) {
      dom.hudAlertBadge.textContent = sim.activeAlert;
      dom.hudAlertBadge.className = sim.p99Ms > SLA_CEILING_MS ? 'lab-status-pill is-bad' : 'lab-status-pill is-warn';
    } else {
      dom.hudAlertBadge.textContent = sim.running ? 'All constraints nominal' : 'Ready';
      dom.hudAlertBadge.className = 'lab-status-pill';
    }
  }

  function prepCanvas() {
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var rect = dom.canvas.getBoundingClientRect();
    var cssW = Math.max(680, Math.round(rect.width || 1040));
    var vw = 1040;
    var vh = 370;
    var scale = cssW / vw;
    var cssH = Math.round(vh * scale);
    if (dom.canvas.width !== Math.round(cssW * dpr) || dom.canvas.height !== Math.round(cssH * dpr)) {
      dom.canvas.width = Math.round(cssW * dpr);
      dom.canvas.height = Math.round(cssH * dpr);
    }
    var ctx = dom.canvas.getContext('2d');
    ctx.setTransform(dpr * scale, 0, 0, dpr * scale, 0, 0);
    return { ctx: ctx, w: vw, h: vh };
  }

  function drawArrowHead(ctx, x, y, color) {
    ctx.save();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x - 6.5, y - 3.3);
    ctx.lineTo(x - 6.5, y + 3.3);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  // Pure ZLab stage box: sentence-case Arial, crisp 1.5px black border, snug fit
  function drawStageBox(ctx, x, y, w, h, stepLabel, title, sub, stateTone) {
    var borderCol = '#111111';
    var headBg = '#F8FAFC';
    var bodyBg = '#FFFFFF';
    var subCol = '#334155';

    if (stateTone === 'active') {
      headBg = '#ECFDF5';
      subCol = '#065F46';
    } else if (stateTone === 'warn') {
      borderCol = '#B45309';
      headBg = '#FFFBEB';
      bodyBg = '#FFFDF7';
      subCol = '#92400E';
    } else if (stateTone === 'bad') {
      borderCol = '#B91C1C';
      headBg = '#FEF2F2';
      bodyBg = '#FFFBFB';
      subCol = '#991B1B';
    }

    ctx.save();
    ctx.fillStyle = bodyBg;
    ctx.strokeStyle = borderCol;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 3);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = headBg;
    ctx.beginPath();
    ctx.roundRect(x + 0.8, y + 0.8, w - 1.6, 21, [2, 2, 0, 0]);
    ctx.fill();
    ctx.strokeStyle = borderCol;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, y + 22);
    ctx.lineTo(x + w, y + 22);
    ctx.stroke();

    ctx.fillStyle = '#111111';
    ctx.font = '11px Arial, Helvetica, sans-serif';
    ctx.fillText(stepLabel, x + 9, y + 15);

    if (title) {
      ctx.fillStyle = '#111111';
      ctx.font = 'bold 11.5px Arial, Helvetica, sans-serif';
      ctx.fillText(title, x + 9, y + 40);
    }
    if (sub) {
      ctx.fillStyle = subCol;
      ctx.font = '11px Arial, Helvetica, sans-serif';
      ctx.fillText(sub, x + 9, y + 57);
    }
    ctx.restore();
  }

  function renderArena() {
    var surf = prepCanvas();
    drawArenaScene(surf.ctx, surf.w, surf.h);
  }

  function drawArenaScene(ctx, w, h) {
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, w, h);

    var pipeY = h * 0.31;
    var sparkTop = h * 0.64;

    // 1. Top Fast-Path SLM Bypass Arc
    ctx.save();
    ctx.strokeStyle = sim.defenses.router ? '#047857' : '#CBD5E1';
    ctx.lineWidth = sim.defenses.router ? 1.8 : 1.2;
    ctx.setLineDash([5, 3]);
    ctx.beginPath();
    ctx.moveTo(w * 0.22, pipeY - 14);
    ctx.quadraticCurveTo(w * 0.54, h * 0.085, w * 0.88, pipeY - 14);
    ctx.stroke();
    ctx.restore();

    ctx.font = '11px Arial, Helvetica, sans-serif';
    ctx.fillStyle = sim.defenses.router ? '#065F46' : '#64748B';
    ctx.fillText(
      sim.defenses.router
        ? '15 ms SLM fast-path active: 85% simple traffic deflected ($0.08 / 1M tokens)'
        : 'SLM fast-path idle (toggle Switch 1 above to deflect 85% routine queries)',
      w * 0.28, 16
    );

    // 2. Main Request Conduit + Short Sharp ZLab Arrows Between Stages
    ctx.strokeStyle = '#111111';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(w * 0.03, pipeY);
    ctx.lineTo(w * 0.96, pipeY);
    ctx.stroke();
    drawArrowHead(ctx, w * 0.158, pipeY, '#111111');
    drawArrowHead(ctx, w * 0.318, pipeY, '#111111');
    drawArrowHead(ctx, w * 0.478, pipeY, '#111111');
    drawArrowHead(ctx, w * 0.793, pipeY, '#111111');
    drawArrowHead(ctx, w * 0.962, pipeY, '#111111');

    // 3. Request Particles (Underneath opaque stage cards)
    for (var pi = 0; pi < sim.particles.length; pi++) {
      var pt = sim.particles[pi];
      var pxC = pt.x * w;
      var pyC = pt.y * h;
      if (pt.kind === 'vision') {
        ctx.fillStyle = '#D97706';
        if (pt.chunked) {
          ctx.fillRect(pxC - 5, pyC - 3, 4, 6);
          ctx.fillRect(pxC + 1, pyC - 3, 4, 6);
        } else {
          ctx.fillRect(pxC - 7, pyC - 5, 14, 10);
        }
      } else if (pt.kind === 'mcp') {
        ctx.strokeStyle = '#B91C1C';
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(pxC, pyC, 4.8, 0, Math.PI * 2);
        ctx.stroke();
      } else {
        ctx.fillStyle = pt.lane === 'fast' ? '#047857' : (pt.kind === 'complex' ? '#111111' : '#1b76d2');
        ctx.beginPath();
        ctx.arc(pxC, pyC, 3.6, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    var boxH = 70;
    var boxY = pipeY - boxH * 0.5;

    // Stage 1: SLM Router
    drawStageBox(
      ctx, w * 0.16, boxY, w * 0.136, boxH,
      'Switch 1: Router', '15 ms SLM gate',
      sim.defenses.router ? '85% bypassed' : '100% \u2192 70B',
      sim.defenses.router ? 'active' : (sim.traps.marginTrap ? 'warn' : 'idle')
    );

    // Stage 2: Prefill Queue
    drawStageBox(
      ctx, w * 0.32, boxY, w * 0.136, boxH,
      'Switch 2: Prefill', 'Chunk scheduler',
      sim.defenses.paged ? '256-tok sliced' : 'Unchunked queue',
      sim.traps.holTrap ? 'warn' : (sim.defenses.paged ? 'active' : 'idle')
    );

    // Stage 3: 8x H100 Cluster (Blue-Orange colorblind-safe KV grid per ZLab Section 5.4!)
    var gx = w * 0.48;
    var gw = w * 0.292;
    var gh = 114;
    var gy = pipeY - gh * 0.45;
    var clusterTone = (sim.p99Ms > SLA_CEILING_MS) ? 'bad' : ((sim.traps.fp8Trap || sim.traps.eagleTrap) ? 'warn' : 'active');
    drawStageBox(
      ctx, gx, gy, gw, gh,
      'Switches 3 & 4: 8x H100 pod (1 of 250)', '', '', clusterTone
    );

    var cols = 10;
    var rows = 4;
    var cellS = 11;
    var gridX = gx + 12;
    var gridY = gy + 30;
    var usedBlocks = Math.min(cols * rows, Math.round((sim.hbmPct / 100) * cols * rows));

    for (var r = 0; r < rows; r++) {
      for (var c = 0; c < cols; c++) {
        var idx = r * cols + c;
        var cx = gridX + c * (cellS + 2);
        var cy = gridY + r * (cellS + 2);
        if (idx < usedBlocks) {
          var isFragHole = !sim.defenses.paged && ((idx * 7 + r * 3) % 5 === 0);
          // Blue (#1b76d2) vs Warm Terracotta/Orange (#dc8969) colorblind-safe palette!
          ctx.fillStyle = isFragHole ? '#dc8969' : '#1b76d2';
        } else {
          ctx.fillStyle = '#F1F5F9';
        }
        ctx.fillRect(cx, cy, cellS, cellS);
      }
    }

    ctx.fillStyle = '#475569';
    ctx.font = '10.5px Arial, Helvetica, sans-serif';
    ctx.fillText(
      sim.defenses.paged ? 'Paged KV: 4% waste' : 'Contiguous KV: 42% gaps',
      gridX, gy + gh - 9
    );

    var rxInfo = gx + gw * 0.55;
    ctx.font = '11px Arial, Helvetica, sans-serif';
    ctx.fillStyle = '#111111';
    ctx.fillText('Batch size: ' + sim.batchSize, rxInfo, gy + 41);
    ctx.fillStyle = sim.traps.fp8Trap ? '#92400E' : '#065F46';
    ctx.fillText(sim.defenses.fp8 ? 'Mode: Native FP8' : 'Mode: W4A16 INT4', rxInfo, gy + 58);
    ctx.fillStyle = sim.traps.eagleTrap ? '#92400E' : (sim.defenses.eagle ? '#065F46' : '#475569');
    var eagleBoxLbl = !sim.defenses.eagle ? 'off' : (sim.alpha < 0.45 ? '\u03b1<0.45 tax' : (sim.batchSize >= 64 ? 'B>=64 tax' : '2.4x boost'));
    ctx.fillText('EAGLE: ' + eagleBoxLbl, rxInfo, gy + 75);
    ctx.fillStyle = '#334155';
    ctx.fillText('HBM3e: ' + sim.hbmPct + '%', rxInfo, gy + 92);

    // Stage 4: MCP Gateway
    drawStageBox(
      ctx, w * 0.796, boxY, w * 0.146, boxH,
      'Switch 5: Egress', 'MCP tool gateway',
      sim.traps.mcpTrap ? '504 retry 8x' : (sim.defenses.mcp ? 'Idempotent cap' : 'Unguarded'),
      sim.traps.mcpTrap ? 'bad' : (sim.defenses.mcp ? 'active' : 'idle')
    );

    // 4. Lower Landscape Rolling P99 Latency Plot (Manual Round Ticks: 150, 350, 550 ms)
    var spX = 56;
    var spW = w - 76;
    var spH = h - sparkTop - 18;
    var minLat = 50;
    var maxLat = 600;

    function yForLat(ms) {
      var clamped = Math.max(minLat, Math.min(maxLat, ms));
      return sparkTop + spH - ((clamped - minLat) / (maxLat - minLat)) * spH;
    }

    var slaY = yForLat(SLA_CEILING_MS);

    ctx.fillStyle = '#FEF2F2';
    ctx.fillRect(spX, sparkTop, spW, Math.max(0, slaY - sparkTop));

    // Faint dashed gridlines at clean round ticks (150, 350, 550 ms)
    var roundTicks = [150, 350, 550];
    ctx.font = '11px Arial, Helvetica, sans-serif';
    ctx.fillStyle = '#334155';
    ctx.textAlign = 'right';
    for (var rti = 0; rti < roundTicks.length; rti++) {
      var tyVal = yForLat(roundTicks[rti]);
      ctx.save();
      ctx.setLineDash([3, 2.5]);
      ctx.strokeStyle = roundTicks[rti] === 350 ? '#B91C1C' : '#E2E8F0';
      ctx.lineWidth = roundTicks[rti] === 350 ? 1.25 : 1;
      ctx.beginPath();
      ctx.moveTo(spX, tyVal);
      ctx.lineTo(spX + spW, tyVal);
      ctx.stroke();
      ctx.restore();
      ctx.fillText(roundTicks[rti] + ' ms', spX - 8, tyVal + 3.5);
    }
    ctx.textAlign = 'left';

    // Pure black plot frame
    ctx.strokeStyle = '#111111';
    ctx.lineWidth = 1.3;
    ctx.strokeRect(spX, sparkTop, spW, spH);

    ctx.fillStyle = '#991B1B';
    ctx.font = '11px Arial, Helvetica, sans-serif';
    ctx.fillText('350 ms p99 SLA threshold (violation zone above)', spX + 10, slaY - 6);

    if (sim.p99History.length > 1) {
      ctx.save();
      ctx.beginPath();
      for (var hi = 0; hi < sim.p99History.length; hi++) {
        var hx = spX + (hi / Math.max(30, sim.p99History.length - 1)) * spW;
        var hy = yForLat(sim.p99History[hi]);
        if (hi === 0) ctx.moveTo(hx, hy);
        else ctx.lineTo(hx, hy);
      }
      ctx.strokeStyle = sim.p99Ms > SLA_CEILING_MS ? '#B91C1C' : '#1b76d2';
      ctx.lineWidth = 2.2;
      ctx.stroke();
      ctx.restore();
    }
  }

  function drawSocialVideoFrame(c, W, H) {
    var isPortrait = H > W;
    var LW = isPortrait ? 1080 : 1600;
    var LH = isPortrait ? 1350 : 900;
    var uScale = Math.min(W / LW, H / LH);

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
    c.fillText('Sculpting Intelligence by Afterdays - 8x H100 Serving Simulator', pad, 32);

    var slaPct = ((sim.slaTicksGood / Math.max(1, sim.slaTicksTotal)) * 100).toFixed(1) + '%';
    c.fillStyle = '#64748B';
    c.font = '13px Arial, Helvetica, sans-serif';
    c.textAlign = 'right';
    c.fillText('Seed: ' + sim.seedStr + ' (SLA Compliance: ' + slaPct + ')', LW - pad, 32);
    c.textAlign = 'left';

    c.fillStyle = '#0F172A';
    c.font = 'bold ' + (isPortrait ? '28px' : '30px') + ' Arial, Helvetica, sans-serif';
    c.fillText('Survive 10M QPS: GPU & Agent Serving Simulator', pad, 64);

    var subLine = sim.finished
      ? (getArchitectRank() + ' - ' + formatWaveAuditLine())
      : (sim.waveName + (sim.activeAlert ? (' - ' + sim.activeAlert) : ''));
    c.fillStyle = '#475569';
    c.font = '15px Arial, Helvetica, sans-serif';
    c.fillText(subLine, pad, 88, contentW);

    // 4-Column Editorial KPI Strip
    var kpiY = 104;
    var kpiH = 68;
    c.fillStyle = '#FFFFFF';
    c.strokeStyle = '#111111';
    c.lineWidth = 1.25;
    c.beginPath();
    c.roundRect(pad, kpiY, contentW, kpiH, 5);
    c.fill();
    c.stroke();

    var p99Round = Math.round(sim.p99Ms);
    var p99Col = p99Round <= 240 ? '#047857' : (p99Round <= SLA_CEILING_MS ? '#B45309' : '#B91C1C');
    var gmCol = sim.grossMargin >= 60 ? '#047857' : (sim.grossMargin >= 20 ? '#B45309' : '#B91C1C');
    var tiles = [
      { k: 'Ingress load', v: sim.finished ? ('Peak ' + sim.peakQpsM.toFixed(2) + 'M QPS') : dom.metricLoad.textContent, col: '#0F172A' },
      { k: 'P99 tail latency (<350 ms)', v: p99Round + ' ms', col: p99Col },
      { k: 'Micro-batch & draft \u03b1', v: 'Batch ' + sim.batchSize + ', \u03b1=' + sim.alpha.toFixed(2), col: '#0F172A' },
      { k: 'Gross margin', v: sim.grossMargin.toFixed(1) + '%', col: gmCol }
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
      c.font = 'bold 22px Arial, Helvetica, sans-serif';
      c.fillText(tiles[i].v, tx + 16, kpiY + 52, colW - 28);
    }

    var swSpecs = [
      { name: '1. 15 ms SLM Router', on: sim.defenses.router, trap: sim.traps.marginTrap, st: sim.defenses.router ? 'ON (-85%)' : 'OFF', desc: 'Deflects 85% routine queries to $0.08/1M fast lane' },
      { name: '2. Paged KV + 256-Tok', on: sim.defenses.paged, trap: sim.traps.holTrap, st: sim.defenses.paged ? 'ON (4% waste)' : 'OFF', desc: 'Packs KV pages and slices 2K vision prefill stalls' },
      { name: '3. Kernel Precision', on: true, trap: sim.traps.fp8Trap, st: sim.traps.fp8Trap ? 'W4A16 Tax!' : (sim.defenses.fp8 ? 'Native FP8' : 'W4A16 INT4'), desc: 'W4A16 below Batch 64; Native FP8 above Batch 64' },
      { name: '4. EAGLE Draft Head', on: sim.defenses.eagle && !sim.traps.eagleTrap, trap: sim.traps.eagleTrap, st: sim.traps.eagleTrap ? 'Batch/a Tax!' : (sim.defenses.eagle ? 'ON (2.4x)' : 'OFF'), desc: '2.4x decode boost below Batch 64 when \u03b1 >= 0.45' },
      { name: '5. MCP Idempotency', on: sim.defenses.mcp, trap: sim.traps.mcpTrap, st: sim.defenses.mcp ? 'ON (Guarded)' : 'OFF', desc: 'Prevents downstream 504 timeouts from 8x retry storms' }
    ];

    function drawFramedArenaCard(cardX, cardY, cardW, cardH) {
      var barH = 32;
      c.save();
      c.fillStyle = '#FFFFFF';
      c.strokeStyle = '#111111';
      c.lineWidth = 1.3;
      c.beginPath();
      c.roundRect(cardX, cardY, cardW, cardH, 5);
      c.fill();
      c.stroke();

      c.fillStyle = '#F3F1EC';
      c.beginPath();
      c.roundRect(cardX + 0.7, cardY + 0.7, cardW - 1.4, barH, [5, 5, 0, 0]);
      c.fill();
      c.strokeStyle = '#CBD5E1';
      c.lineWidth = 1;
      c.beginPath();
      c.moveTo(cardX, cardY + barH);
      c.lineTo(cardX + cardW, cardY + barH);
      c.stroke();

      c.fillStyle = '#0F172A';
      c.font = 'bold 13.5px Arial, Helvetica, sans-serif';
      c.textAlign = 'left';
      c.textBaseline = 'middle';
      c.fillText('8x H100 SXM5 Routing Schematic, KV-Page Allocation & Rolling P99 SLA Trace', cardX + 14, cardY + barH * 0.5 + 0.5);

      var stageW = cardW - 16;
      var stageH = cardH - barH - 12;
      // Uniform isotropic scale (sx === sy) over canonical 1040 x 370 vector scene - ZERO stretching!
      var iso = Math.min(stageW / 1040, stageH / 370);
      var ox = cardX + 8 + (stageW - 1040 * iso) * 0.5;
      var oy = cardY + barH + 6 + (stageH - 370 * iso) * 0.5;

      c.beginPath();
      c.rect(cardX + 2, cardY + barH + 1, cardW - 4, cardH - barH - 3);
      c.clip();
      c.translate(ox, oy);
      c.scale(iso, iso);
      drawArenaScene(c, 1040, 370);
      c.restore();
    }

    if (isPortrait) {
      // 4:5 Portrait: Arena Card (exact 2.81:1 body!) + 5 Clean Switch Summary Cards below
      drawFramedArenaCard(pad, 190, contentW, 404);

      var swStart = 614;
      for (var sp = 0; sp < 5; sp++) {
        var sy = swStart + sp * 132;
        var item = swSpecs[sp];
        c.fillStyle = item.trap ? '#FFFBEB' : (item.on ? '#F0FDF4' : '#FFFFFF');
        c.strokeStyle = item.trap ? '#D97706' : (item.on ? '#047857' : '#CBD5E1');
        c.lineWidth = 1.4;
        c.beginPath();
        c.roundRect(pad, sy, contentW, 116, 6);
        c.fill();
        c.stroke();

        c.textAlign = 'left';
        c.textBaseline = 'alphabetic';
        c.fillStyle = '#0F172A';
        c.font = 'bold 20px Arial, Helvetica, sans-serif';
        c.fillText(item.name, pad + 20, sy + 42);

        c.fillStyle = '#475569';
        c.font = '16px Arial, Helvetica, sans-serif';
        c.fillText(item.desc, pad + 20, sy + 80);

        c.textAlign = 'right';
        c.fillStyle = item.trap ? '#B45309' : (item.on ? '#047857' : '#64748B');
        c.font = 'bold 18px Arial, Helvetica, sans-serif';
        c.fillText(item.st, pad + contentW - 20, sy + 42);
      }
    } else {
      // 16:9 Landscape: Compact 5-Switch Status Bar (y=186..242) + Full Unclipped Vector Arena Card (y=256..846)
      var swGap = 12;
      var swW = (contentW - swGap * 4) / 5;
      var swBarY = 186;
      for (var sl = 0; sl < 5; sl++) {
        var sxBox = pad + sl * (swW + swGap);
        var spec = swSpecs[sl];
        c.fillStyle = spec.trap ? '#FFFBEB' : (spec.on ? '#F0FDF4' : '#FFFFFF');
        c.strokeStyle = spec.trap ? '#D97706' : (spec.on ? '#047857' : '#CBD5E1');
        c.lineWidth = 1.25;
        c.beginPath();
        c.roundRect(sxBox, swBarY, swW, 56, 5);
        c.fill();
        c.stroke();

        c.textAlign = 'left';
        c.textBaseline = 'alphabetic';
        c.fillStyle = '#0F172A';
        c.font = 'bold 12.5px Arial, Helvetica, sans-serif';
        c.fillText(spec.name, sxBox + 12, swBarY + 23);

        c.fillStyle = spec.trap ? '#B45309' : (spec.on ? '#047857' : '#64748B');
        c.font = 'bold 11.5px Arial, Helvetica, sans-serif';
        c.fillText(spec.st, sxBox + 12, swBarY + 43);
      }

      drawFramedArenaCard(pad, 256, contentW, 590);
    }

    // Clean bottom footer well clear of diagram border
    c.textBaseline = 'alphabetic';
    c.fillStyle = '#475569';
    c.font = '13.5px Arial, Helvetica, sans-serif';
    c.textAlign = 'left';
    c.fillText('rishabhmisra.github.io/labs/survive-10m-qps/', pad, LH - 18);
    c.fillStyle = '#0F172A';
    c.font = 'bold 13.5px Arial, Helvetica, sans-serif';
    c.textAlign = 'right';
    c.fillText('Rishabh Misra - Sculpting Intelligence by Afterdays', LW - pad, LH - 18);
    c.restore();
  }

  function runGuided20sRecording(doneCb) {
    var timers = [];
    sim.mode = 'challenge';
    dom.sandboxControls.hidden = true;
    resetSimulation(true);

    // Accelerate through representative waves over 20s and toggle switches in response to alerts!
    timers.push(setTimeout(function () { sim.defenses.router = true; }, 2200));
    timers.push(setTimeout(function () { sim.elapsed = 20; }, 4500));
    timers.push(setTimeout(function () { sim.defenses.paged = true; sim.defenses.eagle = true; }, 6800));
    timers.push(setTimeout(function () { sim.elapsed = 42; }, 9500));
    timers.push(setTimeout(function () { sim.defenses.fp8 = true; sim.defenses.eagle = false; }, 11800));
    timers.push(setTimeout(function () { sim.elapsed = 60; }, 14000));
    timers.push(setTimeout(function () { sim.elapsed = 78; sim.defenses.mcp = true; }, 17500));
    timers.push(setTimeout(doneCb, 20000));

    return function cleanup() {
      for (var i = 0; i < timers.length; i++) clearTimeout(timers[i]);
    };
  }

  function downloadScorecardPng() {
    var out = document.createElement('canvas');
    out.width = 2400;
    out.height = 1350;
    drawSocialVideoFrame(out.getContext('2d'), 2400, 1350);
    var a = document.createElement('a');
    a.download = 'survive-10m-qps-' + sim.seedStr + '.png';
    a.href = out.toDataURL('image/png');
    a.click();
  }

  function toggleDefense(key) {
    sim.defenses[key] = !sim.defenses[key];
    if (!sim.running && !sim.finished && sim.mode === 'challenge') {
      sim.running = true;
      syncPlaybackChrome();
    }
    stepPhysics(0.016);
    updateTelemetryDom();
    renderArena();
  }

  function setMode(newMode) {
    sim.mode = newMode;
    var isSandbox = newMode === 'sandbox';
    dom.sandboxControls.hidden = !isSandbox;
    dom.modeToggleBtn.textContent = isSandbox ? 'Switch to 90-Second Simulation' : 'Explore Sandbox (No Timer)';
    dom.startBtn.hidden = isSandbox;
    resetSimulation(isSandbox);
  }

  function loop(ts) {
    if (!sim.lastTs) sim.lastTs = ts;
    var dt = Math.min(0.05, (ts - sim.lastTs) / 1000);
    sim.lastTs = ts;

    if (sim.isStageVisible) {
      if ((sim.running || sim.mode === 'sandbox') && !sim.paused) {
        stepPhysics(dt);
        updateTelemetryDom();
      }
      renderArena();
    }
    requestAnimationFrame(loop);
  }

  function init() {
    var params = new URLSearchParams(window.location.search);
    var customSeed = params.get('seed');
    if (customSeed && customSeed.trim()) {
      sim.seedStr = customSeed.trim().slice(0, 32);
    }
    dom.seedBadge.textContent = 'Seed: ' + sim.seedStr;

    syncSliderCss(dom.sandboxRange);

    if (params.get('mode') === 'sandbox') {
      setMode('sandbox');
    } else {
      resetSimulation(false);
    }

    dom.startBtn.addEventListener('click', function () { resetSimulation(true); });
    if (dom.overlayStartBtn) {
      dom.overlayStartBtn.addEventListener('click', function () { resetSimulation(true); });
    }
    if (dom.overlaySandboxBtn) {
      dom.overlaySandboxBtn.addEventListener('click', function () { setMode('sandbox'); });
    }
    dom.modeToggleBtn.addEventListener('click', function () {
      setMode(sim.mode === 'challenge' ? 'sandbox' : 'challenge');
    });

    dom.pauseBtn.addEventListener('click', function () {
      if (!sim.running) return;
      sim.paused = !sim.paused;
      dom.pauseBtn.textContent = sim.paused ? 'Resume' : 'Pause';
    });

    dom.retryBtn.addEventListener('click', function () {
      resetSimulation(sim.mode === 'sandbox');
    });

    dom.sandboxRange.addEventListener('input', function () {
      syncSliderCss(dom.sandboxRange);
      sim.sandboxQpsM = Number(dom.sandboxRange.value) / 10;
    });

    dom.chaosVisionBtn.addEventListener('click', function () { sim.visionBurstSec = 10; });
    dom.chaosEntropyBtn.addEventListener('click', function () {
      sim.sandboxHighEntropy = !sim.sandboxHighEntropy;
      dom.chaosEntropyBtn.textContent = sim.sandboxHighEntropy
        ? 'Entropy \u03b1=0.31 (Active)'
        : 'Entropy \u03b1: 0.79 \u2194 0.31';
    });
    dom.chaosMcpBtn.addEventListener('click', function () { sim.mcpStormSec = 10; });

    dom.defBtn1.addEventListener('click', function () { toggleDefense('router'); });
    dom.defBtn2.addEventListener('click', function () { toggleDefense('paged'); });
    dom.defBtn3.addEventListener('click', function () { toggleDefense('fp8'); });
    dom.defBtn4.addEventListener('click', function () { toggleDefense('eagle'); });
    dom.defBtn5.addEventListener('click', function () { toggleDefense('mcp'); });

    window.addEventListener('keydown', function (e) {
      if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA')) return;
      if (e.key === '1') toggleDefense('router');
      else if (e.key === '2') toggleDefense('paged');
      else if (e.key === '3') toggleDefense('fp8');
      else if (e.key === '4') toggleDefense('eagle');
      else if (e.key === '5') toggleDefense('mcp');
    });

    dom.openScoreBtn.addEventListener('click', openScoreModal);
    dom.closeScoreBtn.addEventListener('click', function () { dom.scoreDialog.close(); });
    dom.playAgainBtn.addEventListener('click', function () {
      dom.scoreDialog.close();
      resetSimulation(true);
    });

    if (!('closedBy' in HTMLDialogElement.prototype)) {
      dom.scoreDialog.addEventListener('click', function (e) {
        if (e.target !== dom.scoreDialog) return;
        var rect = dom.scoreDialog.getBoundingClientRect();
        var inside = e.clientX >= rect.left && e.clientX <= rect.right && e.clientY >= rect.top && e.clientY <= rect.bottom;
        if (!inside) dom.scoreDialog.close();
      });
    }

    dom.copyScoreBtn.addEventListener('click', function () {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(dom.scorePre.textContent).then(function () {
          dom.copyScoreBtn.textContent = 'Copied Report';
          setTimeout(function () { dom.copyScoreBtn.textContent = 'Copy Report & Seed URL'; }, 1800);
        });
      }
    });

    dom.downloadCardBtn.addEventListener('click', downloadScorecardPng);

    if (window.LabSocialRecorder) {
      window.LabSocialRecorder.create({
        barEl: dom.recBar,
        statusEl: dom.recStatus,
        aspectSelectEl: dom.recAspect,
        guidedBtnEl: dom.recGuidedBtn,
        manualBtnEl: dom.recManualBtn,
        modalBtnEl: dom.modalRecordBtn,
        closeModalFn: function () { dom.scoreDialog.close(); },
        filePrefix: 'survive-10m-qps-lab',
        drawFrame: drawSocialVideoFrame,
        runGuidedScript: runGuided20sRecording
      });
    }

    if (dom.stageWrap) {
      if ('contentVisibility' in document.documentElement.style) {
        dom.stageWrap.addEventListener('contentvisibilityautostatechange', function (e) {
          sim.isStageVisible = !e.skipped;
        });
      } else if ('IntersectionObserver' in window) {
        var io = new IntersectionObserver(function (entries) {
          entries.forEach(function (entry) { sim.isStageVisible = entry.isIntersecting; });
        });
        io.observe(dom.stageWrap);
      }
    }

    if ('ResizeObserver' in window) {
      var ro = new ResizeObserver(function () { renderArena(); });
      ro.observe(dom.stageWrap);
    }

    requestAnimationFrame(loop);
  }

  init();
})();
