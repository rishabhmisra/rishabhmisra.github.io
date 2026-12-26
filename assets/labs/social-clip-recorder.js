/* ==========================================================================
   1-Click 60-FPS Social Clip Recorder (Pure #FFFFFF ZLab Compositor)
   Uses native HTMLCanvasElement.captureStream(60) + MediaRecorder (MP4 / WebM)
   ========================================================================== */
(function () {
  'use strict';

  function pickMimeType() {
    if (typeof MediaRecorder === 'undefined') return null;
    var candidates = [
      { mime: 'video/mp4;codecs=avc1.42E01E', ext: 'mp4' },
      { mime: 'video/mp4;codecs=avc1', ext: 'mp4' },
      { mime: 'video/mp4', ext: 'mp4' },
      { mime: 'video/webm;codecs=vp9', ext: 'webm' },
      { mime: 'video/webm;codecs=vp8', ext: 'webm' },
      { mime: 'video/webm', ext: 'webm' }
    ];
    for (var i = 0; i < candidates.length; i++) {
      if (MediaRecorder.isTypeSupported && MediaRecorder.isTypeSupported(candidates[i].mime)) {
        return candidates[i];
      }
    }
    return { mime: '', ext: 'webm' };
  }

  function createRecorderController(opts) {
    // opts: { barEl, statusEl, aspectSelectEl, guidedBtnEl, manualBtnEl, modalBtnEl, filePrefix, drawFrame(ctx, w, h), runGuidedScript(doneCb) }
    var bar = opts.barEl;
    if (!bar) return null;

    var params = new URLSearchParams(window.location.search);
    if (params.get('record') === '1') {
      bar.hidden = false;
    }

    var compCanvas = document.createElement('canvas');
    var compCtx = compCanvas.getContext('2d');
    var recorder = null;
    var chunks = [];
    var rafId = 0;
    var startTs = 0;
    var stopTimeout = 0;
    var cleanupScript = null;
    var isRecording = false;

    function getDimensions() {
      var fmt = opts.aspectSelectEl ? opts.aspectSelectEl.value : '16x9';
      if (fmt === '4x5') return { w: 1080, h: 1350 };
      return { w: 1600, h: 900 };
    }

    function setStatus(msg) {
      if (opts.statusEl) opts.statusEl.textContent = msg;
    }

    function renderCompositeLoop() {
      if (!isRecording) return;
      var dim = getDimensions();
      if (compCanvas.width !== dim.w || compCanvas.height !== dim.h) {
        compCanvas.width = dim.w;
        compCanvas.height = dim.h;
      }
      opts.drawFrame(compCtx, dim.w, dim.h);
      var elapsed = ((performance.now() - startTs) / 1000).toFixed(1);
      setStatus('Recording 60 FPS · ' + elapsed + 's');
      rafId = requestAnimationFrame(renderCompositeLoop);
    }

    function stopRecording() {
      if (!isRecording) return;
      isRecording = false;
      if (rafId) cancelAnimationFrame(rafId);
      if (stopTimeout) clearTimeout(stopTimeout);
      if (typeof cleanupScript === 'function') {
        cleanupScript();
        cleanupScript = null;
      }
      bar.classList.remove('is-recording');
      if (opts.manualBtnEl) opts.manualBtnEl.textContent = 'Record Free-Play';
      if (opts.guidedBtnEl) opts.guidedBtnEl.disabled = false;
      if (recorder && recorder.state !== 'inactive') {
        recorder.stop();
      }
    }

    function startRecording(isGuided) {
      bar.hidden = false;
      if (isRecording) {
        stopRecording();
        return;
      }
      var chosen = pickMimeType();
      if (!chosen || !compCanvas.captureStream) {
        setStatus('MediaRecorder unavailable in this browser');
        return;
      }

      var dim = getDimensions();
      compCanvas.width = dim.w;
      compCanvas.height = dim.h;
      opts.drawFrame(compCtx, dim.w, dim.h);

      var stream = compCanvas.captureStream(60);
      var recOptions = { videoBitsPerSecond: 6000000 };
      if (chosen.mime) recOptions.mimeType = chosen.mime;

      chunks = [];
      recorder = new MediaRecorder(stream, recOptions);
      recorder.ondataavailable = function (e) {
        if (e.data && e.data.size > 0) chunks.push(e.data);
      };
      recorder.onstop = function () {
        var blob = new Blob(chunks, { type: chosen.mime || 'video/webm' });
        var url = URL.createObjectURL(blob);
        var a = document.createElement('a');
        var fmtTag = opts.aspectSelectEl ? opts.aspectSelectEl.value : '16x9';
        a.download = opts.filePrefix + '-' + fmtTag + '-60fps.' + chosen.ext;
        a.href = url;
        a.click();
        setTimeout(function () { URL.revokeObjectURL(url); }, 5000);
        setStatus('Saved 60-FPS ' + chosen.ext.toUpperCase() + ' clip (' + (blob.size / (1024 * 1024)).toFixed(1) + ' MB)');
      };

      isRecording = true;
      startTs = performance.now();
      bar.classList.add('is-recording');
      if (opts.manualBtnEl) opts.manualBtnEl.textContent = 'Stop & Save Clip';
      if (opts.guidedBtnEl) opts.guidedBtnEl.disabled = !!isGuided;

      recorder.start(250);
      renderCompositeLoop();

      if (isGuided && typeof opts.runGuidedScript === 'function') {
        cleanupScript = opts.runGuidedScript(function () {
          stopRecording();
        });
      } else {
        // Safety cap at 45s so unbounded recordings never bloat memory
        stopTimeout = setTimeout(stopRecording, 45000);
      }
    }

    if (opts.guidedBtnEl) {
      opts.guidedBtnEl.addEventListener('click', function () {
        startRecording(true);
      });
    }

    if (opts.manualBtnEl) {
      opts.manualBtnEl.addEventListener('click', function () {
        startRecording(false);
      });
    }

    if (opts.modalBtnEl) {
      opts.modalBtnEl.addEventListener('click', function () {
        if (opts.closeModalFn) opts.closeModalFn();
        bar.hidden = false;
        bar.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        startRecording(true);
      });
    }

    return {
      startGuided: function () { startRecording(true); },
      stop: stopRecording
    };
  }

  window.LabSocialRecorder = {
    create: createRecorderController
  };
})();
