/**
 * VITA Holographic QR Vault — Ultra-Minimalist Icon-First Controller
 */
(function () {
  "use strict";

  const { mountTopbar, sharedSurface, demoPng, reportActivity } = window.VitaDemosRegistry;
  const { encodeQR, decodeQRMatrix } = window.VitaQR;
  const { DNACellularEngine, compileQRToDNA } = window.VitaDNAEngine;

  mountTopbar({ activeDemoId: "holographic_memory_vault", basePath: "../" });

  // ---------------------------------------------------------------------------
  // DOM References
  // ---------------------------------------------------------------------------
  const canvas = document.getElementById("vault-canvas");
  const ctx = canvas.getContext("2d");
  const canvasFrame = document.getElementById("canvas-frame");
  const splitHandle = document.getElementById("split-handle");
  const splitKnob = document.getElementById("split-knob");
  const sparkCanvas = document.getElementById("sparkline-canvas");
  const sparkCtx = sparkCanvas.getContext("2d");

  const elFpsStep = document.getElementById("fps-step-label");
  const elDecoderBanner = document.getElementById("decoder-banner");
  const elDecodedPayload = document.getElementById("decoded-payload-box");
  const elDecoderFidelity = document.getElementById("decoder-fidelity-text");
  const elMCompileMs = document.getElementById("m-compile-ms");

  const elInputPayload = document.getElementById("input-payload");
  const elPayloadError = document.getElementById("payload-error");

  const elSliderBrush = document.getElementById("slider-brush");
  const elValBrush = document.getElementById("val-brush");
  const elSliderFireRate = document.getElementById("slider-fire-rate");
  const elValFireRate = document.getElementById("val-fire-rate");
  const elSliderSpeed = document.getElementById("slider-speed");
  const elValSpeed = document.getElementById("val-speed");
  const elSliderAngle = document.getElementById("slider-angle");
  const elValAngle = document.getElementById("val-angle");

  const btnPlayPause = document.getElementById("btn-play-pause");
  const iconPause = document.getElementById("icon-pause");
  const iconPlay = document.getElementById("icon-play");
  const btnStepOnce = document.getElementById("btn-step-once");
  const btnAutoShowcase = document.getElementById("btn-auto-showcase");
  const btnLazarus = document.getElementById("btn-lazarus");
  const btnWipe99 = document.getElementById("btn-wipe-99");
  const btnWipe95 = document.getElementById("btn-wipe-95");
  const btnSlash = document.getElementById("btn-slash");
  const btnCosmicStorm = document.getElementById("btn-cosmic-storm");
  const btnSeedFresh = document.getElementById("btn-seed-fresh");
  const btnHotSwap = document.getElementById("btn-hotswap");
  const btnCompileRegrow = document.getElementById("btn-compile-regrow");
  const btnH10 = document.getElementById("btn-h10");
  const btnSparse = document.getElementById("btn-sparse");
  const btnExportDna = document.getElementById("btn-export-dna");
  const btnExportPng = document.getElementById("btn-export-png");
  const btnResetPhysics = document.getElementById("btn-reset-physics");

  // ---------------------------------------------------------------------------
  // State
  // ---------------------------------------------------------------------------
  let qrResult = null;
  let dna = null;
  let engine = null;

  const offCanvas = document.createElement("canvas");
  const offCtx = offCanvas.getContext("2d");
  let offImgData = null;

  const state = {
    running: true,
    viewMode: "qr", // "qr" | "split" | "wound" | "uv"
    dnaMode: "exact_spline",
    ecLevel: "M",
    splitRatio: 0.5,
    brushRadius: 8,
    fireRate: 0.5,
    stepsPerFrame: 2,
    angleDeg: 0,
    h10Brake: true,
    sparseMode: true,
    cosmicStorm: false,
    erasing: false,
    draggingSplit: false,
    lastPointerCell: null,
    showcaseTimer: null,
    autoShowcaseActive: false,
  };

  const MAX_HIST = 140;
  const histAlive = [];
  const histFidelity = [];
  const histWound = [];

  let decodeFrameTick = 0;
  let lastSample = null;

  function syncPlayIcons() {
    iconPause.style.display = state.running ? "block" : "none";
    iconPlay.style.display = state.running ? "none" : "block";
  }

  // ---------------------------------------------------------------------------
  // Compile & Hot-Swap
  // ---------------------------------------------------------------------------
  function compileCurrentPayload(mode = "healthy") {
    const text = elInputPayload.value.trim() || "VITA";
    try {
      const nextQr = encodeQR(text, state.ecLevel);
      elPayloadError.style.display = "none";

      const nextDna = compileQRToDNA(nextQr, {
        dnaType: state.dnaMode,
        quietModules: 2,
        cellsPerModule: nextQr.size <= 25 ? 3 : 2,
        padCells: 2,
      });

      const canHotSwap =
        mode === "hotswap" &&
        engine !== null &&
        nextDna.height === dna.height &&
        nextDna.width === dna.width;

      qrResult = nextQr;
      dna = nextDna;

      if (canHotSwap) {
        engine.hotSwapDNA(dna);
      } else {
        engine = new DNACellularEngine(dna, { margin: 12 });
        offCanvas.width = engine.gridW;
        offCanvas.height = engine.gridH;
        offImgData = offCtx.createImageData(engine.gridW, engine.gridH);

        if (mode === "seed") {
          engine.seedSingleCell();
        } else {
          engine.initializeHealthy();
          if (mode === "hotswap") engine.catastrophicWipe(0.92, false);
        }
      }

      const kb = (dna.payloadBytes / 1024).toFixed(1);
      elMCompileMs.textContent = `${dna.compileMs.toFixed(1)} ms · ${kb} KB`;
      runLiveDecode(true);
    } catch (err) {
      elPayloadError.textContent = err.message;
      elPayloadError.style.display = "block";
    }
  }

  // ---------------------------------------------------------------------------
  // Live Zero-Peeking GF(256) Decoder
  // ---------------------------------------------------------------------------
  function runLiveDecode(force = false) {
    if (!engine) return;
    if (!force && decodeFrameTick++ % 3 !== 0) return;

    const sample = engine.sampleLiveQRModules();
    lastSample = sample;

    if (Math.abs(state.angleDeg) > 4) {
      elDecoderBanner.className = "decoder-pill state-rs";
      elDecodedPayload.textContent = `θ = ${state.angleDeg > 0 ? "+" : ""}${state.angleDeg}°`;
      elDecoderFidelity.textContent = "QR";
      elDecoderBanner.title = "Rotated Sobel perception active — scannable by phone camera";
      return;
    }

    const dec = decodeQRMatrix(sample.modules, sample.size);
    const fid = sample.moduleFidelityPct;
    elDecoderFidelity.textContent = `${fid.toFixed(0)}%`;

    if (dec.ok) {
      const exact = dec.errorsCorrected === 0 && fid >= 99.9;
      elDecoderBanner.className = exact ? "decoder-pill state-exact" : "decoder-pill state-rs";
      elDecodedPayload.textContent = dec.text;
      elDecoderBanner.title = exact
        ? `Lossless · V${qrResult.version} EC-${qrResult.ecLevel} · 0 RS errors · RMSE ${sample.rmse.toFixed(4)}`
        : `RS lock · corrected ${dec.errorsCorrected} byte error(s) · RMSE ${sample.rmse.toFixed(4)}`;
    } else {
      elDecoderBanner.className = "decoder-pill state-lost";
      elDecodedPayload.textContent = "Healing…";
      elDecoderBanner.title = `${dec.reason} · Finder ${(dec.finderScore * 100).toFixed(0)}% · RMSE ${sample.rmse.toFixed(4)}`;
    }
  }

  // ---------------------------------------------------------------------------
  // Minimal Ink-on-Paper Canvas Renderer
  // ---------------------------------------------------------------------------
  function renderCellPixel(mode, i, pxOut, pIdx, transparent) {
    const alive = engine.m[i] > 0.5;
    const w = engine.w[i];

    if (mode === "wound") {
      const isActive = engine.activeMask[i] === 1;
      const t = Math.min(1.0, w * 0.9);
      if (t > 0.025) {
        let r, g, b;
        if (t < 0.45) {
          const u = t / 0.45;
          r = 219 + (15 - 219) * u;
          g = 234 + (95 - 234) * u;
          b = 254 + (140 - 254) * u;
        } else {
          const u = (t - 0.45) / 0.55;
          r = 15 + (205 - 15) * u;
          g = 95 + (62 - 95) * u;
          b = 140 + (48 - 140) * u;
        }
        pxOut[pIdx] = r; pxOut[pIdx + 1] = g; pxOut[pIdx + 2] = b;
      } else if (isActive) {
        pxOut[pIdx] = 224; pxOut[pIdx + 1] = 236; pxOut[pIdx + 2] = 246;
      } else if (alive) {
        const lum = 0.299 * engine.r[i] + 0.587 * engine.g[i] + 0.114 * engine.b[i];
        const v = lum > 0.5 ? 249 : 236;
        pxOut[pIdx] = v; pxOut[pIdx + 1] = v + 1; pxOut[pIdx + 2] = v + 3;
      } else if (transparent) {
        pxOut[pIdx + 3] = 0;
        return;
      } else {
        pxOut[pIdx] = 252; pxOut[pIdx + 1] = 253; pxOut[pIdx + 2] = 255;
      }
      pxOut[pIdx + 3] = 255;
      return;
    }

    if (mode === "uv") {
      if (alive) {
        const uNorm = Math.max(0, Math.min(1, engine.u[i] * 0.52 + 0.5));
        const vNorm = Math.max(0, Math.min(1, engine.v[i] * 0.52 + 0.5));
        const modShade = engine.r[i] < 0.45 ? 0.62 : 1.0;
        pxOut[pIdx] = Math.round((70 + uNorm * 175) * modShade);
        pxOut[pIdx + 1] = Math.round((115 + (1 - uNorm) * 65 + vNorm * 65) * modShade);
        pxOut[pIdx + 2] = Math.round((105 + vNorm * 135) * modShade);
      } else {
        const a = Math.min(0.7, w * 0.65);
        if (transparent) {
          pxOut[pIdx] = 15; pxOut[pIdx + 1] = 95; pxOut[pIdx + 2] = 140;
          pxOut[pIdx + 3] = 255 * a;
          return;
        }
        pxOut[pIdx] = 245 * (1 - a) + 15 * a;
        pxOut[pIdx + 1] = 246 * (1 - a) + 95 * a;
        pxOut[pIdx + 2] = 249 * (1 - a) + 140 * a;
      }
      pxOut[pIdx + 3] = 255;
      return;
    }

    if (alive) {
      let r = engine.r[i] * 255;
      let g = engine.g[i] * 255;
      let b = engine.b[i] * 255;
      const isTumorColor = r > 170 && g < 140 && b > 90;
      if (!isTumorColor) {
        r = r > 220 ? 255 : r < 40 ? 20 : r;
        g = g > 220 ? 255 : g < 40 ? 24 : g;
        b = b > 220 ? 255 : b < 40 ? 31 : b;
      }
      if (w > 0.08 && !isTumorColor) {
        const a = Math.min(0.75, (w - 0.08) * 0.65);
        r = r * (1 - a) + 15 * a;
        g = g * (1 - a) + 118 * a;
        b = b * (1 - a) + 168 * a;
      }
      pxOut[pIdx] = r; pxOut[pIdx + 1] = g; pxOut[pIdx + 2] = b; pxOut[pIdx + 3] = 255;
    } else {
      const a = Math.min(0.9, w * 0.85);
      if (transparent) {
        // The QR modules and their white quiet zone are living cells above.
        // Only the wound signal occupies the empty field around them.
        pxOut[pIdx] = 212; pxOut[pIdx + 1] = 74; pxOut[pIdx + 2] = 58;
        pxOut[pIdx + 3] = 255 * a;
        return;
      }
      pxOut[pIdx] = 240 * (1 - a) + 212 * a;
      pxOut[pIdx + 1] = 242 * (1 - a) + 74 * a;
      pxOut[pIdx + 2] = 246 * (1 - a) + 58 * a;
      pxOut[pIdx + 3] = 255;
    }
  }

  function renderMainCanvas(transparent = sharedSurface) {
    if (!engine || !offImgData) return;

    const W = engine.gridW;
    const H = engine.gridH;
    const px = offImgData.data;
    const splitCol = Math.round(W * state.splitRatio);

    for (let y = 0; y < H; y++) {
      const rowOff = y * W;
      for (let x = 0; x < W; x++) {
        const i = rowOff + x;
        const mode = state.viewMode === "split" ? (x < splitCol ? "qr" : "wound") : state.viewMode;
        renderCellPixel(mode, i, px, i * 4, transparent);
      }
    }

    offCtx.putImageData(offImgData, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(offCanvas, 0, 0, canvas.width, canvas.height);

    // Subtle pulsing reticle around 1 surviving cell (no bulky text box)
    if (engine.lazarusMarker && engine.lazarusMarker.ttl > 0) {
      const mk = engine.lazarusMarker;
      const sx = ((mk.x + 0.5) / W) * canvas.width;
      const sy = ((mk.y + 0.5) / H) * canvas.height;
      const alpha = Math.min(1, mk.ttl / 35);
      const pulse = 11 + 5 * Math.sin(mk.ttl * 0.25);

      ctx.save();
      ctx.strokeStyle = `rgba(192, 57, 43, ${alpha})`;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(sx, sy, pulse, 0, Math.PI * 2);
      ctx.stroke();

      ctx.strokeStyle = `rgba(15, 95, 140, ${alpha})`;
      ctx.beginPath();
      ctx.moveTo(sx - pulse - 5, sy); ctx.lineTo(sx - 4, sy);
      ctx.moveTo(sx + 4, sy); ctx.lineTo(sx + pulse + 5, sy);
      ctx.moveTo(sx, sy - pulse - 5); ctx.lineTo(sx, sy - 4);
      ctx.moveTo(sx, sy + 4); ctx.lineTo(sx, sy + pulse + 5);
      ctx.stroke();
      ctx.restore();
    }

    // Brush preview ring
    if (state.lastPointerCell && !state.draggingSplit) {
      const { x, y } = state.lastPointerCell;
      const sx = ((x + 0.5) / W) * canvas.width;
      const sy = ((y + 0.5) / H) * canvas.height;
      const sr = (state.brushRadius / W) * canvas.width;
      ctx.save();
      ctx.strokeStyle = state.erasing ? "rgba(192, 57, 43, 0.85)" : "rgba(15, 95, 140, 0.45)";
      ctx.lineWidth = 1.3;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.arc(sx, sy, sr, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }

  function renderSparkline() {
    const w = sparkCanvas.width;
    const h = sparkCanvas.height;
    sparkCtx.clearRect(0, 0, w, h);

    const draw = (arr, color) => {
      if (arr.length < 2) return;
      sparkCtx.strokeStyle = color;
      sparkCtx.lineWidth = 1.4;
      sparkCtx.beginPath();
      for (let i = 0; i < arr.length; i++) {
        const x = (i / (MAX_HIST - 1)) * w;
        const norm = Math.max(0, Math.min(1, arr[i] / 100));
        const y = h - 2 - norm * (h - 4);
        if (i === 0) sparkCtx.moveTo(x, y);
        else sparkCtx.lineTo(x, y);
      }
      sparkCtx.stroke();
    };

    draw(histWound, "rgba(192, 57, 43, 0.55)");
    draw(histAlive, "rgba(15, 95, 140, 0.75)");
    draw(histFidelity, "#197a56");
  }

  function updateTelemetryUI() {
    const tel = engine.getTelemetry();
    elFpsStep.textContent = `${tel.sparseSavedPct.toFixed(0)}% sparse`;
    elFpsStep.title = `Step ${tel.stepCount} · Alive ${tel.alivePct.toFixed(1)}% · Sparse saved ${tel.sparseSavedPct.toFixed(1)}%`;

    const woundNorm = Math.min(100, (tel.totalWound / Math.max(1, tel.expectedAliveCells * 0.25)) * 100);
    histAlive.push(tel.alivePct);
    histFidelity.push(lastSample ? lastSample.moduleFidelityPct : tel.alivePct);
    histWound.push(woundNorm);
    reportActivity(woundNorm);
    if (histAlive.length > MAX_HIST) {
      histAlive.shift();
      histFidelity.shift();
      histWound.shift();
    }
    renderSparkline();
  }

  // ---------------------------------------------------------------------------
  // Pointer Interaction
  // ---------------------------------------------------------------------------
  function clientToCell(clientX, clientY) {
    const rect = canvasFrame.getBoundingClientRect();
    const nx = (clientX - rect.left) / rect.width;
    const ny = (clientY - rect.top) / rect.height;
    return {
      nx: Math.max(0, Math.min(1, nx)),
      ny: Math.max(0, Math.min(1, ny)),
      x: Math.floor(nx * engine.gridW),
      y: Math.floor(ny * engine.gridH),
    };
  }

  function updateSplitUI() {
    if (state.viewMode === "split") {
      splitHandle.classList.add("visible");
      splitHandle.style.left = `${state.splitRatio * 100}%`;
    } else {
      splitHandle.classList.remove("visible");
    }
  }

  splitKnob.addEventListener("pointerdown", (e) => {
    e.stopPropagation();
    state.draggingSplit = true;
    splitKnob.setPointerCapture(e.pointerId);
  });

  canvasFrame.addEventListener("pointerdown", (e) => {
    if (state.draggingSplit) return;
    cancelAutoShowcase();
    const pos = clientToCell(e.clientX, e.clientY);
    state.lastPointerCell = pos;
    state.erasing = true;
    canvasFrame.setPointerCapture(e.pointerId);
    engine.eraseCircle(pos.y, pos.x, state.brushRadius);
    runLiveDecode(true);
  });

  canvasFrame.addEventListener("pointermove", (e) => {
    const pos = clientToCell(e.clientX, e.clientY);
    state.lastPointerCell = pos;
    if (state.draggingSplit) {
      state.splitRatio = Math.max(0.08, Math.min(0.92, pos.nx));
      updateSplitUI();
      return;
    }
    if (state.erasing) engine.eraseCircle(pos.y, pos.x, state.brushRadius);
  });

  window.addEventListener("pointerup", () => {
    state.erasing = false;
    state.draggingSplit = false;
  });

  canvasFrame.addEventListener("pointerleave", () => {
    state.lastPointerCell = null;
  });

  // ---------------------------------------------------------------------------
  // Automated 99.98% Single-Cell Showcase
  // ---------------------------------------------------------------------------
  function cancelAutoShowcase() {
    if (state.showcaseTimer) {
      clearTimeout(state.showcaseTimer);
      state.showcaseTimer = null;
    }
    state.autoShowcaseActive = false;
    btnAutoShowcase.classList.remove("active");
  }

  function setViewMode(mode) {
    state.viewMode = mode;
    document.querySelectorAll("#view-mode-tabs button").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === mode);
    });
    updateSplitUI();
  }

  function runAutoShowcase() {
    if (state.autoShowcaseActive) {
      cancelAutoShowcase();
      return;
    }
    state.autoShowcaseActive = true;
    state.running = true;
    syncPlayIcons();
    btnAutoShowcase.classList.add("active");

    state.angleDeg = 0;
    elSliderAngle.value = "0";
    elValAngle.textContent = "0°";
    state.h10Brake = true;
    btnH10.classList.add("active");
    btnH10.classList.remove("danger");
    state.sparseMode = true;
    btnSparse.classList.add("active");
    state.cosmicStorm = false;
    btnCosmicStorm.classList.remove("active");

    engine.initializeHealthy();
    setViewMode("split");
    state.splitRatio = 0.5;
    updateSplitUI();

    state.showcaseTimer = setTimeout(() => {
      if (!state.autoShowcaseActive) return;
      engine.catastrophicWipe(0.99, true);
      runLiveDecode(true);

      state.showcaseTimer = setTimeout(() => {
        if (!state.autoShowcaseActive) return;
        setViewMode("qr");
        cancelAutoShowcase();
      }, 4400);
    }, 650);
  }

  // ---------------------------------------------------------------------------
  // Control Wiring
  // ---------------------------------------------------------------------------
  document.querySelectorAll("#view-mode-tabs button").forEach((btn) => {
    btn.addEventListener("click", () => {
      cancelAutoShowcase();
      setViewMode(btn.dataset.view);
    });
  });

  btnAutoShowcase.addEventListener("click", runAutoShowcase);

  btnPlayPause.addEventListener("click", () => {
    state.running = !state.running;
    syncPlayIcons();
  });

  btnStepOnce.addEventListener("click", () => {
    state.running = false;
    syncPlayIcons();
    engine.step({
      fireRate: state.fireRate,
      angleDeg: state.angleDeg,
      h10BrakeEnabled: state.h10Brake,
      sparseMode: state.sparseMode,
    });
    runLiveDecode(true);
    updateTelemetryUI();
    renderMainCanvas();
  });

  btnLazarus.addEventListener("click", () => {
    cancelAutoShowcase();
    engine.catastrophicWipe(0.99, true);
    runLiveDecode(true);
  });

  btnWipe99.addEventListener("click", () => {
    cancelAutoShowcase();
    engine.catastrophicWipe(0.99, false);
    runLiveDecode(true);
  });

  btnWipe95.addEventListener("click", () => {
    cancelAutoShowcase();
    engine.catastrophicWipe(0.95, false);
    runLiveDecode(true);
  });

  btnSlash.addEventListener("click", () => {
    cancelAutoShowcase();
    engine.slashCut(Math.random() < 0.45);
    runLiveDecode(true);
  });

  btnCosmicStorm.addEventListener("click", () => {
    state.cosmicStorm = !state.cosmicStorm;
    btnCosmicStorm.classList.toggle("active", state.cosmicStorm);
  });

  btnSeedFresh.addEventListener("click", () => {
    cancelAutoShowcase();
    engine.seedSingleCell();
    runLiveDecode(true);
  });

  elInputPayload.addEventListener("keydown", (e) => {
    if (e.key === "Enter") compileCurrentPayload("hotswap");
  });

  btnHotSwap.addEventListener("click", () => compileCurrentPayload("hotswap"));
  btnCompileRegrow.addEventListener("click", () => compileCurrentPayload("seed"));

  document.querySelectorAll("#dna-mode-pills button").forEach((b) => {
    b.addEventListener("click", () => {
      state.dnaMode = b.dataset.dna;
      document.querySelectorAll("#dna-mode-pills button").forEach((x) => x.classList.toggle("active", x === b));
      compileCurrentPayload("hotswap");
    });
  });

  document.querySelectorAll("#ec-level-pills button").forEach((b) => {
    b.addEventListener("click", () => {
      state.ecLevel = b.dataset.ec;
      document.querySelectorAll("#ec-level-pills button").forEach((x) => x.classList.toggle("active", x === b));
      compileCurrentPayload("hotswap");
    });
  });

  elSliderBrush.addEventListener("input", () => {
    state.brushRadius = Number(elSliderBrush.value);
    elValBrush.textContent = `${state.brushRadius}`;
  });

  elSliderFireRate.addEventListener("input", () => {
    state.fireRate = Number(elSliderFireRate.value);
    elValFireRate.textContent = state.fireRate.toFixed(2);
  });

  elSliderSpeed.addEventListener("input", () => {
    state.stepsPerFrame = Number(elSliderSpeed.value);
    elValSpeed.textContent = `${state.stepsPerFrame}×`;
  });

  elSliderAngle.addEventListener("input", () => {
    state.angleDeg = Number(elSliderAngle.value);
    elValAngle.textContent = `${state.angleDeg}°`;
  });

  elSliderAngle.addEventListener("change", () => {
    state.angleDeg = Number(elSliderAngle.value);
    elValAngle.textContent = `${state.angleDeg}°`;
    if (engine) {
      engine.seedSingleCell();
      runLiveDecode(true);
    }
  });

  btnH10.addEventListener("click", () => {
    state.h10Brake = !state.h10Brake;
    btnH10.classList.toggle("active", state.h10Brake);
    btnH10.classList.toggle("danger", !state.h10Brake);
    if (engine) engine.wakeAll();
  });

  btnSparse.addEventListener("click", () => {
    state.sparseMode = !state.sparseMode;
    btnSparse.classList.toggle("active", state.sparseMode);
    if (engine && !state.sparseMode) engine.wakeAll();
  });

  btnResetPhysics.addEventListener("click", () => {
    const wasRotated = Math.abs(state.angleDeg) > 0;
    state.fireRate = 0.5;
    state.stepsPerFrame = 2;
    state.angleDeg = 0;
    state.h10Brake = true;
    state.sparseMode = true;
    state.cosmicStorm = false;
    elSliderFireRate.value = "0.50";
    elValFireRate.textContent = "0.50";
    elSliderSpeed.value = "2";
    elValSpeed.textContent = "2×";
    elSliderAngle.value = "0";
    elValAngle.textContent = "0°";
    btnH10.classList.add("active");
    btnH10.classList.remove("danger");
    btnSparse.classList.add("active");
    btnCosmicStorm.classList.remove("active");
    if (engine) {
      if (wasRotated) engine.initializeHealthy();
      else engine.wakeAll();
      runLiveDecode(true);
    }
  });

  btnExportDna.addEventListener("click", () => {
    if (!dna) return;
    const blob = new Blob([dna.toVitaJson()], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${dna.name}.dna.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  btnExportPng.addEventListener("click", () => {
    const url = demoPng(canvas, renderMainCanvas);
    const a = document.createElement("a");
    a.href = url;
    a.download = `vita_qr_v${qrResult.version}.png`;
    a.click();
  });

  // ---------------------------------------------------------------------------
  // Loop
  // ---------------------------------------------------------------------------
  function loop() {
    if (state.running && engine) {
      if (state.cosmicStorm) engine.injectCosmicRays(0.025);
      for (let s = 0; s < state.stepsPerFrame; s++) {
        engine.step({
          fireRate: state.fireRate,
          angleDeg: state.angleDeg,
          h10BrakeEnabled: state.h10Brake,
          sparseMode: state.sparseMode,
        });
      }
      runLiveDecode(false);
      updateTelemetryUI();
    }

    renderMainCanvas();
    requestAnimationFrame(loop);
  }

  syncPlayIcons();
  compileCurrentPayload("healthy");
  updateSplitUI();
  requestAnimationFrame(loop);
})();
