/**
 * VITA GPS-Free Swarm (W1 + W5) — Interactive Distill White-Paper Controller
 */
(function () {
  "use strict";

  const { mountTopbar, sharedSurface, clearDemoCanvas, demoPng, reportActivity } = window.VitaDemosRegistry;
  const { GPSFreeSwarmEngine, sampleDNA } = window.VitaSwarmEngine;

  mountTopbar({ activeDemoId: "gps_free_swarm", basePath: "../" });

  // ---------------------------------------------------------------------------
  // DOM References
  // ---------------------------------------------------------------------------
  const canvas = document.getElementById("swarm-canvas");
  const ctx = canvas.getContext("2d");
  const canvasFrame = document.getElementById("canvas-frame");
  const splitHandle = document.getElementById("split-handle");
  const splitKnob = document.getElementById("split-knob");
  const sparkCanvas = document.getElementById("sparkline-canvas");
  const sparkCtx = sparkCanvas.getContext("2d");

  const elQuietCov = document.getElementById("quiet-cov-label");
  const elStatusBanner = document.getElementById("status-banner");
  const elStatusText = document.getElementById("status-text");
  const elStatusPct = document.getElementById("status-pct");
  const elConsensusStat = document.getElementById("m-consensus-stat");

  const btnPlayPause = document.getElementById("btn-play-pause");
  const iconPause = document.getElementById("icon-pause");
  const iconPlay = document.getElementById("icon-play");
  const btnStepOnce = document.getElementById("btn-step-once");
  const btnAutoShowcase = document.getElementById("btn-auto-showcase");
  const btnHand = document.getElementById("btn-hand");

  const btnWipe80 = document.getElementById("btn-wipe-80");
  const btnWipe50 = document.getElementById("btn-wipe-50");
  const btnScatter = document.getElementById("btn-scatter");
  const btnRecruit = document.getElementById("btn-recruit");
  const btnReseed = document.getElementById("btn-reseed");

  const elSliderBrush = document.getElementById("slider-brush");
  const elValBrush = document.getElementById("val-brush");
  const elSliderSense = document.getElementById("slider-sense");
  const elValSense = document.getElementById("val-sense");
  const elSliderSpeed = document.getElementById("slider-speed");
  const elValSpeed = document.getElementById("val-speed");
  const elSliderNoise = document.getElementById("slider-noise");
  const elValNoise = document.getElementById("val-noise");

  const btnEdges = document.getElementById("btn-edges");
  const btnExportPng = document.getElementById("btn-export-png");
  const btnResetPhysics = document.getElementById("btn-reset-physics");

  // ---------------------------------------------------------------------------
  // State
  // ---------------------------------------------------------------------------
  const PAD = 22;
  const HALF_SPAN = canvas.width * 0.5 - PAD;
  const CENTER = canvas.width * 0.5;
  const VIEW_LIMIT = (CENTER - 12) / HALF_SPAN; // Leave room for dots, trails and wound halos.

  const swarm = new GPSFreeSwarmEngine({
    formation: "vita",
    nAgents: 240,
    senseRadius: 0.28,
    sensorNoise: 0.002,
  });

  // Offscreen whisper-faint DNA contour backing plate (re-baked only on formation change)
  const guideCanvas = document.createElement("canvas");
  guideCanvas.width = 160;
  guideCanvas.height = 160;
  const guideCtx = guideCanvas.getContext("2d");
  let guideBounds;
  let viewX = 0, viewY = 0;

  const state = {
    running: true,
    viewMode: "swarm", // "swarm" | "split" | "wound" | "uv"
    formation: "vita",
    splitRatio: 0.5,
    brushRadius: 0.24,
    senseRadius: 0.28,
    stepsPerFrame: 2,
    sensorNoise: 0.002,
    showEdges: true,
    handTool: false,
    offsetX: 0,
    offsetY: 0,
    pointerArena: null,
    showcaseTimer: null,
    autoShowcaseActive: false,
  };
  let gesture = null;

  const MAX_HIST = 140;
  const histCov = [];
  const histWound = [];

  function syncPlayIcons() {
    iconPause.style.display = state.running ? "block" : "none";
    iconPlay.style.display = state.running ? "none" : "block";
  }

  // ---------------------------------------------------------------------------
  // Bake Subtle Architectural DNA Silhouette Guide (Whisper-Quiet Paper Tint)
  // ---------------------------------------------------------------------------
  function bakeDnaGuide() {
    const W = guideCanvas.width;
    const H = guideCanvas.height;
    const img = guideCtx.createImageData(W, H);
    const data = img.data;
    const dna = swarm.dna;
    const tmp = { sdf: 0, gx: 0, gy: 0 };
    guideBounds = { left: 1, right: -1, top: 1, bottom: -1 };

    for (let y = 0; y < H; y++) {
      const ny = (y / (H - 1)) * 2 - 1;
      for (let x = 0; x < W; x++) {
        const nx = (x / (W - 1)) * 2 - 1;
        sampleDNA(dna, nx, ny, tmp);
        const o = (y * W + x) * 4;
        if (tmp.sdf <= 0) {
          guideBounds.left = Math.min(guideBounds.left, nx);
          guideBounds.right = Math.max(guideBounds.right, nx);
          guideBounds.top = Math.min(guideBounds.top, ny);
          guideBounds.bottom = Math.max(guideBounds.bottom, ny);
          // Ultra-quiet interior tint + crisp hairline boundary hint
          const isRim = tmp.sdf > -0.022;
          data[o + 0] = 15;
          data[o + 1] = 95;
          data[o + 2] = 140;
          data[o + 3] = isRim ? 22 : 9;
        } else {
          data[o + 3] = 0;
        }
      }
    }
    guideCtx.putImageData(img, 0, 0);
  }

  // ---------------------------------------------------------------------------
  // Coordinate Helpers
  // ---------------------------------------------------------------------------
  function fitOffset(offset, min, max) {
    const low = Math.min(0, -VIEW_LIMIT - min);
    const high = Math.max(0, VIEW_LIMIT - max);
    return Math.max(low, Math.min(high, offset));
  }

  function updateViewport() {
    // Older cached engines expose the same anchor coordinates directly.
    const a = swarm.anchorIdx;
    const origin = swarm.getFormationOrigin?.() ?? {
      x: swarm.alive[a] ? swarm.px[a] - swarm.u[a] : 0,
      y: swarm.alive[a] ? swarm.py[a] - swarm.v[a] : 0,
    };
    if (state.offsetX || state.offsetY) {
      let { left, right, top, bottom } = guideBounds;
      for (let i = 0; i < swarm.totalAgents; i++) {
        if (!swarm.alive[i]) continue;
        const x = swarm.px[i] - origin.x, y = swarm.py[i] - origin.y;
        left = Math.min(left, x);
        right = Math.max(right, x);
        top = Math.min(top, y);
        bottom = Math.max(bottom, y);
      }
      state.offsetX = fitOffset(state.offsetX, left, right);
      state.offsetY = fitOffset(state.offsetY, top, bottom);
    }
    viewX = origin.x - state.offsetX;
    viewY = origin.y - state.offsetY;
  }

  function arenaToPxX(ax) {
    return CENTER + (ax - viewX) * HALF_SPAN;
  }

  function arenaToPxY(ay) {
    return CENTER + (ay - viewY) * HALF_SPAN;
  }

  function clientToArena(clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    const nx = (clientX - rect.left) / rect.width;
    const ny = (clientY - rect.top) / rect.height;
    const px = nx * canvas.width;
    const py = ny * canvas.height;
    return {
      nx, ny,
      ax: viewX + (px - CENTER) / HALF_SPAN,
      ay: viewY + (py - CENTER) / HALF_SPAN,
    };
  }

  // ---------------------------------------------------------------------------
  // Distill White-Paper Swarm Renderer (4 View Modes)
  // ---------------------------------------------------------------------------
  function drawGuide() {
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(
      guideCanvas,
      CENTER + (state.offsetX - 1) * HALF_SPAN,
      CENTER + (state.offsetY - 1) * HALF_SPAN,
      HALF_SPAN * 2,
      HALF_SPAN * 2
    );
    ctx.restore();
  }

  function drawNeighborEdges(strokeStyle, lineWidth) {
    const nEdges = swarm.edgeCount;
    if (nEdges === 0) return;
    const edges = swarm.edges;
    const px = swarm.px;
    const py = swarm.py;

    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    for (let e = 0; e < nEdges; e++) {
      const i = edges[e * 2];
      const j = edges[e * 2 + 1];
      ctx.moveTo(arenaToPxX(px[i]), arenaToPxY(py[i]));
      ctx.lineTo(arenaToPxX(px[j]), arenaToPxY(py[j]));
    }
    ctx.stroke();
  }

  function renderSwarmLayer(transparent) {
    clearDemoCanvas(ctx, "#ffffff", transparent);

    drawGuide();

    // Delicate hairline local neighbor-graph edges
    if (state.showEdges) {
      drawNeighborEdges("rgba(15, 95, 140, 0.12)", 0.85);
    }

    // Expanding blast shockwave rings
    for (let k = 0; k < swarm.blastRings.length; k++) {
      const br = swarm.blastRings[k];
      ctx.strokeStyle = `rgba(192, 57, 43, ${(br.alpha * 0.55).toFixed(3)})`;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(arenaToPxX(br.x), arenaToPxY(br.y), br.r * HALF_SPAN, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Draw agents: charcoal when settled, academic teal while migrating, vermilion on wound spikes
    const N = swarm.totalAgents;
    const px = swarm.px;
    const py = swarm.py;
    const vx = swarm.vx;
    const vy = swarm.vy;
    const alive = swarm.alive;
    const wound = swarm.wound;
    const shock = swarm.shock;
    const settled = swarm.settled;

    // Subtle velocity streaks for migrating agents
    ctx.lineWidth = 1.1;
    ctx.lineCap = "round";
    for (let i = 0; i < N; i++) {
      if (!alive[i] || settled[i]) continue;
      const spd = Math.hypot(vx[i], vy[i]);
      if (spd < 0.08) continue;
      const sx = arenaToPxX(px[i]);
      const sy = arenaToPxY(py[i]);
      const tail = Math.min(9.5, spd * 6.5);
      const isWounded = wound[i] > 0.72 || shock[i] > 0.35;
      ctx.strokeStyle = isWounded ? "rgba(192, 57, 43, 0.35)" : "rgba(15, 95, 140, 0.32)";
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(sx - (vx[i] / spd) * tail, sy - (vy[i] / spd) * tail);
      ctx.stroke();
    }

    for (let i = 0; i < N; i++) {
      if (!alive[i]) continue;
      const sx = arenaToPxX(px[i]);
      const sy = arenaToPxY(py[i]);
      const w = wound[i];
      const sh = shock[i];
      const isWounded = w > 0.72 || sh > 0.35;

      if (isWounded) {
        ctx.fillStyle = "rgba(192, 57, 43, 0.16)";
        ctx.beginPath();
        ctx.arc(sx, sy, 6.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "#c0392b";
      } else if (settled[i]) {
        ctx.fillStyle = "#181c22";
      } else {
        ctx.fillStyle = "#0f5f8c";
      }

      ctx.beginPath();
      ctx.arc(sx, sy, isWounded ? 3.5 : 3.2, 0, Math.PI * 2);
      ctx.fill();

      // Subtle concentric anchor ring on the single self-elected local seed organizer
      if (i === swarm.anchorIdx) {
        ctx.strokeStyle = "rgba(15, 95, 140, 0.75)";
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.arc(sx, sy, 6.2, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
  }

  function renderWoundLayer(transparent) {
    clearDemoCanvas(ctx, "#fcfdff", transparent);

    drawGuide();

    if (state.showEdges) {
      drawNeighborEdges("rgba(24, 28, 34, 0.055)", 0.75);
    }

    const N = swarm.totalAgents;
    const px = swarm.px;
    const py = swarm.py;
    const alive = swarm.alive;
    const wound = swarm.wound;

    for (let i = 0; i < N; i++) {
      if (!alive[i]) continue;
      const sx = arenaToPxX(px[i]);
      const sy = arenaToPxY(py[i]);
      const t = Math.min(1.0, wound[i] * 0.72);

      if (t < 0.16) {
        ctx.fillStyle = "#cfd7e2";
        ctx.beginPath();
        ctx.arc(sx, sy, 2.7, 0, Math.PI * 2);
        ctx.fill();
      } else {
        let r, g, b;
        if (t < 0.5) {
          const u = (t - 0.16) / 0.34;
          r = 175 + (15 - 175) * u;
          g = 212 + (95 - 212) * u;
          b = 240 + (140 - 240) * u;
        } else {
          const u = (t - 0.5) / 0.5;
          r = 15 + (192 - 15) * u;
          g = 95 + (57 - 95) * u;
          b = 140 + (43 - 140) * u;
        }
        const rr = Math.round(r);
        const gg = Math.round(g);
        const bb = Math.round(b);

        ctx.fillStyle = `rgba(${rr},${gg},${bb},${(0.14 + t * 0.16).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(sx, sy, 4.5 + t * 6.5, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = `rgb(${rr},${gg},${bb})`;
        ctx.beginPath();
        ctx.arc(sx, sy, 3.0 + t * 1.1, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  function renderUvLayer(transparent) {
    clearDemoCanvas(ctx, "#ffffff", transparent);

    drawGuide();

    if (state.showEdges) {
      drawNeighborEdges("rgba(24, 28, 34, 0.08)", 0.8);
    }

    const N = swarm.totalAgents;
    const px = swarm.px;
    const py = swarm.py;
    const uArr = swarm.u;
    const vArr = swarm.v;
    const confArr = swarm.conf;
    const alive = swarm.alive;

    for (let i = 0; i < N; i++) {
      if (!alive[i]) continue;
      const sx = arenaToPxX(px[i]);
      const sy = arenaToPxY(py[i]);
      const uNorm = Math.max(0, Math.min(1, uArr[i] * 0.62 + 0.5));
      const vNorm = Math.max(0, Math.min(1, vArr[i] * 0.62 + 0.5));
      const r = Math.round(62 + uNorm * 176);
      const g = Math.round(108 + (1 - uNorm) * 65 + vNorm * 62);
      const b = Math.round(100 + vNorm * 138);

      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.beginPath();
      ctx.arc(sx, sy, 3.8, 0, Math.PI * 2);
      ctx.fill();

      if (confArr[i] < 0.5) {
        ctx.strokeStyle = "rgba(192, 57, 43, 0.65)";
        ctx.lineWidth = 1.1;
        ctx.stroke();
      } else if (i === swarm.anchorIdx) {
        ctx.strokeStyle = "#181c22";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(sx, sy, 6.2, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
  }

  function renderMainCanvas(transparent = sharedSurface) {
    updateViewport();
    if (state.viewMode === "split") {
      const splitPx = Math.round(canvas.width * state.splitRatio);
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, splitPx, canvas.height);
      ctx.clip();
      renderSwarmLayer(transparent);
      ctx.restore();

      ctx.save();
      ctx.beginPath();
      ctx.rect(splitPx, 0, canvas.width - splitPx, canvas.height);
      ctx.clip();
      renderWoundLayer(transparent);
      ctx.restore();
    } else if (state.viewMode === "wound") {
      renderWoundLayer(transparent);
    } else if (state.viewMode === "uv") {
      renderUvLayer(transparent);
    } else {
      renderSwarmLayer(transparent);
    }

    // Blast brush preview ring
    if (state.pointerArena && !state.handTool && gesture?.kind !== "split") {
      const sx = state.pointerArena.nx * canvas.width;
      const sy = state.pointerArena.ny * canvas.height;
      const sr = state.brushRadius * HALF_SPAN;
      ctx.save();
      ctx.strokeStyle = gesture?.kind === "brush" ? "rgba(192, 57, 43, 0.85)" : "rgba(15, 95, 140, 0.45)";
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
    draw(histCov, "#197a56");
  }

  function updateTelemetryUI() {
    const tel = swarm.getTelemetry();
    const cov = tel.formationCoveragePct;
    const covRound = Math.round(cov);

    elStatusText.textContent = `${tel.aliveAgents} agents \u00b7 ${covRound}% formed`;
    elStatusPct.textContent = `${covRound}%`;
    elQuietCov.textContent = `${covRound}% formed`;
    elQuietCov.title = `Coverage ${cov.toFixed(1)}% · In-DNA ${tel.inFormationPct.toFixed(0)}% · Consensus err ${tel.consensusError.toFixed(3)} · Settled ${tel.quiescentPct.toFixed(0)}%`;

    const kb = Math.round(swarm.dna.payloadBytes / 1024);
    elConsensusStat.textContent = `${kb} KB DNA \u00b7 err ${tel.consensusError.toFixed(3)}`;

    if (cov >= 85 && tel.meanWound < 0.45) {
      elStatusBanner.className = "status-pill state-settled";
    } else if (tel.meanWound > 0.85 || cov < 65) {
      elStatusBanner.className = "status-pill state-disrupted";
    } else {
      elStatusBanner.className = "status-pill state-forming";
    }

    const woundNorm = Math.min(100, tel.meanWound * 65);
    histCov.push(cov);
    histWound.push(woundNorm);
    reportActivity(woundNorm);
    if (histCov.length > MAX_HIST) {
      histCov.shift();
      histWound.shift();
    }
    renderSparkline();
  }

  // ---------------------------------------------------------------------------
  // Canvas tools and split divider
  // ---------------------------------------------------------------------------
  function updateSplitUI() {
    if (state.viewMode === "split") {
      splitHandle.classList.add("visible");
      splitHandle.style.left = `${state.splitRatio * 100}%`;
    } else {
      splitHandle.classList.remove("visible");
    }
  }

  canvasFrame.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || gesture) return;
    const kind = splitKnob.contains(e.target) ? "split" : state.handTool ? "move" : "brush";
    const capture = kind === "split" ? splitKnob : canvasFrame;
    gesture = { id: e.pointerId, kind, capture };
    capture.setPointerCapture(e.pointerId);
    const pos = clientToArena(e.clientX, e.clientY);
    state.pointerArena = pos;
    if (kind === "split") return;
    cancelAutoShowcase();
    if (kind === "move") canvasFrame.classList.add("moving-formation");
    else {
      swarm.blastCircle(pos.ax, pos.ay, state.brushRadius);
      updateTelemetryUI();
    }
  });

  function trackPointer(e) {
    if (gesture && e.pointerId !== gesture.id) return;
    const pos = clientToArena(e.clientX, e.clientY);
    if (gesture?.kind === "move") {
      state.offsetX += (pos.nx - state.pointerArena.nx) * canvas.width / HALF_SPAN;
      state.offsetY += (pos.ny - state.pointerArena.ny) * canvas.height / HALF_SPAN;
      updateViewport();
    } else if (gesture?.kind === "split") {
      state.splitRatio = Math.max(0.08, Math.min(0.92, pos.nx));
      updateSplitUI();
    } else if (gesture?.kind === "brush") {
      swarm.blastCircle(pos.ax, pos.ay, state.brushRadius);
    }
    state.pointerArena = pos;
  }
  canvasFrame.addEventListener("pointermove", trackPointer);

  function finishGesture(e) {
    if (!gesture || (e?.pointerId !== undefined && e.pointerId !== gesture.id)) return;
    if (e?.type === "pointerup" && gesture.kind === "move") trackPointer(e);
    const { capture, id } = gesture;
    gesture = null;
    state.pointerArena = null;
    canvasFrame.classList.remove("moving-formation");
    if (capture.hasPointerCapture(id)) capture.releasePointerCapture(id);
  }
  canvasFrame.addEventListener("pointerup", finishGesture);
  canvasFrame.addEventListener("pointercancel", finishGesture);
  canvasFrame.addEventListener("lostpointercapture", finishGesture);
  window.addEventListener("blur", finishGesture);

  canvasFrame.addEventListener("pointerleave", () => {
    if (!gesture) state.pointerArena = null;
  });

  const brushTitle = canvasFrame.title;
  btnHand?.addEventListener("click", () => {
    finishGesture();
    state.handTool = !state.handTool;
    btnHand.setAttribute("aria-pressed", String(state.handTool));
    btnHand.classList.toggle("active", state.handTool);
    canvasFrame.classList.toggle("hand-tool", state.handTool);
    canvasFrame.title = state.handTool ? "Drag to move the formation" : brushTitle;
    if (sharedSurface) canvasFrame.toggleAttribute("data-no-bg-input", state.handTool);
  });

  btnHand?.addEventListener("keydown", (e) => {
    if (!state.handTool || e.altKey || e.ctrlKey || e.metaKey) return;
    const step = 8 / HALF_SPAN;
    switch (e.key) {
      case "ArrowLeft": state.offsetX -= step; break;
      case "ArrowRight": state.offsetX += step; break;
      case "ArrowUp": state.offsetY -= step; break;
      case "ArrowDown": state.offsetY += step; break;
      default: return;
    }
    e.preventDefault();
    updateViewport();
  });

  // ---------------------------------------------------------------------------
  // Auto 80%-Loss Self-Assembly Showcase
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

    setViewMode("split");
    state.splitRatio = 0.5;
    updateSplitUI();

    if (swarm.getTelemetry().aliveAgents < 200) {
      swarm.replenishSwarm();
    }

    state.showcaseTimer = setTimeout(() => {
      if (!state.autoShowcaseActive) return;
      swarm.wipeFraction(0.8);
      updateTelemetryUI();

      state.showcaseTimer = setTimeout(() => {
        if (!state.autoShowcaseActive) return;
        swarm.replenishSwarm();
        updateTelemetryUI();

        state.showcaseTimer = setTimeout(() => {
          if (!state.autoShowcaseActive) return;
          setViewMode("swarm");
          cancelAutoShowcase();
        }, 3200);
      }, 3000);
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
    swarm.step({ senseRadius: state.senseRadius, sensorNoise: state.sensorNoise });
    updateTelemetryUI();
    renderMainCanvas();
  });

  btnWipe80.addEventListener("click", () => {
    cancelAutoShowcase();
    swarm.wipeFraction(0.8);
    updateTelemetryUI();
  });

  btnWipe50.addEventListener("click", () => {
    cancelAutoShowcase();
    swarm.wipeFraction(0.5);
    updateTelemetryUI();
  });

  btnScatter.addEventListener("click", () => {
    cancelAutoShowcase();
    swarm.scatter();
    updateTelemetryUI();
  });

  btnRecruit.addEventListener("click", () => {
    cancelAutoShowcase();
    swarm.replenishSwarm();
    updateTelemetryUI();
  });

  function reseedSwarm() {
    state.offsetX = state.offsetY = 0;
    swarm.reseed();
    histCov.length = 0;
    histWound.length = 0;
    updateTelemetryUI();
  }

  btnReseed.addEventListener("click", () => {
    cancelAutoShowcase();
    reseedSwarm();
  });

  document.querySelectorAll("#formation-pills button").forEach((btn) => {
    btn.addEventListener("click", () => {
      cancelAutoShowcase();
      state.formation = btn.dataset.formation;
      document.querySelectorAll("#formation-pills button").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      swarm.setFormation(state.formation);
      bakeDnaGuide();
      updateTelemetryUI();
    });
  });

  elSliderBrush.addEventListener("input", () => {
    state.brushRadius = Number(elSliderBrush.value);
    elValBrush.textContent = state.brushRadius.toFixed(2);
  });

  elSliderSense.addEventListener("input", () => {
    state.senseRadius = Number(elSliderSense.value);
    elValSense.textContent = state.senseRadius.toFixed(2);
    swarm.setSenseRadius(state.senseRadius);
  });

  elSliderSpeed.addEventListener("input", () => {
    state.stepsPerFrame = Number(elSliderSpeed.value);
    elValSpeed.textContent = `${state.stepsPerFrame}\u00d7`;
  });

  elSliderNoise.addEventListener("input", () => {
    state.sensorNoise = Number(elSliderNoise.value);
    elValNoise.textContent = state.sensorNoise.toFixed(3);
    swarm.setSensorNoise(state.sensorNoise);
  });

  btnEdges.addEventListener("click", () => {
    state.showEdges = !state.showEdges;
    btnEdges.classList.toggle("active", state.showEdges);
  });

  btnExportPng.addEventListener("click", () => {
    const url = demoPng(canvas, renderMainCanvas);
    const a = document.createElement("a");
    a.href = url;
    a.download = `vita_swarm_${state.formation}.png`;
    a.click();
  });

  btnResetPhysics.addEventListener("click", () => {
    cancelAutoShowcase();
    state.senseRadius = 0.28;
    state.stepsPerFrame = 2;
    state.sensorNoise = 0.002;
    state.showEdges = true;
    elSliderSense.value = "0.28";
    elValSense.textContent = "0.28";
    elSliderSpeed.value = "2";
    elValSpeed.textContent = "2\u00d7";
    elSliderNoise.value = "0.002";
    elValNoise.textContent = "0.002";
    btnEdges.classList.add("active");
    swarm.setSenseRadius(state.senseRadius);
    swarm.setSensorNoise(state.sensorNoise);
    reseedSwarm();
  });

  // ---------------------------------------------------------------------------
  // Main Animation Loop
  // ---------------------------------------------------------------------------
  function loop() {
    if (state.running) {
      for (let s = 0; s < state.stepsPerFrame; s++) {
        swarm.step({
          senseRadius: state.senseRadius,
          sensorNoise: state.sensorNoise,
        });
      }
      updateTelemetryUI();
    }
    renderMainCanvas();
    requestAnimationFrame(loop);
  }

  syncPlayIcons();
  bakeDnaGuide();
  updateSplitUI();
  updateTelemetryUI();
  requestAnimationFrame(loop);
})();
