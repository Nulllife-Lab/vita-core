/**
 * VITA Wound-Triggered Maze Re-Planner — Ultra-Minimalist Distill Controller
 */
(function () {
  "use strict";

  const { mountTopbar, sharedSurface, clearDemoCanvas, demoPng, reportActivity } = window.VitaDemosRegistry;
  const { WoundMazeEngine, V_INF } = window.VitaMazeEngine;

  mountTopbar({ activeDemoId: "wound_replanner_lab", basePath: "../" });

  // ---------------------------------------------------------------------------
  // DOM References
  // ---------------------------------------------------------------------------
  const canvas = document.getElementById("maze-canvas");
  const ctx = canvas.getContext("2d");
  const canvasFrame = document.getElementById("canvas-frame");
  const splitHandle = document.getElementById("split-handle");
  const splitKnob = document.getElementById("split-knob");
  const sparkCanvas = document.getElementById("sparkline-canvas");
  const sparkCtx = sparkCanvas.getContext("2d");

  const btnPlayPause = document.getElementById("btn-play-pause");
  const iconPause = document.getElementById("icon-pause");
  const iconPlay = document.getElementById("icon-play");
  const btnStepOnce = document.getElementById("btn-step-once");
  const btnAutoShowcase = document.getElementById("btn-auto-showcase");
  const elSparseStat = document.getElementById("sparse-stat");

  const elStatusPill = document.getElementById("status-pill");
  const elStatusText = document.getElementById("status-text");
  const elStatusMeta = document.getElementById("status-meta");

  const btnDropBlockade = document.getElementById("btn-drop-blockade");
  const btnNewMaze = document.getElementById("btn-new-maze");
  const btnResetAgent = document.getElementById("btn-reset-agent");
  const btnClearBlocks = document.getElementById("btn-clear-blocks");

  const elDrawerSummaryStat = document.getElementById("drawer-summary-stat");
  const elSliderSpeed = document.getElementById("slider-speed");
  const elValSpeed = document.getElementById("val-speed");
  const elSliderBraiding = document.getElementById("slider-braiding");
  const elValBraiding = document.getElementById("val-braiding");
  const btnSparse = document.getElementById("btn-sparse");
  const btnExportPng = document.getElementById("btn-export-png");
  const btnResetAll = document.getElementById("btn-reset-all");

  // ---------------------------------------------------------------------------
  // Engine & Application State
  // ---------------------------------------------------------------------------
  const state = {
    running: true,
    viewMode: "maze", // "maze" | "split" | "wound" | "value"
    splitRatio: 0.5,
    speed: 2,
    braiding: 0.30,
    sparseMode: true,
    size: 31,
    draggingSplit: false,
    painting: false,
    paintMakeWall: true,
    lastCell: null,
    hoverCell: null,
    autoShowcase: false,
    showcaseTicks: 0,
    showcaseDrops: 0,
    waveTickAccum: 0,
    agentMoveAccum: 0,
    sparkTick: 0,
  };

  const engine = new WoundMazeEngine({
    size: state.size,
    braiding: state.braiding,
    sparseMode: state.sparseMode,
    seed: 2026,
  });

  const MAX_HIST = 140;
  const histSparse = [];
  const histWound = [];

  // ---------------------------------------------------------------------------
  // UI Sync Helpers
  // ---------------------------------------------------------------------------
  function syncPlayIcons() {
    iconPause.style.display = state.running ? "block" : "none";
    iconPlay.style.display = state.running ? "none" : "block";
  }

  function updateSplitUI() {
    if (state.viewMode === "split") {
      splitHandle.classList.add("visible");
      splitHandle.style.left = `${state.splitRatio * 100}%`;
    } else {
      splitHandle.classList.remove("visible");
    }
  }

  function setViewMode(mode) {
    state.viewMode = mode;
    document.querySelectorAll("#view-mode-tabs button").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === mode);
    });
    updateSplitUI();
  }

  function cancelAutoShowcase() {
    state.autoShowcase = false;
    state.showcaseTicks = 0;
    state.showcaseDrops = 0;
    btnAutoShowcase.classList.remove("active");
  }

  function syncSizePills() {
    document.querySelectorAll("#size-pills button").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.size) === state.size);
    });
  }

  // ---------------------------------------------------------------------------
  // Crisp Vector Canvas Renderer (All 4 View Modes + Split X-Ray)
  // ---------------------------------------------------------------------------
  function valueToColor(t) {
    const u = Math.max(0, Math.min(1, t));
    let r, g, b;
    if (u < 0.35) {
      const f = u / 0.35;
      // Emerald #197a56 -> Academic Teal #0f5f8c
      r = 25 + (15 - 25) * f;
      g = 122 + (95 - 122) * f;
      b = 86 + (140 - 86) * f;
    } else if (u < 0.72) {
      const f = (u - 0.35) / 0.37;
      // Teal -> Serene Pale Slate #dbe6ee
      r = 15 + (219 - 15) * f;
      g = 95 + (230 - 95) * f;
      b = 140 + (238 - 140) * f;
    } else {
      const f = (u - 0.72) / 0.28;
      // Pale Slate -> Muted Editorial Terracotta #d68e7a
      r = 219 + (214 - 219) * f;
      g = 230 + (142 - 230) * f;
      b = 238 + (122 - 238) * f;
    }
    return `rgb(${Math.round(r)}, ${Math.round(g)}, ${Math.round(b)})`;
  }

  function drawScene(mode, transparent) {
    const H = engine.H;
    const W = engine.W;
    const cw = canvas.width;
    const ch = canvas.height;
    const cellW = cw / W;
    const cellH = ch / H;
    const maxV = Math.max(1, engine.maxFiniteV);

    clearDemoCanvas(ctx, "#ffffff", transparent);

    // 1. Cell Fills (Walls, Value Field, S2 Wound Bubbles, Last-Shock Footprint)
    for (let y = 0; y < H; y++) {
      const py = y * cellH;
      const rowOff = y * W;
      for (let x = 0; x < W; x++) {
        const px = x * cellW;
        const idx = rowOff + x;
        const wType = engine.wall[idx];
        const wVal = engine.wound[idx];
        const act = engine.active[idx];

        if (wType === 1) {
          ctx.fillStyle = mode === "wound" ? "#eaedf2" : "#181c22";
          ctx.fillRect(px, py, cellW + 0.4, cellH + 0.4);
          continue;
        }

        if (wType === 2) {
          // User-dropped shock wall (vermilion)
          ctx.fillStyle = "#c0392b";
          ctx.fillRect(px, py, cellW + 0.4, cellH + 0.4);
          if (cellW >= 9) {
            ctx.strokeStyle = "rgba(255, 255, 255, 0.32)";
            ctx.lineWidth = 1;
            ctx.strokeRect(px + 1.5, py + 1.5, cellW - 3, cellH - 3);
          }
          continue;
        }

        // Passable corridor cell
        if (mode === "value") {
          const v = engine.V[idx];
          if (v >= V_INF - 1) {
            ctx.fillStyle = "#f9e6e4";
          } else {
            ctx.fillStyle = valueToColor(v / maxV);
          }
          ctx.fillRect(px, py, cellW + 0.4, cellH + 0.4);
          if (act > 0 || wVal > 0.12) {
            const a = Math.min(0.65, Math.max(act > 0 ? 0.45 : 0, wVal * 0.35));
            ctx.fillStyle = act === 1
              ? `rgba(192, 57, 43, ${a})`
              : `rgba(255, 255, 255, ${a * 0.65})`;
            ctx.fillRect(px, py, cellW + 0.4, cellH + 0.4);
          }
          continue;
        }

        if (mode === "wound") {
          // Ghosted footprint of cells touched in the recent shock bubble
          const fade = engine.shockFade[idx];
          if (engine.shockTouched[idx] === 1 && fade > 0.02) {
            ctx.fillStyle = `rgba(15, 95, 140, ${(0.22 * fade).toFixed(3)})`;
            ctx.fillRect(px, py, cellW + 0.4, cellH + 0.4);
          }
          // Vivid cobalt -> vermilion System-2 active wound bubble
          const t = Math.min(1.0, Math.max(act > 0 ? 0.72 : 0, wVal * 0.78));
          if (t > 0.03) {
            let r, g, b;
            if (act === 1 || t > 0.62) {
              const f = Math.min(1, Math.max(0, (t - 0.45) / 0.55));
              r = Math.round(15 + (192 - 15) * f);
              g = Math.round(95 + (57 - 95) * f);
              b = Math.round(140 + (43 - 140) * f);
            } else {
              const f = t / 0.62;
              r = Math.round(212 + (15 - 212) * f);
              g = Math.round(232 + (95 - 232) * f);
              b = Math.round(246 + (140 - 246) * f);
            }
            ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
            ctx.fillRect(px, py, cellW + 0.4, cellH + 0.4);
          }
          continue;
        }

        // Standard "maze" view: pure crisp white paper + subtle cobalt/vermilion S2 repair glow
        const fade = engine.shockFade[idx];
        if (engine.shockTouched[idx] === 1 && fade > 0.03) {
          ctx.fillStyle = `rgba(15, 95, 140, ${(0.09 * fade).toFixed(3)})`;
          ctx.fillRect(px, py, cellW + 0.4, cellH + 0.4);
        }
        if (act > 0 || wVal > 0.05) {
          const alpha = Math.min(0.68, Math.max(act > 0 ? 0.5 : 0, wVal * 0.42));
          ctx.fillStyle = act === 1 || wVal > 1.2
            ? `rgba(192, 57, 43, ${alpha.toFixed(3)})`
            : `rgba(15, 95, 140, ${alpha.toFixed(3)})`;
          ctx.fillRect(px, py, cellW + 0.4, cellH + 0.4);
        }
      }
    }

    // 2. Optimal Shortest-Path Filament (Emerald #197a56)
    if (engine.pathValid && engine.path.length >= 2) {
      ctx.save();
      ctx.beginPath();
      for (let i = 0; i < engine.path.length; i++) {
        const [py, px] = engine.path[i];
        const cx = (px + 0.5) * cellW;
        const cy = (py + 0.5) * cellH;
        if (i === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
      }
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      if (mode === "value") {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = Math.max(2.6, cellW * 0.28);
        ctx.stroke();
        ctx.strokeStyle = "#181c22";
        ctx.lineWidth = Math.max(1.4, cellW * 0.14);
        ctx.stroke();
      } else if (mode === "wound") {
        ctx.strokeStyle = "rgba(25, 122, 86, 0.48)";
        ctx.lineWidth = Math.max(1.8, cellW * 0.18);
        ctx.stroke();
      } else {
        ctx.strokeStyle = "#197a56";
        ctx.lineWidth = Math.max(2.2, cellW * 0.24);
        ctx.stroke();
      }
      ctx.restore();
    }

    // 3. Start & Goal Minimal Markers
    const startCx = (engine.startX + 0.5) * cellW;
    const startCy = (engine.startY + 0.5) * cellH;
    const goalCx = (engine.goalX + 0.5) * cellW;
    const goalCy = (engine.goalY + 0.5) * cellH;

    ctx.save();
    // Start: subtle architectural ring
    ctx.strokeStyle = mode === "value" ? "#ffffff" : "#5c6470";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(startCx, startCy, Math.max(2.6, cellW * 0.24), 0, Math.PI * 2);
    ctx.stroke();

    // Goal: crisp emerald target marker
    const gRad = Math.max(3.5, cellW * 0.30);
    ctx.fillStyle = mode === "value" ? "#ffffff" : "#197a56";
    ctx.beginPath();
    ctx.arc(goalCx, goalCy, gRad, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = mode === "value" ? "#197a56" : "#ffffff";
    ctx.beginPath();
    ctx.arc(goalCx, goalCy, gRad * 0.42, 0, Math.PI * 2);
    ctx.fill();

    // 4. Live Walking Agent Dot (#0f5f8c with crisp white halo)
    const p = Math.max(0, Math.min(1, engine.agentProgress));
    const ax = (engine.prevAgentX + (engine.agentX - engine.prevAgentX) * p + 0.5) * cellW;
    const ay = (engine.prevAgentY + (engine.agentY - engine.prevAgentY) * p + 0.5) * cellH;
    const aRad = Math.max(3.8, cellW * 0.34);

    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(ax, ay, aRad + 1.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = engine.pathValid ? "#0f5f8c" : "#c0392b";
    ctx.beginPath();
    ctx.arc(ax, ay, aRad, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  function renderMainCanvas(transparent = sharedSurface) {
    if (state.viewMode === "split") {
      const splitX = Math.round(canvas.width * state.splitRatio);

      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, splitX, canvas.height);
      ctx.clip();
      drawScene("maze", transparent);
      ctx.restore();

      ctx.save();
      ctx.beginPath();
      ctx.rect(splitX, 0, canvas.width - splitX, canvas.height);
      ctx.clip();
      drawScene("wound", transparent);
      ctx.restore();
    } else {
      drawScene(state.viewMode, transparent);
    }

    // Subtle editable cell hover outline
    if (state.hoverCell && !state.draggingSplit) {
      const { y, x } = state.hoverCell;
      if (engine.canEditCell(y, x)) {
        const cellW = canvas.width / engine.W;
        const cellH = canvas.height / engine.H;
        const isWall = engine.wall[y * engine.W + x] !== 0;
        ctx.save();
        ctx.strokeStyle = isWall ? "rgba(15, 95, 140, 0.72)" : "rgba(192, 57, 43, 0.72)";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x * cellW + 0.8, y * cellH + 0.8, cellW - 1.6, cellH - 1.6);
        ctx.restore();
      }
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

    draw(histWound, "rgba(192, 57, 43, 0.65)");
    draw(histSparse, "#197a56");
  }

  function updateTelemetryUI(pushSpark = false) {
    const tel = engine.getTelemetry();
    const savedPct = tel.sparseSavedPct;

    elSparseStat.textContent = `${savedPct.toFixed(0)}% sparse`;
    elSparseStat.title = `Shock updated ${tel.lastShockCellsUpdated} / ${tel.totalPassableCells} passable cells (${savedPct.toFixed(1)}% saved)`;

    if (!tel.pathValid && !tel.repairing) {
      elStatusPill.className = "status-pill state-blocked";
      elStatusText.textContent = `Blocked · ${savedPct.toFixed(0)}% saved`;
      elStatusMeta.textContent = "∞";
    } else if (tel.repairing) {
      elStatusPill.className = "status-pill state-repairing";
      elStatusText.textContent = `S2 healing · ${tel.lastShockCellsUpdated} cells`;
      elStatusMeta.textContent = "S2";
    } else {
      elStatusPill.className = "status-pill state-optimal";
      elStatusText.textContent = `${savedPct.toFixed(0)}% saved · ${tel.pathLength} hops`;
      elStatusMeta.textContent = engine.sparseMode ? "S1" : "Dense";
    }

    elDrawerSummaryStat.textContent = `${tel.lastShockCellsUpdated} / ${tel.totalPassableCells} cells`;

    if (pushSpark) {
      const bubblePct = Math.min(100, (100 * tel.activeCount) / Math.max(1, tel.totalPassableCells) * 6 +
        (tel.repairing ? 12 : Math.min(40, (tel.totalWound / Math.max(1, tel.totalPassableCells * 0.25)) * 100)));
      histSparse.push(savedPct);
      histWound.push(bubblePct);
      reportActivity(bubblePct);
      if (histSparse.length > MAX_HIST) {
        histSparse.shift();
        histWound.shift();
      }
      renderSparkline();
    }
  }

  // ---------------------------------------------------------------------------
  // Pointer Interaction (Click / Drag Walls & Split Handle)
  // ---------------------------------------------------------------------------
  function clientToCell(clientX, clientY) {
    const rect = canvasFrame.getBoundingClientRect();
    const nx = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));
    return {
      nx,
      ny,
      x: Math.min(engine.W - 1, Math.floor(nx * engine.W)),
      y: Math.min(engine.H - 1, Math.floor(ny * engine.H)),
    };
  }

  function applyPaintLine(y0, x0, y1, x1, makeWall) {
    const steps = Math.max(1, Math.max(Math.abs(y1 - y0), Math.abs(x1 - x0)));
    let changed = false;
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      const y = Math.round(y0 + (y1 - y0) * t);
      const x = Math.round(x0 + (x1 - x0) * t);
      if (engine.setWall(y, x, makeWall)) changed = true;
    }
    if (changed) updateTelemetryUI(true);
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
    state.hoverCell = pos;
    state.lastCell = pos;
    if (!engine.canEditCell(pos.y, pos.x)) return;

    state.painting = true;
    state.paintMakeWall = engine.wall[pos.y * engine.W + pos.x] === 0;
    canvasFrame.setPointerCapture(e.pointerId);
    engine.setWall(pos.y, pos.x, state.paintMakeWall);
    updateTelemetryUI(true);
  });

  canvasFrame.addEventListener("pointermove", (e) => {
    const pos = clientToCell(e.clientX, e.clientY);
    state.hoverCell = pos;
    if (state.draggingSplit) {
      state.splitRatio = Math.max(0.08, Math.min(0.92, pos.nx));
      updateSplitUI();
      return;
    }
    if (state.painting && state.lastCell) {
      applyPaintLine(state.lastCell.y, state.lastCell.x, pos.y, pos.x, state.paintMakeWall);
      state.lastCell = pos;
    }
  });

  window.addEventListener("pointerup", () => {
    state.painting = false;
    state.draggingSplit = false;
    state.lastCell = null;
  });

  canvasFrame.addEventListener("pointerleave", () => {
    state.hoverCell = null;
  });

  // ---------------------------------------------------------------------------
  // Control Wiring
  // ---------------------------------------------------------------------------
  document.querySelectorAll("#view-mode-tabs button").forEach((btn) => {
    btn.addEventListener("click", () => {
      cancelAutoShowcase();
      setViewMode(btn.dataset.view);
    });
  });

  btnPlayPause.addEventListener("click", () => {
    state.running = !state.running;
    if (!state.running) cancelAutoShowcase();
    syncPlayIcons();
  });

  btnStepOnce.addEventListener("click", () => {
    cancelAutoShowcase();
    state.running = false;
    syncPlayIcons();
    const advanceAgent = !engine.isRepairing();
    engine.step({ advanceAgent });
    if (advanceAgent) engine.agentProgress = 1.0;
    updateTelemetryUI(true);
    renderMainCanvas();
  });

  btnAutoShowcase.addEventListener("click", () => {
    if (state.autoShowcase) {
      cancelAutoShowcase();
      return;
    }
    state.autoShowcase = true;
    state.showcaseTicks = 0;
    state.showcaseDrops = 0;
    state.running = true;
    state.sparseMode = true;
    engine.setSparseMode(true);
    btnSparse.classList.add("active");
    syncPlayIcons();
    btnAutoShowcase.classList.add("active");

    engine.clearUserWalls();
    engine.solveToConvergence();
    engine.resetAgent();
    setViewMode("split");
    state.splitRatio = 0.5;
    updateSplitUI();
    // Drop first blockade quickly so user sees instant S2 repair!
    engine.dropBlockadeAhead(4);
    state.showcaseDrops = 1;
    updateTelemetryUI(true);
  });

  btnDropBlockade.addEventListener("click", () => {
    cancelAutoShowcase();
    const dropped = engine.dropBlockadeAhead(4);
    if (!dropped) {
      // If path is already completely sealed, clear blocks & drop fresh
      engine.clearUserWalls();
      engine.solveToConvergence();
      engine.dropBlockadeAhead(4);
    }
    state.running = true;
    syncPlayIcons();
    updateTelemetryUI(true);
  });

  btnNewMaze.addEventListener("click", () => {
    cancelAutoShowcase();
    engine.generateMaze(null);
    histSparse.length = 0;
    histWound.length = 0;
    updateTelemetryUI(true);
  });

  btnResetAgent.addEventListener("click", () => {
    cancelAutoShowcase();
    engine.resetAgent();
    updateTelemetryUI(false);
  });

  btnClearBlocks.addEventListener("click", () => {
    cancelAutoShowcase();
    engine.clearUserWalls();
    updateTelemetryUI(true);
  });

  document.querySelectorAll("#size-pills button").forEach((btn) => {
    btn.addEventListener("click", () => {
      const nextSize = Number(btn.dataset.size);
      if (nextSize === state.size) return;
      cancelAutoShowcase();
      state.size = nextSize;
      syncSizePills();
      engine.setSize(nextSize, engine.seed);
      histSparse.length = 0;
      histWound.length = 0;
      updateTelemetryUI(true);
    });
  });

  elSliderSpeed.addEventListener("input", () => {
    state.speed = Number(elSliderSpeed.value);
    elValSpeed.textContent = `${state.speed}×`;
  });

  elSliderBraiding.addEventListener("input", () => {
    state.braiding = Number(elSliderBraiding.value);
    elValBraiding.textContent = state.braiding.toFixed(2);
  });

  elSliderBraiding.addEventListener("change", () => {
    state.braiding = Number(elSliderBraiding.value);
    elValBraiding.textContent = state.braiding.toFixed(2);
    engine.setBraiding(state.braiding);
    engine.generateMaze(engine.seed);
    updateTelemetryUI(true);
  });

  btnSparse.addEventListener("click", () => {
    state.sparseMode = !state.sparseMode;
    engine.setSparseMode(state.sparseMode);
    btnSparse.classList.toggle("active", state.sparseMode);
    if (!state.sparseMode) {
      engine.recomputeFullDense(true);
    } else {
      engine.lastShockCellsUpdated = 0;
      engine.lastStepEvaluatedCells = 0;
      engine.sparseSavedPct = 100.0;
      engine.shockSparseSavedPct = 100.0;
    }
    updateTelemetryUI(true);
  });

  btnExportPng.addEventListener("click", () => {
    const url = demoPng(canvas, renderMainCanvas);
    const a = document.createElement("a");
    a.href = url;
    a.download = `vita_wound_replanner_${state.size}x${state.size}.png`;
    a.click();
  });

  btnResetAll.addEventListener("click", () => {
    cancelAutoShowcase();
    state.speed = 2;
    state.braiding = 0.30;
    state.sparseMode = true;
    state.size = 31;
    elSliderSpeed.value = "2";
    elValSpeed.textContent = "2×";
    elSliderBraiding.value = "0.30";
    elValBraiding.textContent = "0.30";
    btnSparse.classList.add("active");
    syncSizePills();
    engine.setBraiding(state.braiding);
    engine.setSparseMode(true);
    engine.setSize(31, 2026);
    setViewMode("maze");
    state.running = true;
    syncPlayIcons();
    histSparse.length = 0;
    histWound.length = 0;
    updateTelemetryUI(true);
  });

  // ---------------------------------------------------------------------------
  // Main 60 FPS Loop
  // ---------------------------------------------------------------------------
  function loop() {
    if (state.running) {
      // Advance System-2 repair waves (visible crisp local wave propagation)
      state.waveTickAccum += state.speed * 0.55;
      while (state.waveTickAccum >= 1.0) {
        state.waveTickAccum -= 1.0;
        engine.step({ advanceAgent: false });
      }

      // Smoothly walk live agent along optimal emerald filament
      const stepRate = 0.055 + state.speed * 0.035;
      engine.agentProgress = Math.min(1.0, engine.agentProgress + stepRate);
      if (engine.agentProgress >= 1.0) {
        state.agentMoveAccum += stepRate;
        if (state.agentMoveAccum >= 0.12) {
          state.agentMoveAccum = 0;
          engine.stepAgent();
        }
      }

      // Auto-Blockade Showcase: drops live surgical blockades ahead on path
      if (state.autoShowcase) {
        state.showcaseTicks++;
        if (state.showcaseTicks >= 135) {
          state.showcaseTicks = 0;
          if (state.showcaseDrops >= 5 || !engine.pathValid) {
            engine.clearUserWalls();
            engine.solveToConvergence();
            state.showcaseDrops = 0;
          } else {
            const dropped = engine.dropBlockadeAhead(4);
            if (dropped) state.showcaseDrops++;
          }
        }
      }

      state.sparkTick++;
      updateTelemetryUI(state.sparkTick % 3 === 0);
    }

    renderMainCanvas();
    requestAnimationFrame(loop);
  }

  // Boot
  syncPlayIcons();
  syncSizePills();
  updateSplitUI();
  updateTelemetryUI(true);
  requestAnimationFrame(loop);
})();
