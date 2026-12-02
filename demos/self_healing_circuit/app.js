/**
 * VITA Self-Healing Circuits (W1.5) — Interactive Distill Schematic Controller
 */
(function () {
  "use strict";

  const { mountTopbar, clearDemoCanvas, reportActivity } = window.VitaDemosRegistry;
  const {
    CELL_TYPES,
    DIR_N,
    DIR_S,
    DIR_W,
    DIR_E,
    SelfHealingCircuitEngine,
    compilePreset,
    compileCustomTruthTable,
  } = window.VitaCircuitEngine;

  mountTopbar({ activeDemoId: "self_healing_circuit", basePath: "../" });

  // ---------------------------------------------------------------------------
  // DOM References
  // ---------------------------------------------------------------------------
  const canvas = document.getElementById("circuit-canvas");
  const ctx = canvas.getContext("2d");
  const canvasFrame = document.getElementById("canvas-frame");
  const splitHandle = document.getElementById("split-handle");
  const splitKnob = document.getElementById("split-knob");
  const sparkCanvas = document.getElementById("sparkline-canvas");
  const sparkCtx = sparkCanvas.getContext("2d");

  const elQuietAcc = document.getElementById("quiet-acc-label");
  const elAccBanner = document.getElementById("accuracy-banner");
  const elAccStatus = document.getElementById("accuracy-status-text");
  const elAccPct = document.getElementById("accuracy-pct-text");
  const elCompileMs = document.getElementById("m-compile-ms");

  const btnPlayPause = document.getElementById("btn-play-pause");
  const iconPause = document.getElementById("icon-pause");
  const iconPlay = document.getElementById("icon-play");
  const btnStepOnce = document.getElementById("btn-step-once");
  const btnAutoShowcase = document.getElementById("btn-auto-showcase");

  const btnIn = [
    document.getElementById("btn-in-0"),
    document.getElementById("btn-in-1"),
    document.getElementById("btn-in-2"),
    document.getElementById("btn-in-3"),
  ];
  const elInLabel = [
    document.getElementById("in-label-0"),
    document.getElementById("in-label-1"),
    document.getElementById("in-label-2"),
    document.getElementById("in-label-3"),
  ];
  const elInBit = [
    document.getElementById("in-bit-0"),
    document.getElementById("in-bit-1"),
    document.getElementById("in-bit-2"),
    document.getElementById("in-bit-3"),
  ];
  const elOscBadge = document.getElementById("osc-badge");

  const elOutLed = [
    document.getElementById("out-led-0"),
    document.getElementById("out-led-1"),
  ];
  const elOutLabel = [
    document.getElementById("out-label-0"),
    document.getElementById("out-label-1"),
  ];
  const elOutVal = [
    document.getElementById("out-val-0"),
    document.getElementById("out-val-1"),
  ];

  const btnLazarus = document.getElementById("btn-lazarus");
  const btnWipe50 = document.getElementById("btn-wipe-50");
  const btnSlash = document.getElementById("btn-slash");
  const btnCosmicStorm = document.getElementById("btn-cosmic-storm");
  const btnSeedFresh = document.getElementById("btn-seed-fresh");

  const elSliderBrush = document.getElementById("slider-brush");
  const elValBrush = document.getElementById("val-brush");
  const elSliderFireRate = document.getElementById("slider-fire-rate");
  const elValFireRate = document.getElementById("val-fire-rate");
  const elSliderSpeed = document.getElementById("slider-speed");
  const elValSpeed = document.getElementById("val-speed");

  const btnH10 = document.getElementById("btn-h10");
  const btnSparse = document.getElementById("btn-sparse");
  const btnResetPhysics = document.getElementById("btn-reset-physics");

  const ttRows = [
    document.getElementById("tt-row-0"),
    document.getElementById("tt-row-1"),
    document.getElementById("tt-row-2"),
    document.getElementById("tt-row-3"),
  ];
  const ttBits = [
    document.getElementById("tt-bit-0"),
    document.getElementById("tt-bit-1"),
    document.getElementById("tt-bit-2"),
    document.getElementById("tt-bit-3"),
  ];

  // ---------------------------------------------------------------------------
  // State
  // ---------------------------------------------------------------------------
  const SPEED_HZ = [0, 6, 12, 20, 30, 45, 60];
  let dna = null;
  let engine = null;
  let lastVerify = null;

  const state = {
    running: true,
    viewMode: "circuit", // "circuit" | "split" | "wound" | "uv"
    activePreset: "half_adder",
    isCustomMode: false,
    customBits: [0, 1, 1, 0], // XOR default when first clicking custom table
    splitRatio: 0.5,
    brushRadius: 1.5,
    fireRate: 0.6,
    speedLevel: 2,
    h10Brake: true,
    sparseMode: true,
    cosmicStorm: false,
    slicing: false,
    draggingSplit: false,
    lastPointerCell: null,
    lastSliceCell: null,
    showcaseTimer: null,
    autoShowcaseActive: false,
  };

  const MAX_HIST = 140;
  const histAlive = [];
  const histAcc = [];
  const histWound = [];

  let lastFrameTs = performance.now();
  let stepAccumulator = 0;
  let verifyTick = 0;

  function syncPlayIcons() {
    iconPause.style.display = state.running ? "block" : "none";
    iconPlay.style.display = state.running ? "none" : "block";
  }

  // ---------------------------------------------------------------------------
  // Circuit Loading & Custom Truth-Table Synthesis
  // ---------------------------------------------------------------------------
  function loadDNA(nextDna, mode = "healthy") {
    dna = nextDna;
    const prevInputs = engine ? engine.inputs.slice() : [1, 0, 1, 0];
    engine = new SelfHealingCircuitEngine(dna, { margin: 3 });
    engine.setInputs(prevInputs);

    if (mode === "seed") {
      engine.seedSingleCell();
    } else {
      engine.initializeHealthy();
    }

    histAlive.length = 0;
    histAcc.length = 0;
    histWound.length = 0;

    elCompileMs.textContent = `${dna.compileMs.toFixed(1)} ms \u00b7 ${dna.nGates}g`;
    syncIOControls();
    syncTruthTableUI();
    runLiveVerification(true);
    updateTelemetryUI();
  }

  function selectPreset(presetId, mode = "healthy") {
    cancelAutoShowcase();
    state.activePreset = presetId;
    state.isCustomMode = false;

    document.querySelectorAll("#preset-pills button").forEach((b) => {
      b.classList.toggle("active", b.dataset.preset === presetId);
    });

    const nextDna = compilePreset(presetId);
    loadDNA(nextDna, mode);
  }

  function applyCustomTruthTable(mode = "healthy") {
    cancelAutoShowcase();
    state.isCustomMode = true;

    document.querySelectorAll("#preset-pills button").forEach((b) => {
      b.classList.remove("active");
    });

    const nextDna = compileCustomTruthTable(state.customBits);
    loadDNA(nextDna, mode);
  }

  // ---------------------------------------------------------------------------
  // Input Toggle Pills, Output LEDs, & Truth-Table Row Sync
  // ---------------------------------------------------------------------------
  function syncIOControls() {
    if (!dna || !engine) return;
    const nIn = dna.nInputs;
    for (let i = 0; i < 4; i++) {
      const show = !dna.isOscillator && i < nIn;
      btnIn[i].style.display = show ? "inline-flex" : "none";
      if (show) {
        elInLabel[i].textContent = dna.inputLabels[i] || String.fromCharCode(65 + i);
        const bit = engine.inputs[i] ? 1 : 0;
        elInBit[i].textContent = String(bit);
        btnIn[i].classList.toggle("is-high", bit === 1);
      }
    }
    elOscBadge.style.display = dna.isOscillator ? "inline-flex" : "none";

    const outs = engine.readOutputs();
    for (let oi = 0; oi < 2; oi++) {
      const show = oi < dna.nOutputs;
      elOutLed[oi].style.display = show ? "inline-flex" : "none";
      if (show) {
        elOutLabel[oi].textContent = dna.outputLabels[oi] || `O${oi}`;
        const val = outs[oi];
        elOutLed[oi].classList.toggle("is-high", val === 1);
        elOutLed[oi].classList.toggle("is-dead", val === null);
        elOutVal[oi].textContent = val === null ? "\u2014" : String(val);
      }
    }
  }

  function syncTruthTableUI() {
    const activeRowIdx = engine ? ((engine.inputs[0] ? 2 : 0) | (engine.inputs[1] ? 1 : 0)) : -1;
    for (let i = 0; i < 4; i++) {
      const bit = state.customBits[i];
      ttBits[i].textContent = String(bit);
      ttRows[i].classList.toggle("is-one", bit === 1);
      ttRows[i].classList.toggle("is-custom-active", state.isCustomMode);
      ttRows[i].classList.toggle("is-live-row", state.isCustomMode && i === activeRowIdx);
    }
  }

  // ---------------------------------------------------------------------------
  // Live Zero-Peeking Truth-Table Verification
  // ---------------------------------------------------------------------------
  function runLiveVerification(force = false) {
    if (!engine) return;
    if (!force && verifyTick++ % 2 !== 0) return;

    const v = engine.verifyTruthTable();
    lastVerify = v;

    const pctStr = `${v.accuracyPct.toFixed(0)}%`;
    elAccPct.textContent = pctStr;
    elQuietAcc.textContent = pctStr;

    const tel = engine.getTelemetry();
    const isExact = v.accuracyPct >= 99.9 && tel.alivePct >= 99.0;

    if (isExact) {
      elAccBanner.className = "accuracy-pill state-exact";
      elAccStatus.textContent = v.isOscillator
        ? `Oscillating \u00b7 ${v.correct}/${v.total}`
        : `${dna.name} \u00b7 ${v.correct}/${v.total}`;
    } else if (v.accuracyPct >= 50) {
      elAccBanner.className = "accuracy-pill state-partial";
      elAccStatus.textContent = `Healing\u2026 ${v.correct}/${v.total}`;
    } else {
      elAccBanner.className = "accuracy-pill state-healing";
      elAccStatus.textContent = `Healing\u2026 ${v.correct}/${v.total}`;
    }

    elQuietAcc.title = `Accuracy ${v.accuracyPct.toFixed(1)}% (${v.correct}/${v.total}) \u00b7 Sparse saved ${tel.sparseSavedPct.toFixed(0)}%`;
    syncIOControls();
    syncTruthTableUI();
  }

  // ---------------------------------------------------------------------------
  // Distill White-Paper Architectural Schematic Canvas Renderer
  // ---------------------------------------------------------------------------
  const PAD_PX = 16;

  function cellGeom() {
    const W = engine.gridW;
    const H = engine.gridH;
    const availW = canvas.width - PAD_PX * 2;
    const availH = canvas.height - PAD_PX * 2;
    const cell = Math.min(availW / W, availH / H);
    const ox = (canvas.width - cell * W) * 0.5;
    const oy = (canvas.height - cell * H) * 0.5;
    return { cell, ox, oy, W, H };
  }

  function roundRectPath(c, x, y, w, h, r) {
    const rr = Math.min(r, w * 0.5, h * 0.5);
    c.beginPath();
    c.moveTo(x + rr, y);
    c.lineTo(x + w - rr, y);
    c.quadraticCurveTo(x + w, y, x + w, y + rr);
    c.lineTo(x + w, y + h - rr);
    c.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
    c.lineTo(x + rr, y + h);
    c.quadraticCurveTo(x, y + h, x, y + h - rr);
    c.lineTo(x, y + rr);
    c.quadraticCurveTo(x, y, x + rr, y);
    c.closePath();
  }

  function wireColor(sigVal, glow) {
    if (!sigVal) return "#181c22";
    if (glow > 0.25) return "#197a56";
    return "#0f5f8c";
  }

  function shortGateText(t) {
    if (t === CELL_TYPES.NOT) return "NOT";
    if (t === CELL_TYPES.AND) return "AND";
    if (t === CELL_TYPES.OR) return "OR";
    if (t === CELL_TYPES.XOR) return "XOR";
    return "";
  }

  function shortInputText(t) {
    const idx = t - CELL_TYPES.INPUT_A;
    if (idx < 0 || idx >= 4) return "";
    const lbl = dna.inputLabels[idx] || String.fromCharCode(65 + idx);
    return lbl.length > 3 ? lbl.slice(0, 3) : lbl;
  }

  function shortOutputText(t) {
    const idx = t - CELL_TYPES.OUTPUT_0;
    if (idx < 0 || idx >= dna.nOutputs) return "";
    const lbl = dna.outputLabels[idx] || `O${idx}`;
    if (lbl === "Sum") return "S";
    if (lbl === "Carry") return "C";
    if (lbl === "Parity") return "P";
    if (lbl === "Maj") return "M";
    if (lbl === "Clk") return "~";
    return "Q";
  }

  /**
   * Check strictly local 4-neighbor connectivity on side `dirBit` for cell (y, x).
   */
  function hasLocalWireArm(y, x, idx, dirBit, W, H) {
    const mArr = engine.m;
    const tArr = engine.cellType;
    const dArr = engine.dir;

    let ny = y;
    let nx = x;
    let opp = 0;
    if (dirBit === DIR_N) { ny = y - 1; opp = DIR_S; }
    else if (dirBit === DIR_S) { ny = y + 1; opp = DIR_N; }
    else if (dirBit === DIR_W) { nx = x - 1; opp = DIR_E; }
    else if (dirBit === DIR_E) { nx = x + 1; opp = DIR_W; }

    if (ny < 0 || ny >= H || nx < 0 || nx >= W) return false;
    const nIdx = ny * W + nx;
    if (mArr[nIdx] <= 0.5 || tArr[nIdx] === CELL_TYPES.EMPTY) return false;

    const selfReadsNbr = (dArr[idx] & dirBit) !== 0;
    const nbrReadsSelf = (dArr[nIdx] & opp) !== 0;
    return selfReadsNbr || nbrReadsSelf;
  }

  function renderCircuitLayer(g) {
    const { cell, ox, oy, W, H } = g;
    const mArr = engine.m;
    const tArr = engine.cellType;
    const sH = engine.sigH;
    const sV = engine.sigV;
    const wArr = engine.wound;
    const scarArr = engine.scar;
    const overArr = engine.overgrowth;
    const glowArr = engine.pulseGlow;

    // 1. Clean pure white paper + ultra-subtle architectural micro-dot grid
    clearDemoCanvas(ctx, "#ffffff");

    ctx.fillStyle = "rgba(24, 28, 34, 0.065)";
    for (let y = 0; y < H; y++) {
      const cy = oy + (y + 0.5) * cell;
      for (let x = 0; x < W; x++) {
        const cx = ox + (x + 0.5) * cell;
        ctx.fillRect(cx - 0.6, cy - 0.6, 1.2, 1.2);
      }
    }

    // 2. Severed cool-gray voids + vermilion ch 7 healing wounds + H10 overgrowth tiles
    for (let y = 0; y < H; y++) {
      const row = y * W;
      const py = oy + y * cell;
      for (let x = 0; x < W; x++) {
        const idx = row + x;
        const px = ox + x * cell;
        const alive = mArr[idx] > 0.5;
        const w = wArr[idx];

        if (!alive) {
          const sc = scarArr[idx];
          if (sc > 0.025 || w > 0.04) {
            const voidAlpha = Math.min(1.0, Math.max(sc * 0.95, w * 0.55));
            roundRectPath(ctx, px + 1.5, py + 1.5, cell - 3, cell - 3, 3);
            ctx.fillStyle = `rgba(232, 236, 242, ${voidAlpha.toFixed(3)})`;
            ctx.fill();

            if (w > 0.05) {
              const wa = Math.min(0.92, w * 0.65);
              ctx.strokeStyle = `rgba(192, 57, 43, ${wa.toFixed(3)})`;
              ctx.lineWidth = 1.3;
              ctx.stroke();
            }
          }
        } else if (overArr[idx]) {
          // H10 boundary brake knocked out -> dramatic vermilion/rose runaway overgrowth
          roundRectPath(ctx, px + 1.5, py + 1.5, cell - 3, cell - 3, 3);
          ctx.fillStyle = "rgba(192, 57, 43, 0.14)";
          ctx.fill();
          ctx.strokeStyle = "rgba(192, 57, 43, 0.45)";
          ctx.lineWidth = 1.0;
          ctx.stroke();
          ctx.fillStyle = "rgba(192, 57, 43, 0.6)";
          ctx.beginPath();
          ctx.arc(px + cell * 0.5, py + cell * 0.5, 2.0, 0, Math.PI * 2);
          ctx.fill();
        } else if (tArr[idx] === CELL_TYPES.EMPTY) {
          // Invisible morphogen scaffold bridge (only in disconnected custom circuits)
          ctx.fillStyle = "rgba(15, 95, 140, 0.16)";
          ctx.beginPath();
          ctx.arc(px + cell * 0.5, py + cell * 0.5, 1.8, 0, Math.PI * 2);
          ctx.fill();
        } else if (w > 0.08) {
          // Freshly healed / regrowing circuit cell vermilion aura
          const a = Math.min(0.28, (w - 0.08) * 0.22);
          roundRectPath(ctx, px + 1, py + 1, cell - 2, cell - 2, 3.5);
          ctx.fillStyle = `rgba(192, 57, 43, ${a.toFixed(3)})`;
          ctx.fill();
          ctx.strokeStyle = `rgba(192, 57, 43, ${Math.min(0.7, a * 2.4).toFixed(3)})`;
          ctx.lineWidth = 1.1;
          ctx.stroke();
        }
      }
    }

    // 3. Living Wire Traces & Insulated Bridges
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    for (let y = 0; y < H; y++) {
      const row = y * W;
      const cy = oy + (y + 0.5) * cell;
      for (let x = 0; x < W; x++) {
        const idx = row + x;
        if (mArr[idx] <= 0.5) continue;
        const t = tArr[idx];
        if (t === CELL_TYPES.EMPTY) continue;

        const cx = ox + (x + 0.5) * cell;
        const half = cell * 0.5;
        const armN = hasLocalWireArm(y, x, idx, DIR_N, W, H);
        const armS = hasLocalWireArm(y, x, idx, DIR_S, W, H);
        const armW = hasLocalWireArm(y, x, idx, DIR_W, W, H);
        const armE = hasLocalWireArm(y, x, idx, DIR_E, W, H);

        if (t === CELL_TYPES.WIRE_BRIDGE) {
          // Insulated orthogonal crossover: straight H wire + arched V bridge jump
          const sh = sH[idx];
          const sv = sV[idx];
          const gl = glowArr[idx];

          // Horizontal trace (W <-> E)
          if (armW || armE) {
            const x0 = armW ? cx - half : cx;
            const x1 = armE ? cx + half : cx;
            if (sh) {
              ctx.strokeStyle = gl > 0.25 ? "rgba(25, 122, 86, 0.22)" : "rgba(15, 95, 140, 0.18)";
              ctx.lineWidth = 6.2;
              ctx.beginPath();
              ctx.moveTo(x0, cy);
              ctx.lineTo(x1, cy);
              ctx.stroke();
            }
            ctx.strokeStyle = wireColor(sh, gl);
            ctx.lineWidth = 2.5;
            ctx.beginPath();
            ctx.moveTo(x0, cy);
            ctx.lineTo(x1, cy);
            ctx.stroke();
          }

          // Vertical trace (N <-> S) with crisp semicircular architectural hop
          if (armN || armS) {
            const hopR = Math.min(4.8, cell * 0.26);
            const drawV = (color, width) => {
              ctx.strokeStyle = color;
              ctx.lineWidth = width;
              ctx.beginPath();
              if (armN) {
                ctx.moveTo(cx, cy - half);
                ctx.lineTo(cx, cy - hopR);
              }
              ctx.arc(cx, cy, hopR, -Math.PI * 0.5, Math.PI * 0.5, false);
              if (armS) {
                ctx.lineTo(cx, cy + half);
              }
              ctx.stroke();
            };

            // White knockout cushion under arc so crossing looks unmistakably insulated
            drawV("#ffffff", 5.2);
            if (sv) drawV(gl > 0.25 ? "rgba(25, 122, 86, 0.22)" : "rgba(15, 95, 140, 0.18)", 6.2);
            drawV(wireColor(sv, gl), 2.5);
          }
          continue;
        }

        // Standard wire or lead stubs leaving/entering a gate, input, or output
        const sig = sH[idx] | sV[idx];
        const gl = glowArr[idx];
        const drawArms = (color, width) => {
          ctx.strokeStyle = color;
          ctx.lineWidth = width;
          ctx.beginPath();
          if (armN) { ctx.moveTo(cx, cy); ctx.lineTo(cx, cy - half); }
          if (armS) { ctx.moveTo(cx, cy); ctx.lineTo(cx, cy + half); }
          if (armW) { ctx.moveTo(cx, cy); ctx.lineTo(cx - half, cy); }
          if (armE) { ctx.moveTo(cx, cy); ctx.lineTo(cx + half, cy); }
          ctx.stroke();
        };

        if (armN || armS || armW || armE) {
          if (sig) {
            drawArms(gl > 0.25 ? "rgba(25, 122, 86, 0.24)" : "rgba(15, 95, 140, 0.17)", 6.4);
          }
          drawArms(wireColor(sig, gl), 2.5);
        }

        // Solder junction dot on wires (highlights T-splits, tips, & single-cell seeds)
        if (t === CELL_TYPES.WIRE) {
          const armCount = (armN ? 1 : 0) + (armS ? 1 : 0) + (armW ? 1 : 0) + (armE ? 1 : 0);
          if (armCount !== 2 || (armN && armE) || (armN && armW) || (armS && armE) || (armS && armW) || gl > 0.35) {
            ctx.fillStyle = wireColor(sig, gl);
            ctx.beginPath();
            ctx.arc(cx, cy, armCount >= 3 ? 3.1 : armCount === 0 ? 3.2 : 2.1, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
    }

    // 4. Crisp Minimal Gate Blocks, Input Pads, & Output LEDs
    const fontSize = Math.max(8, Math.min(11, Math.round(cell * 0.44)));
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    for (let y = 0; y < H; y++) {
      const row = y * W;
      const cy = oy + (y + 0.5) * cell;
      for (let x = 0; x < W; x++) {
        const idx = row + x;
        if (mArr[idx] <= 0.5) continue;
        const t = tArr[idx];
        if (t === CELL_TYPES.EMPTY || t === CELL_TYPES.WIRE || t === CELL_TYPES.WIRE_BRIDGE) continue;

        const cx = ox + (x + 0.5) * cell;
        const sig = sH[idx] | sV[idx];
        const gl = glowArr[idx];
        const w = wArr[idx];

        // --- Input Pads ---
        if (t >= CELL_TYPES.INPUT_A && t <= CELL_TYPES.INPUT_D) {
          const sz = cell * 0.94;
          roundRectPath(ctx, cx - sz * 0.5, cy - sz * 0.5, sz, sz, 4);
          if (sig) {
            ctx.fillStyle = "#0f5f8c";
            ctx.fill();
            ctx.strokeStyle = "#0f5f8c";
          } else {
            ctx.fillStyle = "#ffffff";
            ctx.fill();
            ctx.strokeStyle = "#181c22";
          }
          ctx.lineWidth = 1.6;
          ctx.stroke();

          ctx.font = `700 ${fontSize}px ui-monospace, Menlo, Consolas, monospace`;
          ctx.fillStyle = sig ? "#ffffff" : "#181c22";
          ctx.fillText(shortInputText(t), cx, cy + 0.5);
          continue;
        }

        // --- Output LEDs ---
        if (t === CELL_TYPES.OUTPUT_0 || t === CELL_TYPES.OUTPUT_1) {
          const r = cell * 0.46;
          if (sig) {
            ctx.fillStyle = gl > 0.2 ? "rgba(25, 122, 86, 0.28)" : "rgba(25, 122, 86, 0.16)";
            ctx.beginPath();
            ctx.arc(cx, cy, r + 4.5, 0, Math.PI * 2);
            ctx.fill();
          }
          ctx.beginPath();
          ctx.arc(cx, cy, r, 0, Math.PI * 2);
          ctx.fillStyle = sig ? "#197a56" : "#ffffff";
          ctx.fill();
          ctx.strokeStyle = sig ? "#197a56" : "#181c22";
          ctx.lineWidth = 1.7;
          ctx.stroke();

          ctx.font = `700 ${fontSize}px ui-monospace, Menlo, Consolas, monospace`;
          ctx.fillStyle = sig ? "#ffffff" : "#181c22";
          ctx.fillText(shortOutputText(t), cx, cy + 0.5);
          continue;
        }

        // --- Logic Gate Blocks (NOT, AND, OR, XOR) ---
        const bw = Math.max(cell * 1.26, 23);
        const bh = Math.max(cell * 0.94, 17);
        if (sig) {
          roundRectPath(ctx, cx - bw * 0.5 - 2, cy - bh * 0.5 - 2, bw + 4, bh + 4, 5.5);
          ctx.fillStyle = "rgba(25, 122, 86, 0.12)";
          ctx.fill();
        }
        roundRectPath(ctx, cx - bw * 0.5, cy - bh * 0.5, bw, bh, 4);
        ctx.fillStyle = "#ffffff";
        ctx.fill();
        if (sig) {
          ctx.fillStyle = "rgba(25, 122, 86, 0.10)";
          ctx.fill();
        }
        ctx.strokeStyle = w > 0.25 ? "#c0392b" : sig ? "#197a56" : "#181c22";
        ctx.lineWidth = sig ? 1.75 : 1.5;
        ctx.stroke();

        ctx.font = `700 ${Math.max(8, fontSize - 1)}px ui-monospace, Menlo, Consolas, monospace`;
        ctx.fillStyle = sig ? "#197a56" : "#181c22";
        ctx.fillText(shortGateText(t), cx, cy + 0.5);
      }
    }
  }

  function renderWoundLayer(g) {
    const { cell, ox, oy, W, H } = g;
    const mArr = engine.m;
    const tArr = engine.cellType;
    const wArr = engine.wound;
    const mAct = engine.morphActiveMask;
    const sAct = engine.sigActiveMask;
    const glowArr = engine.pulseGlow;
    const scarArr = engine.scar;

    clearDemoCanvas(ctx, "#fcfdff");

    for (let y = 0; y < H; y++) {
      const row = y * W;
      const py = oy + y * cell;
      for (let x = 0; x < W; x++) {
        const idx = row + x;
        const px = ox + x * cell;
        const alive = mArr[idx] > 0.5;
        const w = wArr[idx];
        const isActive = mAct[idx] === 1 || sAct[idx] === 1;
        const t = Math.min(1.0, w * 0.75);

        let fill = null;
        if (t > 0.03) {
          let r, gg, b;
          if (t < 0.45) {
            const u = t / 0.45;
            r = 219 + (15 - 219) * u;
            gg = 234 + (95 - 234) * u;
            b = 254 + (140 - 254) * u;
          } else {
            const u = (t - 0.45) / 0.55;
            r = 15 + (192 - 15) * u;
            gg = 95 + (57 - 95) * u;
            b = 140 + (43 - 140) * u;
          }
          fill = `rgb(${Math.round(r)},${Math.round(gg)},${Math.round(b)})`;
        } else if (isActive) {
          fill = "#dceaf6";
        } else if (alive && tArr[idx] !== CELL_TYPES.EMPTY) {
          fill = "#e9edf3";
        } else if (!alive && scarArr[idx] > 0.05) {
          fill = "#f1f3f7";
        }

        if (fill) {
          roundRectPath(ctx, px + 1, py + 1, cell - 2, cell - 2, 2.5);
          ctx.fillStyle = fill;
          ctx.fill();
        }

        // Subtle emerald pulse dot showing active local Layer B signal wavefronts
        if (alive && glowArr[idx] > 0.12) {
          ctx.fillStyle = `rgba(25, 122, 86, ${Math.min(0.85, glowArr[idx]).toFixed(3)})`;
          ctx.beginPath();
          ctx.arc(px + cell * 0.5, py + cell * 0.5, cell * 0.22, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // Crisp faint gate outlines so spatial orientation stays effortless in Wound X-Ray
    ctx.strokeStyle = "rgba(24, 28, 34, 0.18)";
    ctx.lineWidth = 1;
    for (let y = 0; y < H; y++) {
      const row = y * W;
      const py = oy + y * cell;
      for (let x = 0; x < W; x++) {
        const idx = row + x;
        const ct = tArr[idx];
        if (mArr[idx] > 0.5 && ct >= CELL_TYPES.INPUT_A) {
          roundRectPath(ctx, ox + x * cell + 1.5, py + 1.5, cell - 3, cell - 3, 3);
          ctx.stroke();
        }
      }
    }
  }

  function renderUvLayer(g) {
    const { cell, ox, oy, W, H } = g;
    const mArr = engine.m;
    const uArr = engine.u;
    const vArr = engine.v;
    const tArr = engine.cellType;
    const wArr = engine.wound;
    const scarArr = engine.scar;

    clearDemoCanvas(ctx, "#ffffff");

    for (let y = 0; y < H; y++) {
      const row = y * W;
      const py = oy + y * cell;
      for (let x = 0; x < W; x++) {
        const idx = row + x;
        const px = ox + x * cell;
        const alive = mArr[idx] > 0.5;
        const w = wArr[idx];

        if (alive) {
          const uNorm = Math.max(0, Math.min(1, uArr[idx] * 0.52 + 0.5));
          const vNorm = Math.max(0, Math.min(1, vArr[idx] * 0.52 + 0.5));
          const isGate = tArr[idx] >= CELL_TYPES.INPUT_A;
          const shade = isGate ? 0.78 : 1.0;
          const r = Math.round((70 + uNorm * 170) * shade);
          const gg = Math.round((115 + (1 - uNorm) * 65 + vNorm * 60) * shade);
          const b = Math.round((105 + vNorm * 135) * shade);

          roundRectPath(ctx, px + 1, py + 1, cell - 2, cell - 2, 3);
          ctx.fillStyle = `rgb(${r},${gg},${b})`;
          ctx.fill();

          if (isGate) {
            ctx.font = `700 ${Math.max(8, Math.round(cell * 0.36))}px ui-monospace, Menlo, Consolas, monospace`;
            ctx.fillStyle = "#ffffff";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            const txt =
              tArr[idx] <= CELL_TYPES.INPUT_D
                ? shortInputText(tArr[idx])
                : tArr[idx] >= CELL_TYPES.OUTPUT_0
                ? shortOutputText(tArr[idx])
                : shortGateText(tArr[idx]);
            ctx.fillText(txt, px + cell * 0.5, py + cell * 0.5 + 0.5);
          }
        } else if (scarArr[idx] > 0.03 || w > 0.04) {
          roundRectPath(ctx, px + 1.5, py + 1.5, cell - 3, cell - 3, 2.5);
          ctx.fillStyle = "#eef1f6";
          ctx.fill();
          if (w > 0.05) {
            ctx.strokeStyle = `rgba(192, 57, 43, ${Math.min(0.85, w * 0.65).toFixed(3)})`;
            ctx.lineWidth = 1.2;
            ctx.stroke();
          }
        }
      }
    }
  }

  function renderMainCanvas() {
    if (!engine) return;
    const g = cellGeom();

    if (state.viewMode === "split") {
      const splitPx = Math.round(canvas.width * state.splitRatio);
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, splitPx, canvas.height);
      ctx.clip();
      renderCircuitLayer(g);
      ctx.restore();

      ctx.save();
      ctx.beginPath();
      ctx.rect(splitPx, 0, canvas.width - splitPx, canvas.height);
      ctx.clip();
      renderWoundLayer(g);
      ctx.restore();
    } else if (state.viewMode === "wound") {
      renderWoundLayer(g);
    } else if (state.viewMode === "uv") {
      renderUvLayer(g);
    } else {
      renderCircuitLayer(g);
    }

    // Subtle pulsing reticle around 1 surviving seed cell
    if (engine.lazarusMarker && engine.lazarusMarker.ttl > 0) {
      const mk = engine.lazarusMarker;
      const sx = g.ox + (mk.x + 0.5) * g.cell;
      const sy = g.oy + (mk.y + 0.5) * g.cell;
      const alpha = Math.min(1, mk.ttl / 35);
      const pulse = 11 + 5 * Math.sin(mk.ttl * 0.25);

      ctx.save();
      ctx.strokeStyle = `rgba(192, 57, 43, ${alpha.toFixed(3)})`;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(sx, sy, pulse, 0, Math.PI * 2);
      ctx.stroke();

      ctx.strokeStyle = `rgba(15, 95, 140, ${alpha.toFixed(3)})`;
      ctx.beginPath();
      ctx.moveTo(sx - pulse - 5, sy); ctx.lineTo(sx - 4, sy);
      ctx.moveTo(sx + 4, sy); ctx.lineTo(sx + pulse + 5, sy);
      ctx.moveTo(sx, sy - pulse - 5); ctx.lineTo(sx, sy - 4);
      ctx.moveTo(sx, sy + 4); ctx.lineTo(sx, sy + pulse + 5);
      ctx.stroke();
      ctx.restore();
    }

    // Slicer brush preview ring
    if (state.lastPointerCell && !state.draggingSplit) {
      const { x, y } = state.lastPointerCell;
      const sx = g.ox + (x + 0.5) * g.cell;
      const sy = g.oy + (y + 0.5) * g.cell;
      const sr = state.brushRadius * g.cell;
      ctx.save();
      ctx.strokeStyle = state.slicing ? "rgba(192, 57, 43, 0.85)" : "rgba(15, 95, 140, 0.45)";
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
    draw(histAcc, "#197a56");
  }

  function updateTelemetryUI() {
    if (!engine) return;
    const tel = engine.getTelemetry();
    const acc = lastVerify ? lastVerify.accuracyPct : tel.alivePct;
    const woundNorm = Math.min(100, (tel.totalWound / Math.max(1, tel.expectedCircuitCells * 0.45)) * 100);

    histAlive.push(tel.alivePct);
    histAcc.push(acc);
    histWound.push(woundNorm);
    reportActivity(woundNorm);
    if (histAlive.length > MAX_HIST) {
      histAlive.shift();
      histAcc.shift();
      histWound.shift();
    }
    renderSparkline();
  }

  // ---------------------------------------------------------------------------
  // Pointer Interaction (Drag Directly Across Wires/Gates to Sever Silicon!)
  // ---------------------------------------------------------------------------
  function clientToCell(clientX, clientY) {
    const rect = canvasFrame.getBoundingClientRect();
    const nx = (clientX - rect.left) / rect.width;
    const ny = (clientY - rect.top) / rect.height;
    const cxPx = nx * canvas.width;
    const cyPx = ny * canvas.height;
    const g = cellGeom();
    return {
      nx: Math.max(0, Math.min(1, nx)),
      ny: Math.max(0, Math.min(1, ny)),
      x: Math.floor((cxPx - g.ox) / g.cell),
      y: Math.floor((cyPx - g.oy) / g.cell),
    };
  }

  function sliceStroke(fromPos, toPos) {
    if (!fromPos) {
      engine.eraseCircle(toPos.y, toPos.x, state.brushRadius);
      return;
    }
    const steps = Math.max(1, Math.ceil(Math.hypot(toPos.x - fromPos.x, toPos.y - fromPos.y) * 2));
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      const y = fromPos.y + (toPos.y - fromPos.y) * t;
      const x = fromPos.x + (toPos.x - fromPos.x) * t;
      engine.eraseCircle(y, x, state.brushRadius);
    }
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
    state.lastSliceCell = pos;
    state.slicing = true;
    canvasFrame.setPointerCapture(e.pointerId);
    engine.eraseCircle(pos.y, pos.x, state.brushRadius);
    runLiveVerification(true);
    updateTelemetryUI();
  });

  canvasFrame.addEventListener("pointermove", (e) => {
    const pos = clientToCell(e.clientX, e.clientY);
    state.lastPointerCell = pos;
    if (state.draggingSplit) {
      state.splitRatio = Math.max(0.08, Math.min(0.92, pos.nx));
      updateSplitUI();
      return;
    }
    if (state.slicing) {
      sliceStroke(state.lastSliceCell, pos);
      state.lastSliceCell = pos;
      runLiveVerification(true);
    }
  });

  window.addEventListener("pointerup", () => {
    state.slicing = false;
    state.draggingSplit = false;
    state.lastSliceCell = null;
  });

  canvasFrame.addEventListener("pointerleave", () => {
    state.lastPointerCell = null;
  });

  // ---------------------------------------------------------------------------
  // Auto-Slash Self-Healing Showcase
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
    runLiveVerification(true);

    state.showcaseTimer = setTimeout(() => {
      if (!state.autoShowcaseActive) return;
      engine.slashCut(true);
      runLiveVerification(true);
      updateTelemetryUI();

      state.showcaseTimer = setTimeout(() => {
        if (!state.autoShowcaseActive) return;
        engine.catastrophicWipe(0.999, true);
        runLiveVerification(true);
        updateTelemetryUI();

        state.showcaseTimer = setTimeout(() => {
          if (!state.autoShowcaseActive) return;
          setViewMode("circuit");
          cancelAutoShowcase();
        }, 3800);
      }, 2200);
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
      h10BrakeEnabled: state.h10Brake,
      sparseMode: state.sparseMode,
    });
    runLiveVerification(true);
    updateTelemetryUI();
    renderMainCanvas();
  });

  btnIn.forEach((btn, i) => {
    btn.addEventListener("click", () => {
      if (!engine) return;
      engine.toggleInput(i);
      syncIOControls();
      syncTruthTableUI();
    });
  });

  btnLazarus.addEventListener("click", () => {
    cancelAutoShowcase();
    engine.catastrophicWipe(0.999, true);
    runLiveVerification(true);
    updateTelemetryUI();
  });

  btnWipe50.addEventListener("click", () => {
    cancelAutoShowcase();
    engine.catastrophicWipe(0.5, false);
    runLiveVerification(true);
    updateTelemetryUI();
  });

  btnSlash.addEventListener("click", () => {
    cancelAutoShowcase();
    engine.slashCut(Math.random() < 0.72);
    runLiveVerification(true);
    updateTelemetryUI();
  });

  btnCosmicStorm.addEventListener("click", () => {
    state.cosmicStorm = !state.cosmicStorm;
    btnCosmicStorm.classList.toggle("active", state.cosmicStorm);
  });

  btnSeedFresh.addEventListener("click", () => {
    cancelAutoShowcase();
    engine.seedSingleCell();
    runLiveVerification(true);
    updateTelemetryUI();
  });

  document.querySelectorAll("#preset-pills button").forEach((btn) => {
    btn.addEventListener("click", () => {
      selectPreset(btn.dataset.preset, "healthy");
    });
  });

  ttRows.forEach((btn, idx) => {
    btn.addEventListener("click", () => {
      state.customBits[idx] = state.customBits[idx] ? 0 : 1;
      applyCustomTruthTable("seed");
    });
  });

  elSliderBrush.addEventListener("input", () => {
    state.brushRadius = Number(elSliderBrush.value);
    elValBrush.textContent = state.brushRadius.toFixed(1);
  });

  elSliderFireRate.addEventListener("input", () => {
    state.fireRate = Number(elSliderFireRate.value);
    elValFireRate.textContent = state.fireRate.toFixed(2);
  });

  elSliderSpeed.addEventListener("input", () => {
    state.speedLevel = Number(elSliderSpeed.value);
    elValSpeed.textContent = `${state.speedLevel}\u00d7`;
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
    cancelAutoShowcase();
    state.fireRate = 0.6;
    state.speedLevel = 2;
    state.h10Brake = true;
    state.sparseMode = true;
    state.cosmicStorm = false;
    elSliderFireRate.value = "0.60";
    elValFireRate.textContent = "0.60";
    elSliderSpeed.value = "2";
    elValSpeed.textContent = "2\u00d7";
    btnH10.classList.add("active");
    btnH10.classList.remove("danger");
    btnSparse.classList.add("active");
    btnCosmicStorm.classList.remove("active");
    if (engine) {
      engine.initializeHealthy();
      runLiveVerification(true);
      updateTelemetryUI();
    }
  });

  // ---------------------------------------------------------------------------
  // Main Loop
  // ---------------------------------------------------------------------------
  function loop(ts) {
    const dt = Math.min(0.05, Math.max(0, (ts - lastFrameTs) * 0.001));
    lastFrameTs = ts;

    if (state.running && engine) {
      const hz = SPEED_HZ[state.speedLevel] || 12;
      stepAccumulator += dt * hz;
      let stepsThisFrame = Math.floor(stepAccumulator);
      if (stepsThisFrame > 4) stepsThisFrame = 4;
      stepAccumulator -= stepsThisFrame;

      if (stepsThisFrame > 0) {
        if (state.cosmicStorm) engine.injectCosmicRays(0.05);
        for (let s = 0; s < stepsThisFrame; s++) {
          engine.step({
            fireRate: state.fireRate,
            h10BrakeEnabled: state.h10Brake,
            sparseMode: state.sparseMode,
          });
        }
        runLiveVerification(false);
        updateTelemetryUI();
      }
    }

    renderMainCanvas();
    requestAnimationFrame(loop);
  }

  syncPlayIcons();
  selectPreset("half_adder", "healthy");
  updateSplitUI();
  requestAnimationFrame(loop);
})();
