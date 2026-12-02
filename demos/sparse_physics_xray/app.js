/**
 * VITA Sparse Physics & Rule-Space X-Ray — Interactive Controller & Renderer
 */
(function () {
  "use strict";

  const { mountTopbar, sharedSurface, removeWhiteMatte, demoPng, reportActivity } = window.VitaDemosRegistry;
  const {
    GRAY_SCOTT_PRESETS,
    VORTEX_PRESETS,
    RULE_PRESETS,
    GrayScottEngine,
    VortexFluidEngine,
    RuleSpaceEngine,
  } = window.VitaPhysicsEngine;

  mountTopbar({ activeDemoId: "sparse_physics_xray", basePath: "../" });

  // ---------------------------------------------------------------------------
  // DOM References
  // ---------------------------------------------------------------------------
  const canvas = document.getElementById("physics-canvas");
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
  const btnReseed = document.getElementById("btn-reseed");
  const btnClear = document.getElementById("btn-clear");
  const elSparseReadout = document.getElementById("sparse-readout");

  const elTelemetryPill = document.getElementById("telemetry-pill");
  const elTelemetryPrimary = document.getElementById("telemetry-primary");
  const elTelemetrySecondary = document.getElementById("telemetry-secondary");

  const elPresetPills = document.getElementById("preset-pills");
  const elRuleAtlasPanel = document.getElementById("rule-atlas-panel");
  const elRuleBBits = document.getElementById("rule-b-bits");
  const elRuleSBits = document.getElementById("rule-s-bits");
  const btnRandomRule = document.getElementById("btn-random-rule");
  const elRuleIdLabel = document.getElementById("rule-id-label");

  const elBrushRow = document.getElementById("brush-row");
  const elSliderBrush = document.getElementById("slider-brush");
  const elValBrush = document.getElementById("val-brush");

  const elDrawerSummary = document.getElementById("drawer-summary-stat");
  const elSliderSpeed = document.getElementById("slider-speed");
  const elValSpeed = document.getElementById("val-speed");
  const elTauRow = document.getElementById("tau-row");
  const elSliderTau = document.getElementById("slider-tau");
  const elValTau = document.getElementById("val-tau");

  const elGsParams = document.getElementById("gs-params");
  const elSliderFeed = document.getElementById("slider-feed");
  const elValFeed = document.getElementById("val-feed");
  const elSliderKill = document.getElementById("slider-kill");
  const elValKill = document.getElementById("val-kill");

  const elVortexParams = document.getElementById("vortex-params");
  const elSliderNu = document.getElementById("slider-nu");
  const elValNu = document.getElementById("val-nu");

  const btnSparse = document.getElementById("btn-sparse");
  const btnExportPng = document.getElementById("btn-export-png");
  const btnResetPhysics = document.getElementById("btn-reset-physics");

  // ---------------------------------------------------------------------------
  // Offscreen Buffers (Separate Physics & X-Ray for razor-crisp Split divider)
  // ---------------------------------------------------------------------------
  const offPhys = document.createElement("canvas");
  const offPhysCtx = offPhys.getContext("2d");
  let offPhysImg = null;

  const offXray = document.createElement("canvas");
  const offXrayCtx = offXray.getContext("2d");
  let offXrayImg = null;

  // ---------------------------------------------------------------------------
  // State & Engines
  // ---------------------------------------------------------------------------
  const DEFAULT_SPEED = { gray_scott: 5, vortex: 2, rules: 1 };
  const DEFAULT_TAU_SLIDER = { gray_scott: 53, vortex: 54, rules: 0 };

  const engines = {
    gray_scott: null,
    vortex: null,
    rules: null,
  };

  const state = {
    mode: "gray_scott", // "gray_scott" | "vortex" | "rules"
    viewMode: "split",  // "physics" | "split" | "wound" (Split X-Ray ON by default!)
    splitRatio: 0.5,
    running: true,
    sparseMode: true,
    brushRadius: 6,
    speedByMode: { ...DEFAULT_SPEED },
    tauSliderByMode: { ...DEFAULT_TAU_SLIDER },
    draggingSplit: false,
    painting: false,
    lastPointerCell: null,
    prevDragCell: null,
    frameTick: 0,
  };

  const MAX_HIST = 140;
  const histSparse = [];
  const histMetric = [];
  const histWound = [];

  function sliderToTau(mode, sVal) {
    const t = Math.max(0, Math.min(1, sVal / 100));
    if (mode === "gray_scott") {
      // Log scale: 0.0001 -> 0.0060 (slider 53 => ~0.00088)
      return 0.0001 * Math.pow(60, t);
    }
    if (mode === "vortex") {
      // Log scale: 0.03 -> 0.85 (slider 54 => ~0.182)
      return 0.03 * Math.pow(28.3, t);
    }
    return 0;
  }

  function formatTau(mode, tau) {
    if (mode === "gray_scott") return tau.toFixed(4).replace(/^0/, "");
    if (mode === "vortex") return tau.toFixed(2);
    return "exact";
  }

  function ensureEngine(mode) {
    if (!engines[mode]) {
      if (mode === "gray_scott") {
        engines.gray_scott = new GrayScottEngine({
          preset: "coral",
          woundTau: sliderToTau("gray_scott", state.tauSliderByMode.gray_scott),
        });
      } else if (mode === "vortex") {
        engines.vortex = new VortexFluidEngine({
          preset: "merger",
          woundTau: sliderToTau("vortex", state.tauSliderByMode.vortex),
        });
      } else {
        engines.rules = new RuleSpaceEngine({ preset: "life" });
      }
    }
    return engines[mode];
  }

  function getActiveEngine() {
    return ensureEngine(state.mode);
  }

  function syncOffscreenBuffers(eng) {
    if (offPhys.width !== eng.gridW || offPhys.height !== eng.gridH) {
      offPhys.width = eng.gridW;
      offPhys.height = eng.gridH;
      offPhysImg = offPhysCtx.createImageData(eng.gridW, eng.gridH);

      offXray.width = eng.gridW;
      offXray.height = eng.gridH;
      offXrayImg = offXrayCtx.createImageData(eng.gridW, eng.gridH);
    }
  }

  function clearHistory() {
    histSparse.length = 0;
    histMetric.length = 0;
    histWound.length = 0;
  }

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

  // ---------------------------------------------------------------------------
  // Dynamic Mode Controls, Presets & Inline 262k Rule-Space Atlas
  // ---------------------------------------------------------------------------
  function buildRuleBitButtons() {
    elRuleBBits.innerHTML = "";
    elRuleSBits.innerHTML = "";
    for (let n = 0; n <= 8; n++) {
      const btnB = document.createElement("button");
      btnB.className = "bit-btn";
      btnB.textContent = String(n);
      btnB.dataset.bit = String(n);
      btnB.title = `Birth with ${n} live neighbor${n === 1 ? "" : "s"}`;
      btnB.addEventListener("click", () => {
        const eng = ensureEngine("rules");
        eng.toggleBit("B", n);
        syncRuleAtlasUI();
        syncPresetHighlight();
        updateTelemetryUI();
      });
      elRuleBBits.appendChild(btnB);

      const btnS = document.createElement("button");
      btnS.className = "bit-btn";
      btnS.textContent = String(n);
      btnS.dataset.bit = String(n);
      btnS.title = `Survive with ${n} live neighbor${n === 1 ? "" : "s"}`;
      btnS.addEventListener("click", () => {
        const eng = ensureEngine("rules");
        eng.toggleBit("S", n);
        syncRuleAtlasUI();
        syncPresetHighlight();
        updateTelemetryUI();
      });
      elRuleSBits.appendChild(btnS);
    }
  }

  function syncRuleAtlasUI() {
    if (state.mode !== "rules") return;
    const eng = ensureEngine("rules");
    const bBtns = elRuleBBits.querySelectorAll(".bit-btn");
    const sBtns = elRuleSBits.querySelectorAll(".bit-btn");
    for (let n = 0; n <= 8; n++) {
      bBtns[n].classList.toggle("active", ((eng.bMask >>> n) & 1) === 1);
      sBtns[n].classList.toggle("active", ((eng.sMask >>> n) & 1) === 1);
    }
    const tel = eng.getTelemetry();
    elRuleIdLabel.textContent = `#${tel.ruleId.toLocaleString()} / 262,144`;
  }

  function getPresetsForMode(mode) {
    if (mode === "gray_scott") return Object.values(GRAY_SCOTT_PRESETS);
    if (mode === "vortex") return Object.values(VORTEX_PRESETS);
    return Object.values(RULE_PRESETS);
  }

  function syncPresetHighlight() {
    const eng = getActiveEngine();
    elPresetPills.querySelectorAll(".preset-pill").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.preset === eng.presetKey);
    });
  }

  function renderPresetPills() {
    const presets = getPresetsForMode(state.mode);
    const eng = getActiveEngine();
    elPresetPills.innerHTML = "";

    for (let i = 0; i < presets.length; i++) {
      const p = presets[i];
      const btn = document.createElement("button");
      btn.className = "preset-pill" + (p.key === eng.presetKey ? " active" : "");
      btn.dataset.preset = p.key;
      btn.textContent = p.label;
      if (state.mode === "gray_scott") {
        btn.title = `${p.label} (F=${p.F.toFixed(4)}, k=${p.k.toFixed(4)}) — ${p.desc}`;
      } else if (state.mode === "vortex") {
        btn.title = `${p.label} — ${p.desc}`;
      } else {
        btn.title = `${p.label} (${window.VitaPhysicsEngine.formatRuleString(p.bMask, p.sMask)})`;
      }

      btn.addEventListener("click", () => {
        const active = getActiveEngine();
        active.reset(p.key);
        clearHistory();
        syncDrawerControls();
        syncPresetHighlight();
        syncRuleAtlasUI();
        updateTelemetryUI();
        renderMainCanvas();
      });
      elPresetPills.appendChild(btn);
    }
  }

  function syncDrawerControls() {
    const mode = state.mode;
    const eng = getActiveEngine();
    const spd = state.speedByMode[mode];
    elSliderSpeed.value = String(spd);
    elValSpeed.textContent = `${spd}×`;

    const isRules = mode === "rules";
    elRuleAtlasPanel.hidden = !isRules;
    elGsParams.hidden = mode !== "gray_scott";
    elVortexParams.hidden = mode !== "vortex";
    elTauRow.style.display = isRules ? "none" : "grid";

    if (!isRules) {
      const tSlider = state.tauSliderByMode[mode];
      const tau = sliderToTau(mode, tSlider);
      eng.woundTau = tau;
      elSliderTau.value = String(tSlider);
      elValTau.textContent = formatTau(mode, tau);
    }

    if (mode === "gray_scott") {
      elSliderFeed.value = String(eng.F);
      elValFeed.textContent = eng.F.toFixed(4).replace(/^0/, "");
      elSliderKill.value = String(eng.k);
      elValKill.textContent = eng.k.toFixed(4).replace(/^0/, "");
      canvasFrame.title = "Drag to inject chemical catalyst v into the reaction plate";
      elBrushRow.title = "Catalyst brush radius";
      sparkCanvas.title = "Sparse saved % (emerald) · Catalyst coverage (cobalt) · Wound intensity (vermilion)";
    } else if (mode === "vortex") {
      elSliderNu.value = String(eng.nu);
      elValNu.textContent = eng.nu.toFixed(4).replace(/^0/, "");
      canvasFrame.title = "Drag to stir swirling vorticity dipoles (Shift-click reverses swirl)";
      elBrushRow.title = "Vortex stirrer radius";
      sparkCanvas.title = "Sparse saved % (emerald) · Kinetic Energy E/E0 (cobalt) · Enstrophy Z/Z0 decay (vermilion)";
    } else {
      canvasFrame.title = "Drag to paint gliders (small brush) or living seed clusters";
      elBrushRow.title = "Glider / seed brush radius";
      sparkCanvas.title = "Sparse saved % (emerald) · Live cell density (cobalt) · State-change frontier (vermilion)";
    }

    btnSparse.classList.toggle("active", state.sparseMode);
    updateDrawerSummary();
  }

  function updateDrawerSummary() {
    const mode = state.mode;
    const gateLabel = state.sparseMode ? "S1/S2" : "Dense";
    if (mode === "rules") {
      elDrawerSummary.textContent = `${gateLabel} · exact`;
    } else {
      const tau = sliderToTau(mode, state.tauSliderByMode[mode]);
      elDrawerSummary.textContent = `${gateLabel} · τ ${formatTau(mode, tau)}`;
    }
  }

  function switchMode(nextMode) {
    if (!nextMode || state.mode === nextMode) return;
    state.mode = nextMode;
    document.querySelectorAll("#mode-tabs button").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === nextMode);
    });
    const eng = getActiveEngine();
    syncOffscreenBuffers(eng);
    clearHistory();
    renderPresetPills();
    syncRuleAtlasUI();
    syncDrawerControls();
    updateTelemetryUI();
    renderMainCanvas();
  }

  // ---------------------------------------------------------------------------
  // Distill Ink-on-Paper & Wound X-Ray Pixel Renderers
  // ---------------------------------------------------------------------------
  function writeWoundColor(px, pIdx, wVis, isActive, ghostVal, transparent) {
    if (wVis > 0.025) {
      const t = wVis > 1 ? 1 : wVis;
      let r, g, b;
      if (t < 0.46) {
        const u = t / 0.46;
        r = 224 + (15 - 224) * u;
        g = 236 + (95 - 236) * u;
        b = 252 + (140 - 252) * u;
      } else {
        const u = (t - 0.46) / 0.54;
        r = 15 + (205 - 15) * u;
        g = 95 + (62 - 95) * u;
        b = 140 + (48 - 140) * u;
      }
      px[pIdx] = r;
      px[pIdx + 1] = g;
      px[pIdx + 2] = b;
    } else if (isActive) {
      px[pIdx] = 226;
      px[pIdx + 1] = 238;
      px[pIdx + 2] = 248;
    } else {
      // Quiescent skipped S1 paper with whisper-faint structure ghost
      const gShade = Math.max(0, Math.min(1, ghostVal));
      if (transparent) {
        px[pIdx] = 231; px[pIdx + 1] = 232; px[pIdx + 2] = 234;
        px[pIdx + 3] = 255 * gShade;
        return;
      }
      const base = 251 - gShade * 20;
      px[pIdx] = base;
      px[pIdx + 1] = base + 1;
      px[pIdx + 2] = Math.min(255, base + 3);
    }
    px[pIdx + 3] = 255;
  }

  function fillBuffersForEngine(eng, needPhys, needXray, transparent) {
    const total = eng.totalCells;
    const pData = needPhys ? offPhysImg.data : null;
    const xData = needXray ? offXrayImg.data : null;
    const activeMask = eng.activeMask;
    const woundVis = eng.woundVis;

    if (state.mode === "gray_scott") {
      const vArr = eng.v;
      for (let i = 0; i < total; i++) {
        const pIdx = i * 4;
        const v = vArr[i];
        const t = v < 0 ? 0 : v > 0.42 ? 1.0 : v / 0.42;

        if (needPhys) {
          let r, g, b;
          if (t < 0.03) {
            r = 255; g = 255; b = 255;
          } else if (t < 0.48) {
            const u = (t - 0.03) / 0.45;
            r = 255 + (42 - 255) * u;
            g = 255 + (114 - 255) * u;
            b = 255 + (152 - 255) * u;
          } else {
            const u = (t - 0.48) / 0.52;
            r = 42 + (22 - 42) * u;
            g = 114 + (27 - 114) * u;
            b = 152 + (35 - 152) * u;
          }
          pData[pIdx] = r;
          pData[pIdx + 1] = g;
          pData[pIdx + 2] = b;
          pData[pIdx + 3] = 255;
          if (transparent && t < 0.48) removeWhiteMatte(pData, pIdx, Math.max(0, (t - 0.03) / 0.45));
        }
        if (needXray) {
          writeWoundColor(xData, pIdx, woundVis[i], activeMask[i] === 1, t, transparent);
        }
      }
      return;
    }

    if (state.mode === "vortex") {
      const om = eng.omega;
      for (let i = 0; i < total; i++) {
        const pIdx = i * 4;
        const w = om[i];
        const mag = Math.tanh(Math.abs(w) * 0.25);

        if (needPhys) {
          let r, g, b;
          if (mag < 0.015) {
            r = 255; g = 255; b = 255;
          } else if (w >= 0) {
            // Positive vorticity: pure paper -> Distill cobalt -> deep ink navy
            if (mag < 0.55) {
              const u = mag / 0.55;
              r = 255 + (15 - 255) * u;
              g = 255 + (95 - 255) * u;
              b = 255 + (140 - 255) * u;
            } else {
              const u = (mag - 0.55) / 0.45;
              r = 15 + (18 - 15) * u;
              g = 95 + (34 - 95) * u;
              b = 140 + (54 - 140) * u;
            }
          } else {
            // Negative vorticity: pure paper -> Distill vermilion -> deep crimson ink
            if (mag < 0.55) {
              const u = mag / 0.55;
              r = 255 + (192 - 255) * u;
              g = 255 + (57 - 255) * u;
              b = 255 + (43 - 255) * u;
            } else {
              const u = (mag - 0.55) / 0.45;
              r = 192 + (108 - 192) * u;
              g = 57 + (24 - 57) * u;
              b = 43 + (20 - 43) * u;
            }
          }
          pData[pIdx] = r;
          pData[pIdx + 1] = g;
          pData[pIdx + 2] = b;
          pData[pIdx + 3] = 255;
          if (transparent && mag < 0.55) removeWhiteMatte(pData, pIdx, mag < 0.015 ? 0 : mag / 0.55);
        }
        if (needXray) {
          writeWoundColor(xData, pIdx, woundVis[i], activeMask[i] === 1, mag, transparent);
        }
      }
      return;
    }

    // Mode 3: 262k Rules
    const cells = eng.cells;
    const age = eng.age;
    for (let i = 0; i < total; i++) {
      const pIdx = i * 4;
      const alive = cells[i] === 1;
      if (needPhys) {
        if (!alive) {
          pData[pIdx] = 255; pData[pIdx + 1] = 255; pData[pIdx + 2] = 255;
        } else if (age[i] <= 2) {
          pData[pIdx] = 15; pData[pIdx + 1] = 95; pData[pIdx + 2] = 140;
        } else if (age[i] <= 6) {
          pData[pIdx] = 34; pData[pIdx + 1] = 62; pData[pIdx + 2] = 84;
        } else {
          pData[pIdx] = 24; pData[pIdx + 1] = 28; pData[pIdx + 2] = 34;
        }
        pData[pIdx + 3] = transparent && !alive ? 0 : 255;
      }
      if (needXray) {
        writeWoundColor(xData, pIdx, woundVis[i], activeMask[i] === 1, alive ? 0.85 : 0, transparent);
      }
    }
  }

  function renderMainCanvas(transparent = sharedSurface) {
    const eng = getActiveEngine();
    syncOffscreenBuffers(eng);

    const view = state.viewMode;
    const needPhys = view === "physics" || view === "split";
    const needXray = view === "wound" || view === "split";
    fillBuffersForEngine(eng, needPhys, needXray, transparent);

    const cw = canvas.width;
    const ch = canvas.height;
    const smooth = state.mode !== "rules";

    ctx.clearRect(0, 0, cw, ch);
    ctx.imageSmoothingEnabled = smooth;

    if (view === "physics") {
      offPhysCtx.putImageData(offPhysImg, 0, 0);
      ctx.drawImage(offPhys, 0, 0, cw, ch);
    } else if (view === "wound") {
      offXrayCtx.putImageData(offXrayImg, 0, 0);
      ctx.drawImage(offXray, 0, 0, cw, ch);
    } else {
      // Pixel-exact Split X-Ray
      offPhysCtx.putImageData(offPhysImg, 0, 0);
      offXrayCtx.putImageData(offXrayImg, 0, 0);
      const splitPx = Math.round(cw * state.splitRatio);

      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, splitPx, ch);
      ctx.clip();
      ctx.drawImage(offPhys, 0, 0, cw, ch);
      ctx.restore();

      ctx.save();
      ctx.beginPath();
      ctx.rect(splitPx, 0, cw - splitPx, ch);
      ctx.clip();
      ctx.drawImage(offXray, 0, 0, cw, ch);
      ctx.restore();

      // Whisper-quiet editorial micro-labels in corners
      ctx.save();
      ctx.font = '500 10px ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace';
      ctx.fillStyle = "rgba(24, 28, 34, 0.42)";
      ctx.textBaseline = "top";
      if (splitPx > 76) {
        ctx.textAlign = "left";
        ctx.fillText("PHYSICS", 10, 9);
      }
      if (cw - splitPx > 84) {
        ctx.textAlign = "right";
        ctx.fillText("S2 X-RAY", cw - 10, 9);
      }
      ctx.restore();
    }

    // Subtle dashed brush preview ring on pointer hover
    if (state.lastPointerCell && !state.draggingSplit) {
      const { x, y } = state.lastPointerCell;
      const sx = ((x + 0.5) / eng.gridW) * cw;
      const sy = ((y + 0.5) / eng.gridH) * ch;
      const sr = (state.brushRadius / eng.gridW) * cw;
      ctx.save();
      ctx.strokeStyle = state.painting ? "rgba(192, 57, 43, 0.8)" : "rgba(15, 95, 140, 0.45)";
      ctx.lineWidth = 1.3;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.arc(sx, sy, Math.max(4, sr), 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }

  // ---------------------------------------------------------------------------
  // Telemetry Pill & Slim Sparkline
  // ---------------------------------------------------------------------------
  function renderSparkline() {
    const w = sparkCanvas.width;
    const h = sparkCanvas.height;
    sparkCtx.clearRect(0, 0, w, h);

    // Whisper-faint baseline
    sparkCtx.strokeStyle = "rgba(0, 0, 0, 0.05)";
    sparkCtx.lineWidth = 1;
    sparkCtx.beginPath();
    sparkCtx.moveTo(0, h - 1);
    sparkCtx.lineTo(w, h - 1);
    sparkCtx.stroke();

    const drawLine = (arr, color, width) => {
      if (arr.length < 2) return;
      sparkCtx.strokeStyle = color;
      sparkCtx.lineWidth = width;
      sparkCtx.beginPath();
      for (let i = 0; i < arr.length; i++) {
        const x = (i / (MAX_HIST - 1)) * w;
        const norm = Math.max(0, Math.min(1, arr[i] / 100));
        const y = h - 3 - norm * (h - 6);
        if (i === 0) sparkCtx.moveTo(x, y);
        else sparkCtx.lineTo(x, y);
      }
      sparkCtx.stroke();
    };

    drawLine(histWound, "rgba(192, 57, 43, 0.65)", 1.35);
    drawLine(histMetric, "rgba(15, 95, 140, 0.80)", 1.4);
    drawLine(histSparse, "#197a56", 1.6);
  }

  function updateTelemetryUI() {
    const eng = getActiveEngine();
    const tel = eng.getTelemetry();
    const sp = tel.sparseSavedPct;
    reportActivity(100 - sp);

    elSparseReadout.textContent = `${sp.toFixed(0)}% sparse`;
    elSparseReadout.title = `Step ${tel.stepCount} · ${tel.activeCells.toLocaleString()} / ${tel.totalCells.toLocaleString()} cells active`;

    elTelemetryPrimary.textContent = `${sp.toFixed(1)}% compute saved`;
    if (sp >= 70) {
      elTelemetryPill.className = "telemetry-pill state-sparse";
    } else if (sp >= 25) {
      elTelemetryPill.className = "telemetry-pill state-moderate";
    } else {
      elTelemetryPill.className = "telemetry-pill state-dense";
    }

    if (state.mode === "gray_scott") {
      elTelemetrySecondary.textContent = `F ${tel.F.toFixed(4).replace(/^0/, "")} · k ${tel.k.toFixed(4).replace(/^0/, "")}`;
      elTelemetryPill.title = `Gray-Scott ${tel.presetName} · Active ${tel.activeCells}/${tel.totalCells} · Mean v ${tel.meanV.toFixed(3)}`;
    } else if (state.mode === "vortex") {
      elTelemetrySecondary.textContent = `E ${tel.energy.toFixed(3)} · Z ${tel.enstrophy.toFixed(2)}`;
      elTelemetryPill.title = `2D Navier-Stokes ${tel.presetName} · E retention ${tel.energyRetentionPct.toFixed(1)}% · Z retention ${tel.enstrophyRetentionPct.toFixed(1)}% (Kraichnan selective decay)`;
    } else {
      elTelemetrySecondary.textContent = tel.ruleStr;
      elTelemetryPill.title = `Rule ${tel.ruleStr} (#${tel.ruleId}/262,144) · Alive ${tel.aliveCells} (${tel.alivePct.toFixed(1)}%)`;
    }

    histSparse.push(sp);
    if (state.mode === "vortex") {
      // Showcase Kraichnan's 2D Selective Decay: E retention (cobalt) stays high while Z (vermilion) decays!
      histMetric.push(tel.energyRetentionPct);
      histWound.push(tel.enstrophyRetentionPct);
    } else {
      histMetric.push(tel.activityMetric);
      histWound.push(tel.woundMetric);
    }
    if (histSparse.length > MAX_HIST) {
      histSparse.shift();
      histMetric.shift();
      histWound.shift();
    }
    renderSparkline();
  }

  // ---------------------------------------------------------------------------
  // Pointer Interaction (Split Handle + Direct Physics Injection)
  // ---------------------------------------------------------------------------
  function clientToCell(clientX, clientY) {
    const eng = getActiveEngine();
    const rect = canvasFrame.getBoundingClientRect();
    const nx = (clientX - rect.left) / rect.width;
    const ny = (clientY - rect.top) / rect.height;
    return {
      nx: Math.max(0, Math.min(1, nx)),
      ny: Math.max(0, Math.min(1, ny)),
      x: Math.floor(Math.max(0, Math.min(0.9999, nx)) * eng.gridW),
      y: Math.floor(Math.max(0, Math.min(0.9999, ny)) * eng.gridH),
    };
  }

  function applyInteraction(pos, prevPos, altKey) {
    const eng = getActiveEngine();
    const dx = prevPos ? pos.x - prevPos.x : 0;
    const dy = prevPos ? pos.y - prevPos.y : 0;
    const dist = Math.hypot(dx, dy);

    if (prevPos && dist > 1.5 && state.mode !== "rules") {
      const steps = Math.min(12, Math.ceil(dist / 1.5));
      for (let s = 1; s <= steps; s++) {
        const t = s / steps;
        eng.interact(prevPos.x + dx * t, prevPos.y + dy * t, state.brushRadius, dx, dy, altKey);
      }
    } else {
      eng.interact(pos.x, pos.y, state.brushRadius, dx, dy, altKey);
    }
  }

  splitKnob.addEventListener("pointerdown", (e) => {
    e.stopPropagation();
    state.draggingSplit = true;
    splitKnob.setPointerCapture(e.pointerId);
  });

  canvasFrame.addEventListener("pointerdown", (e) => {
    if (state.draggingSplit) return;
    const pos = clientToCell(e.clientX, e.clientY);
    state.lastPointerCell = pos;
    state.prevDragCell = pos;
    state.painting = true;
    canvasFrame.setPointerCapture(e.pointerId);
    applyInteraction(pos, null, e.shiftKey || e.button === 2);
    renderMainCanvas();
  });

  canvasFrame.addEventListener("pointermove", (e) => {
    const pos = clientToCell(e.clientX, e.clientY);
    state.lastPointerCell = pos;
    if (state.draggingSplit) {
      state.splitRatio = Math.max(0.08, Math.min(0.92, pos.nx));
      updateSplitUI();
      renderMainCanvas();
      return;
    }
    if (state.painting) {
      applyInteraction(pos, state.prevDragCell, e.shiftKey);
      state.prevDragCell = pos;
    }
  });

  window.addEventListener("pointerup", () => {
    state.painting = false;
    state.draggingSplit = false;
    state.prevDragCell = null;
  });

  canvasFrame.addEventListener("pointerleave", () => {
    state.lastPointerCell = null;
  });

  // ---------------------------------------------------------------------------
  // Control Wiring
  // ---------------------------------------------------------------------------
  document.querySelectorAll("#view-mode-tabs button").forEach((btn) => {
    btn.addEventListener("click", () => {
      setViewMode(btn.dataset.view);
      renderMainCanvas();
    });
  });

  document.querySelectorAll("#mode-tabs button").forEach((btn) => {
    btn.addEventListener("click", () => switchMode(btn.dataset.mode));
  });

  btnPlayPause.addEventListener("click", () => {
    state.running = !state.running;
    syncPlayIcons();
  });

  function stepCurrentEngine(count) {
    const eng = getActiveEngine();
    const opts = {
      sparseMode: state.sparseMode,
      woundTau: sliderToTau(state.mode, state.tauSliderByMode[state.mode]),
    };
    for (let s = 0; s < count; s++) {
      eng.step(opts);
    }
  }

  btnStepOnce.addEventListener("click", () => {
    state.running = false;
    syncPlayIcons();
    stepCurrentEngine(1);
    updateTelemetryUI();
    renderMainCanvas();
  });

  btnReseed.addEventListener("click", () => {
    const eng = getActiveEngine();
    if (state.mode === "rules") {
      eng.reseed();
    } else {
      eng.reset(eng.presetKey);
    }
    clearHistory();
    updateTelemetryUI();
    renderMainCanvas();
  });

  btnClear.addEventListener("click", () => {
    const eng = getActiveEngine();
    eng.clear();
    clearHistory();
    updateTelemetryUI();
    renderMainCanvas();
  });

  btnRandomRule.addEventListener("click", () => {
    const eng = ensureEngine("rules");
    eng.randomRule();
    clearHistory();
    syncRuleAtlasUI();
    syncPresetHighlight();
    updateTelemetryUI();
    renderMainCanvas();
  });

  elSliderBrush.addEventListener("input", () => {
    state.brushRadius = Number(elSliderBrush.value);
    elValBrush.textContent = String(state.brushRadius);
  });

  elSliderSpeed.addEventListener("input", () => {
    const val = Number(elSliderSpeed.value);
    state.speedByMode[state.mode] = val;
    elValSpeed.textContent = `${val}×`;
  });

  elSliderTau.addEventListener("input", () => {
    const val = Number(elSliderTau.value);
    state.tauSliderByMode[state.mode] = val;
    const tau = sliderToTau(state.mode, val);
    const eng = getActiveEngine();
    eng.woundTau = tau;
    elValTau.textContent = formatTau(state.mode, tau);
    updateDrawerSummary();
  });

  elSliderFeed.addEventListener("input", () => {
    const eng = ensureEngine("gray_scott");
    eng.F = Number(elSliderFeed.value);
    elValFeed.textContent = eng.F.toFixed(4).replace(/^0/, "");
    eng.wakeAll();
  });

  elSliderKill.addEventListener("input", () => {
    const eng = ensureEngine("gray_scott");
    eng.k = Number(elSliderKill.value);
    elValKill.textContent = eng.k.toFixed(4).replace(/^0/, "");
    eng.wakeAll();
  });

  elSliderNu.addEventListener("input", () => {
    const eng = ensureEngine("vortex");
    eng.nu = Number(elSliderNu.value);
    elValNu.textContent = eng.nu.toFixed(4).replace(/^0/, "");
  });

  btnSparse.addEventListener("click", () => {
    state.sparseMode = !state.sparseMode;
    btnSparse.classList.toggle("active", state.sparseMode);
    const eng = getActiveEngine();
    if (!state.sparseMode) eng.wakeAll();
    updateDrawerSummary();
    updateTelemetryUI();
    renderMainCanvas();
  });

  btnExportPng.addEventListener("click", () => {
    const url = demoPng(canvas, renderMainCanvas);
    const a = document.createElement("a");
    a.href = url;
    a.download = `vita_sparse_physics_${state.mode}.png`;
    a.click();
  });

  btnResetPhysics.addEventListener("click", () => {
    state.sparseMode = true;
    state.speedByMode[state.mode] = DEFAULT_SPEED[state.mode];
    state.tauSliderByMode[state.mode] = DEFAULT_TAU_SLIDER[state.mode];
    const eng = getActiveEngine();
    eng.woundTau = sliderToTau(state.mode, state.tauSliderByMode[state.mode]);
    eng.reset(eng.presetKey);
    clearHistory();
    syncDrawerControls();
    syncRuleAtlasUI();
    syncPresetHighlight();
    updateTelemetryUI();
    renderMainCanvas();
  });

  // ---------------------------------------------------------------------------
  // Main 60 FPS Loop
  // ---------------------------------------------------------------------------
  function loop() {
    state.frameTick++;
    if (state.running) {
      const spd = state.speedByMode[state.mode];
      if (state.mode === "rules") {
        // Speed 1 = readable 30 gen/s; Speed 2 = 60 gen/s; Speed 3+ = multi-step/frame
        if (spd === 1) {
          if ((state.frameTick & 1) === 0) {
            stepCurrentEngine(1);
            updateTelemetryUI();
          }
        } else {
          stepCurrentEngine(spd - 1);
          updateTelemetryUI();
        }
      } else {
        stepCurrentEngine(spd);
        updateTelemetryUI();
      }
    }

    renderMainCanvas();
    requestAnimationFrame(loop);
  }

  // Boot
  buildRuleBitButtons();
  syncPlayIcons();
  const initialEng = getActiveEngine();
  syncOffscreenBuffers(initialEng);
  renderPresetPills();
  syncDrawerControls();
  updateSplitUI();
  updateTelemetryUI();
  renderMainCanvas();
  requestAnimationFrame(loop);
})();
