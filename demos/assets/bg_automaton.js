/**
 * VITA Living Automaton Background Canvas Engine
 *
 * Zero-dependency, 60 FPS, full-viewport living cellular automaton substrate
 * tailored for VITA's ultra-minimalist white-paper Distill.pub aesthetic.
 *
 * Modes:
 *   1. "wound"     — VITA Principles #1 & #2: 100% quiescent spotless white
 *                    paper at rest; pointer/pulse injects local prediction-error
 *                    wounds with contractive 3x3 wavelets (rho < 1).
 *   2. "grayscott" — Paper 3 PDE: 2D Gray-Scott reaction-diffusion (9-pt
 *                    isotropic Laplacian) in delicate slate-teal ink wash.
 *   3. "circuit"   — Wolfram W1.5 Self-Healing Wireworld Lattice: rectilinear
 *                    micro-circuit traces with live pulses; dragging severs
 *                    wires and local 3x3 neighbors autonomously regrow them.
 *   4. "ruliology" — Paper 4 262k Life-Like Universe: fast 2D outer-totalistic
 *                    CA (B/S 18-bit rule space) with faint architectural ink.
 *   5. "continuum" — Wolfram W5 + Active Matter Kuramoto Sync: spatial graph of
 *                    coupled phase oscillators with delicate micro-vectors.
 *
 * Works via <script src="./assets/bg_automaton.js"> on file:// & GitHub Pages,
 * and via require("./bg_automaton.js") in Node.js for headless verification.
 */
(function (root) {
  "use strict";

  const MODES = ["wound", "grayscott", "circuit", "ruliology", "continuum"];

  // Distill.pub White-Paper Palette (RGB 0..255)
  const COL_PAPER = [255, 255, 255];
  const COL_INK = [24, 28, 34];        // #181c22
  const COL_SLATE = [92, 100, 112];    // #5c6470
  const COL_TEAL = [15, 95, 140];      // #0f5f8c
  const COL_EMERALD = [25, 122, 86];   // #197a56
  const COL_VERMILION = [192, 57, 43]; // #c0392b

  // Paper 3 Gray-Scott Reaction-Diffusion Presets (Karl Sims / VITA Paper 3)
  const GRAYSCOTT_PRESETS = [
    { name: "Mitosis (F=0.0367, k=0.0649)", F: 0.0367, k: 0.0649 },
    { name: "Maze (F=0.0290, k=0.0570)",    F: 0.0290, k: 0.0570 },
    { name: "Coral (F=0.0545, k=0.0620)",   F: 0.0545, k: 0.0620 },
    { name: "Solitons (F=0.0300, k=0.0620)",F: 0.0300, k: 0.0620 },
  ];

  // Paper 4 262,144-Rule Outer-Totalistic Presets
  const RULIOLOGY_PRESETS = [
    { name: "Life B3/S23",          bMask: (1 << 3), sMask: (1 << 2) | (1 << 3) },
    { name: "HighLife B36/S23",     bMask: (1 << 3) | (1 << 6), sMask: (1 << 2) | (1 << 3) },
    { name: "Day&Night B3678/S34678", bMask: (1 << 3) | (1 << 6) | (1 << 7) | (1 << 8), sMask: (1 << 3) | (1 << 4) | (1 << 6) | (1 << 7) | (1 << 8) },
    { name: "Morley B368/S245",     bMask: (1 << 3) | (1 << 6) | (1 << 8), sMask: (1 << 2) | (1 << 4) | (1 << 5) },
    { name: "Seeds B2/S",           bMask: (1 << 2), sMask: 0 },
    { name: "Anneal B4678/S35678",  bMask: (1 << 4) | (1 << 6) | (1 << 7) | (1 << 8), sMask: (1 << 3) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) },
  ];

  // Wolfram W5 + Kuramoto Continuum Coupling Regimes
  const CONTINUUM_PRESETS = [
    { name: "Sync Wave (K=0.26)",       K: 0.26, alpha: 0.0,  omegaBase: 0.032, omegaSpread: 0.010 },
    { name: "Spiral Chimera (α=0.45)",  K: 0.20, alpha: 0.45, omegaBase: 0.038, omegaSpread: 0.014 },
    { name: "Tight Crystal (K=0.42)",   K: 0.42, alpha: 0.0,  omegaBase: 0.024, omegaSpread: 0.006 },
  ];

  // Wireworld cell states
  const WW_EMPTY = 0;
  const WW_CONDUCTOR = 1;
  const WW_HEAD = 2;
  const WW_TAIL = 3;

  // Canonical Ruliology patterns (centered around [0, 0])
  const GLIDERS = [
    [[-1, 0], [0, 1], [1, -1], [1, 0], [1, 1]],   // SE
    [[-1, 0], [0, -1], [1, -1], [1, 0], [1, 1]],  // SW
    [[-1, -1], [-1, 0], [-1, 1], [0, 1], [1, 0]], // NE
    [[-1, -1], [-1, 0], [-1, 1], [0, -1], [1, 0]],// NW
  ];

  // Lightweight Spaceship (LWSS, period-4 orthogonal spaceship, East & West)
  const LWSS_EAST = [
    [-1, -2], [-1, 1],
    [0, 2],
    [1, -2], [1, 2],
    [2, -1], [2, 0], [2, 1], [2, 2],
  ];
  const LWSS_WEST = [
    [-1, 2], [-1, -1],
    [0, -2],
    [1, 2], [1, -2],
    [2, 1], [2, 0], [2, -1], [2, -2],
  ];

  // R-Pentomino (classic methuselah)
  const R_PENTOMINO = [[-1, 0], [-1, 1], [0, -1], [0, 0], [1, 0]];

  // Canonical 48-cell Period-3 Pulsar (4-fold symmetric)
  const PULSAR = (function () {
    const q = [
      [1, 2], [1, 3], [1, 4],
      [2, 1], [3, 1], [4, 1],
      [2, 6], [3, 6], [4, 6],
      [6, 2], [6, 3], [6, 4],
    ];
    const out = [];
    for (let i = 0; i < q.length; i++) {
      const r = q[i][0];
      const c = q[i][1];
      out.push([r, c], [r, -c], [-r, c], [-r, -c]);
    }
    return out;
  })();

  const MAX_WOUND_SEEDS = 8;
  const MAX_TRACES = 16;
  const TRACE_COLORS = [COL_TEAL, COL_EMERALD, COL_VERMILION, COL_INK];
  const TWO_PI = Math.PI * 2;

  function parseTraceKind(kind) {
    if (kind === "emerald" || kind === "ok") return 1;
    if (kind === "vermilion" || kind === "danger" || kind === "wound") return 2;
    if (kind === "ink" || kind === "slate") return 3;
    return 0; // default "teal"
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function isValidMode(m) {
    return (
      m === "wound" ||
      m === "grayscott" ||
      m === "circuit" ||
      m === "ruliology" ||
      m === "continuum"
    );
  }

  function formatBSRule(bMask, sMask) {
    let b = "";
    let s = "";
    for (let k = 0; k <= 8; k++) {
      if ((bMask >> k) & 1) b += String(k);
      if ((sMask >> k) & 1) s += String(k);
    }
    return "B" + b + "/S" + s;
  }

  // Fast deterministic xorshift32 PRNG (zero allocations)
  function createRng(seed) {
    let s = (seed >>> 0) || 0x9e3779b9;
    return function next() {
      s ^= s << 13;
      s ^= s >>> 17;
      s ^= s << 5;
      return (s >>> 0) / 4294967296;
    };
  }

  // Blend RGB color `col` onto white paper by alpha `a` in [0, 1]
  function writeBlendWhite(px, p, col, a) {
    const t = a < 0 ? 0 : a > 1 ? 1 : a;
    const inv = 1 - t;
    px[p]     = (255 * inv + col[0] * t) | 0;
    px[p + 1] = (255 * inv + col[1] * t) | 0;
    px[p + 2] = (255 * inv + col[2] * t) | 0;
    px[p + 3] = 255;
  }

  // Unified VITA Distill X-Ray colormap (matches demos/index.html renderOrganism):
  // ice-blue (#dbeafe) -> academic teal (#0f5f8c) -> vermilion (#cd3e30)
  function writeXrayHeat(px, p, heat, intensity) {
    const t = heat < 0 ? 0 : heat > 1 ? 1 : heat;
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
    const a = intensity < 0 ? 0 : intensity > 1 ? 1 : intensity;
    const inv = 1 - a;
    px[p]     = (255 * inv + r * a) | 0;
    px[p + 1] = (255 * inv + g * a) | 0;
    px[p + 2] = (255 * inv + b * a) | 0;
    px[p + 3] = 255;
  }

  // =========================================================================
  // Core DOM-Free 5-Mode Automaton Engine
  // =========================================================================
  class AutomatonEngine {
    constructor(gridW, gridH, initialMode) {
      this.gridW = Math.max(8, gridW | 0);
      this.gridH = Math.max(8, gridH | 0);
      this.nCells = this.gridW * this.gridH;
      this.mode = isValidMode(initialMode) ? initialMode : "wound";
      this.xray = false;
      this.h10Brake = true;
      this.zenMode = false;
      this.opacityScale = 1.0;
      this.steps = 0;

      this._rng = createRng(0x56495441 ^ (this.gridW * 73856093) ^ (this.gridH * 19349663));

      // Presets & rule state
      this._gsPresetIdx = 0;
      this._rulPresetIdx = 0;
      this._rulBMask = RULIOLOGY_PRESETS[0].bMask;
      this._rulSMask = RULIOLOGY_PRESETS[0].sMask;
      this._rulName = RULIOLOGY_PRESETS[0].name;
      this._rulCoolTicks = 0;
      this._rulStampIdx = 0;
      this._contPresetIdx = 0;

      // Active-compute telemetry (updated every step)
      this._activeCells = 0;
      this._quiescentPct = 100.0;
      this._dirty = true; // indicates visual pixel buffer needs redraw

      // Circuit telemetry
      this._circuitBlueprintCount = 0;
      this._circuitIntactCount = 0;
      this._circuitSeveredCount = 0;

      // Continuum telemetry
      this._orderParam = 1.0;

      // Shared contractive cellular trace layer (emitTrace across all 5 modes; 0% CPU when idle!)
      this._trField = new Float32Array(this.nCells);
      this._trFieldNext = new Float32Array(this.nCells);
      this._trColor = new Uint8Array(this.nCells);
      this._trX0 = new Float32Array(MAX_TRACES);
      this._trY0 = new Float32Array(MAX_TRACES);
      this._trEX = new Float32Array(MAX_TRACES);
      this._trEY = new Float32Array(MAX_TRACES);
      this._trX1 = new Float32Array(MAX_TRACES);
      this._trY1 = new Float32Array(MAX_TRACES);
      this._trLegFrac = new Float32Array(MAX_TRACES);
      this._trT = new Float32Array(MAX_TRACES);
      this._trSpeed = new Float32Array(MAX_TRACES);
      this._trActive = new Uint8Array(MAX_TRACES);
      this._trKind = new Uint8Array(MAX_TRACES);
      this._trMidMark = new Uint8Array(MAX_TRACES);
      this._trCursor = 0;
      this._trHasEnergy = false;
      this._trActiveCount = 0;

      // Lazy substrate storage (allocated once per grid size, reused smoothly)
      this._woundReady = false;
      this._gsReady = false;
      this._circuitReady = false;
      this._rulReady = false;
      this._contReady = false;

      this._ensureModeReady(this.mode);
    }

    _getVisualGain() {
      return this.opacityScale * (this.zenMode ? 2.0 : 1.0);
    }

    _ensureModeReady(mode) {
      if (mode === "wound" && !this._woundReady) this._initWound();
      else if (mode === "grayscott" && !this._gsReady) this._initGrayScott();
      else if (mode === "circuit" && !this._circuitReady) this._initCircuit();
      else if (mode === "ruliology" && !this._rulReady) this._initRuliology();
      else if (mode === "continuum" && !this._contReady) this._initContinuum();
    }

    // -----------------------------------------------------------------------
    // Mode 1: "wound" — Quiescent Spotless White Paper + Contractive Wavelets
    // -----------------------------------------------------------------------
    _initWound() {
      const N = this.nCells;
      if (!this._wU || this._wU.length !== N) {
        this._wU = new Float32Array(N);
        this._wUPrev = new Float32Array(N);
        this._wUNext = new Float32Array(N);
        this._wWound = new Float32Array(N);
        this._wActive = new Uint8Array(N);
        this._wActiveNext = new Uint8Array(N);
        this._wSeedX = new Float32Array(MAX_WOUND_SEEDS);
        this._wSeedY = new Float32Array(MAX_WOUND_SEEDS);
        this._wSeedTtl = new Int16Array(MAX_WOUND_SEEDS);
        this._wSeedPhase = new Float32Array(MAX_WOUND_SEEDS);
        this._wSeedStr = new Float32Array(MAX_WOUND_SEEDS);
        this._wSeedCursor = 0;
      }
      this._resetWound();
      this._woundReady = true;
    }

    _resetWound() {
      this._wU.fill(0);
      this._wUPrev.fill(0);
      this._wUNext.fill(0);
      this._wWound.fill(0);
      this._wActive.fill(0);
      this._wActiveNext.fill(0);
      this._wSeedTtl.fill(0);
      this._wHasActive = false;
      this._wActiveCount = 0;
      if (this.mode === "wound") {
        this._activeCells = 0;
        this._quiescentPct = 100.0;
      }
      this._dirty = true;
    }

    _addWoundSeed(gx, gy, strength) {
      const idx = this._wSeedCursor;
      this._wSeedCursor = (idx + 1) % MAX_WOUND_SEEDS;
      this._wSeedX[idx] = gx;
      this._wSeedY[idx] = gy;
      this._wSeedTtl[idx] = 38;
      this._wSeedPhase[idx] = 0;
      this._wSeedStr[idx] = clamp(strength || 1.0, 0.2, 1.5);
      this._wHasActive = true;
    }

    _injectWoundImpulse(gx, gy, radius, strength, dropSeed) {
      const W = this.gridW;
      const H = this.gridH;
      const r = clamp(radius, 1.5, Math.max(W, H) * 0.45);
      const rCeil = Math.ceil(r) + 1;
      const cx = Math.round(gx);
      const cy = Math.round(gy);
      const y0 = Math.max(1, cy - rCeil);
      const y1 = Math.min(H - 2, cy + rCeil);
      const x0 = Math.max(1, cx - rCeil);
      const x1 = Math.min(W - 2, cx + rCeil);
      const inv2Sig2 = 1.0 / (2.0 * Math.max(0.75, r * 0.42) * Math.max(0.75, r * 0.42));
      const amp = clamp(strength, -1.5, 1.5);

      const u = this._wU;
      const uPrev = this._wUPrev;
      const wound = this._wWound;
      const active = this._wActive;

      for (let y = y0; y <= y1; y++) {
        const dy = y - gy;
        const row = y * W;
        for (let x = x0; x <= x1; x++) {
          const dx = x - gx;
          const d2 = dx * dx + dy * dy;
          if (d2 > (r + 1) * (r + 1)) continue;
          const g = Math.exp(-d2 * inv2Sig2);
          if (g < 0.015) continue;
          const i = row + x;
          // Crisp ring-ripple impulse (Gaussian center + slight outward velocity)
          const delta = amp * g * 0.72;
          u[i] = clamp(u[i] + delta, -1.35, 1.35);
          uPrev[i] = clamp(uPrev[i] + delta * 0.35, -1.35, 1.35);
          const wVal = Math.abs(amp) * g * 1.15;
          if (wVal > wound[i]) wound[i] = Math.min(1.4, wVal);
          active[i] = 1;
          // Wake immediate 3x3 neighborhood
          active[i - 1] = 1;
          active[i + 1] = 1;
          active[i - W] = 1;
          active[i + W] = 1;
        }
      }

      if (dropSeed) {
        this._addWoundSeed(gx, gy, Math.abs(amp));
      }
      this._wHasActive = true;
      this._dirty = true;
    }

    _stepWound() {
      const W = this.gridW;
      const H = this.gridH;
      const N = this.nCells;

      // Advance any active brief click seed attractors
      let anySeed = false;
      for (let s = 0; s < MAX_WOUND_SEEDS; s++) {
        const ttl = this._wSeedTtl[s];
        if (ttl > 0) {
          anySeed = true;
          this._wSeedTtl[s] = ttl - 1;
          this._wSeedPhase[s] += 0.42;
          const env = (ttl / 38.0) * this._wSeedStr[s];
          const pulse = Math.sin(this._wSeedPhase[s]) * env * 0.42;
          if (Math.abs(pulse) > 0.02) {
            this._injectWoundImpulse(this._wSeedX[s], this._wSeedY[s], 2.4, pulse, false);
          }
        }
      }

      // If H10 boundary brake is OFF and canvas is dead quiet, spontaneously nucleate living overgrowth!
      if (!this.h10Brake && !this._wHasActive) {
        this._injectWoundImpulse(W * 0.25, H * 0.35, 3.2, 0.95, false);
        this._injectWoundImpulse(W * 0.75, H * 0.65, 3.2, -0.95, false);
        this._injectWoundImpulse(W * 0.50, H * 0.50, 3.0, 0.85, false);
      }

      // Genuine 0% compute when quiescent!
      if (!this._wHasActive && !anySeed) {
        this._wActiveCount = 0;
        this._activeCells = 0;
        this._quiescentPct = 100.0;
        return;
      }

      const u = this._wU;
      const uPrev = this._wUPrev;
      const uNext = this._wUNext;
      const wound = this._wWound;
      const active = this._wActive;
      const activeNext = this._wActiveNext;

      activeNext.fill(0);

      const brake = this.h10Brake;
      // Contractive regime (rho < 1) vs H10 knockout overgrowth (excitable gain!)
      const c2 = brake ? 0.33 : 0.37;
      const damp = brake ? 0.895 : 0.986;
      const rest = brake ? 0.058 : 0.002;
      const woundDecay = brake ? 0.905 : 0.965;

      let activeCount = 0;

      for (let y = 1; y < H - 1; y++) {
        const row = y * W;
        for (let x = 1; x < W - 1; x++) {
          const i = row + x;
          if (active[i] === 0) {
            uNext[i] = 0;
            continue;
          }

          const ui = u[i];
          const lap =
            0.2 * (u[i - 1] + u[i + 1] + u[i - W] + u[i + W]) +
            0.05 * (u[i - W - 1] + u[i - W + 1] + u[i + W - 1] + u[i + W + 1]) -
            ui;

          const vel = (ui - uPrev[i]) * damp;
          let nxt = ui + vel + c2 * lap - rest * ui;

          if (!brake) {
            // H10 brake knocked out: self-exciting cubic reaction gain -> living standing/travelling overgrowth
            nxt += 0.088 * ui * (1.0 - 1.15 * ui * ui);
            // Tiny symmetry-breaking drift near wavefronts
            if (Math.abs(lap) > 0.06) {
              nxt += 0.015 * Math.sin((x * 0.27 + y * 0.23 + this.steps * 0.08));
            }
          }

          if (nxt > 1.35) nxt = 1.35;
          else if (nxt < -1.35) nxt = -1.35;

          const diff = Math.abs(nxt - ui);
          const absN = Math.abs(nxt);
          let wVal = wound[i] * woundDecay;
          const localErr = diff * 2.6 + absN * 0.55;
          if (localErr > wVal) wVal = localErr > 1.35 ? 1.35 : localErr;

          // Quiescence snap-to-zero strictly when H10 contractive brake is ON
          if (brake && absN < 0.0032 && diff < 0.0020 && wVal < 0.008) {
            uNext[i] = 0;
            u[i] = 0;
            wound[i] = 0;
          } else {
            uNext[i] = nxt;
            wound[i] = wVal;
            activeCount++;
            // Wake strictly local 3x3 neighborhood
            activeNext[i] = 1;
            activeNext[i - 1] = 1;
            activeNext[i + 1] = 1;
            activeNext[i - W] = 1;
            activeNext[i + W] = 1;
            activeNext[i - W - 1] = 1;
            activeNext[i - W + 1] = 1;
            activeNext[i + W - 1] = 1;
            activeNext[i + W + 1] = 1;
          }
        }
      }

      // Clear border ring cleanly (absorbing boundary)
      for (let x = 0; x < W; x++) {
        uNext[x] = 0;
        uNext[(H - 1) * W + x] = 0;
        wound[x] = 0;
        wound[(H - 1) * W + x] = 0;
      }
      for (let y = 0; y < H; y++) {
        uNext[y * W] = 0;
        uNext[y * W + (W - 1)] = 0;
        wound[y * W] = 0;
        wound[y * W + (W - 1)] = 0;
      }

      // Rotate wave buffers (zero allocations!)
      this._wUPrev = u;
      this._wU = uNext;
      this._wUNext = uPrev;
      this._wActive = activeNext;
      this._wActiveNext = active;

      this._wActiveCount = activeCount;
      this._wHasActive = activeCount > 0 || anySeed;
      this._activeCells = activeCount;
      this._quiescentPct = ((N - activeCount) / N) * 100.0;
      this._dirty = true;
    }

    // -----------------------------------------------------------------------
    // Mode 2: "grayscott" — Paper 3 2D Gray-Scott Reaction-Diffusion PDE
    // -----------------------------------------------------------------------
    _initGrayScott() {
      const N = this.nCells;
      if (!this._gsU || this._gsU.length !== N) {
        this._gsU = new Float32Array(N);
        this._gsV = new Float32Array(N);
        this._gsUNext = new Float32Array(N);
        this._gsVNext = new Float32Array(N);
        this._gsWound = new Float32Array(N);
      }
      this._resetGrayScott();
      this._gsReady = true;
    }

    _seedGrayScottCluster(cx, cy, radius) {
      const W = this.gridW;
      const H = this.gridH;
      const r = clamp(radius, 2, Math.max(W, H) * 0.35);
      const r2 = r * r;
      const y0 = Math.max(1, Math.floor(cy - r));
      const y1 = Math.min(H - 2, Math.ceil(cy + r));
      const x0 = Math.max(1, Math.floor(cx - r));
      const x1 = Math.min(W - 2, Math.ceil(cx + r));
      const u = this._gsU;
      const v = this._gsV;
      const wound = this._gsWound;
      const rng = this._rng;

      for (let y = y0; y <= y1; y++) {
        const dy = y - cy;
        const row = y * W;
        for (let x = x0; x <= x1; x++) {
          const dx = x - cx;
          if (dx * dx + dy * dy <= r2) {
            const i = row + x;
            u[i] = 0.48 + (rng() - 0.5) * 0.08;
            v[i] = 0.28 + rng() * 0.14;
            wound[i] = 0.85;
          }
        }
      }
      this._dirty = true;
    }

    _seedGrayScottRing(cx, cy, radius) {
      const W = this.gridW;
      const H = this.gridH;
      const r = clamp(radius, 3.0, Math.min(W, H) * 0.17);
      const outer = Math.ceil(r * 1.18 + 2);
      const y0 = Math.max(1, Math.floor(cy - outer));
      const y1 = Math.min(H - 2, Math.ceil(cy + outer));
      const x0 = Math.max(1, Math.floor(cx - outer));
      const x1 = Math.min(W - 2, Math.ceil(cx + outer));
      const u = this._gsU;
      const v = this._gsV;
      const wound = this._gsWound;

      for (let y = y0; y <= y1; y++) {
        const dy = y - cy;
        const row = y * W;
        for (let x = x0; x <= x1; x++) {
          const dx = x - cx;
          const d = Math.hypot(dx, dy);
          const ang = Math.atan2(dy, dx);
          // Crisp 6-fold symmetric catalyst ring + centered nucleus
          const rMod = r * (1.0 + 0.08 * Math.cos(6.0 * ang));
          const ringDist = Math.abs(d - rMod);
          if (ringDist <= 1.15 || d <= 1.25) {
            const i = row + x;
            u[i] = 0.44;
            v[i] = 0.34;
            wound[i] = 0.95;
          }
        }
      }
      this._dirty = true;
    }

    _resetGrayScott() {
      this._gsU.fill(1.0);
      this._gsV.fill(0.0);
      this._gsUNext.fill(1.0);
      this._gsVNext.fill(0.0);
      this._gsWound.fill(0.0);

      const W = this.gridW;
      const H = this.gridH;
      const r = Math.max(2.2, Math.min(W, H) * 0.042);

      // Quiet organic peripheral clusters so foreground page center stays airy
      this._seedGrayScottCluster(W * 0.14, H * 0.22, r);
      this._seedGrayScottCluster(W * 0.86, H * 0.20, r);
      this._seedGrayScottCluster(W * 0.82, H * 0.78, r * 1.15);
      this._seedGrayScottCluster(W * 0.18, H * 0.80, r);
      this._seedGrayScottCluster(W * 0.52, H * 0.88, r * 0.9);

      // Pre-evolve quietly so coral/mitosis fronds look immediately refined on load
      const savedBrake = this.h10Brake;
      this.h10Brake = true;
      for (let k = 0; k < 48; k++) {
        this._stepGrayScottSub();
      }
      this.h10Brake = savedBrake;
      this._recomputeGrayScottStats();
      this._dirty = true;
    }

    _stepGrayScottSub() {
      const W = this.gridW;
      const H = this.gridH;
      const u = this._gsU;
      const v = this._gsV;
      const uNext = this._gsUNext;
      const vNext = this._gsVNext;
      const wound = this._gsWound;

      const preset = GRAYSCOTT_PRESETS[this._gsPresetIdx];
      const brake = this.h10Brake;
      // Canonical Karl Sims / Paper 3 Gray-Scott with 9-pt isotropic stencil
      // dt = 0.88 keeps spectral radius strictly stable (< 1.41 < 2.0) with zero ringing
      const Du = 1.0;
      const Dv = 0.5;
      const dt = 0.88;
      const F = brake ? preset.F : 0.042;
      const k = brake ? preset.k : 0.0595;

      for (let y = 0; y < H; y++) {
        const yUp = (y === 0 ? H - 1 : y - 1) * W;
        const yMid = y * W;
        const yDn = (y === H - 1 ? 0 : y + 1) * W;
        for (let x = 0; x < W; x++) {
          const xL = x === 0 ? W - 1 : x - 1;
          const xR = x === W - 1 ? 0 : x + 1;
          const i = yMid + x;

          const ui = u[i];
          const vi = v[i];

          const lapU =
            0.2 * (u[yMid + xL] + u[yMid + xR] + u[yUp + x] + u[yDn + x]) +
            0.05 * (u[yUp + xL] + u[yUp + xR] + u[yDn + xL] + u[yDn + xR]) -
            ui;

          const lapV =
            0.2 * (v[yMid + xL] + v[yMid + xR] + v[yUp + x] + v[yDn + x]) +
            0.05 * (v[yUp + xL] + v[yUp + xR] + v[yDn + xL] + v[yDn + xR]) -
            vi;

          const uvv = ui * vi * vi;
          const du = Du * lapU - uvv + F * (1.0 - ui);
          const dv = Dv * lapV + uvv - (F + k) * vi;

          let nu = ui + du * dt;
          let nv = vi + dv * dt;
          if (nu < 0) nu = 0; else if (nu > 1) nu = 1;
          if (nv < 0) nv = 0; else if (nv > 1) nv = 1;

          uNext[i] = nu;
          vNext[i] = nv;

          const rate = (Math.abs(du) + Math.abs(dv)) * 18.0;
          const dec = wound[i] * 0.90;
          wound[i] = rate > dec ? (rate > 1.0 ? 1.0 : rate) : dec;
        }
      }

      this._gsU = uNext;
      this._gsV = vNext;
      this._gsUNext = u;
      this._gsVNext = v;
    }

    _recomputeGrayScottStats() {
      const N = this.nCells;
      const wound = this._gsWound;
      const v = this._gsV;
      let active = 0;
      for (let i = 0; i < N; i++) {
        if (wound[i] > 0.045 || v[i] > 0.14) active++;
      }
      this._activeCells = active;
      this._quiescentPct = ((N - active) / N) * 100.0;
    }

    _stepGrayScott() {
      // Advance 2 PDE substeps per step() call for rich organic motion
      this._stepGrayScottSub();
      this._stepGrayScottSub();
      this._recomputeGrayScottStats();
      this._dirty = true;
    }

    // -----------------------------------------------------------------------
    // Mode 3: "circuit" — Wolfram W1.5 Self-Healing Wireworld Lattice
    // -----------------------------------------------------------------------
    _initCircuit() {
      const N = this.nCells;
      if (!this._ccBlue || this._ccBlue.length !== N) {
        this._ccBlue = new Uint8Array(N);
        this._ccState = new Uint8Array(N);
        this._ccStateNext = new Uint8Array(N);
        this._ccWound = new Float32Array(N);
        this._ccHealTimer = new Uint8Array(N);
        this._ccPulseAge = new Uint8Array(N);
      }
      this._buildCircuitLayout();
      this._circuitReady = true;
    }

    _buildCircuitLayout() {
      const W = this.gridW;
      const H = this.gridH;
      const blue = this._ccBlue;
      const state = this._ccState;
      const wound = this._ccWound;
      const healTimer = this._ccHealTimer;

      blue.fill(0);
      state.fill(WW_EMPTY);
      wound.fill(0);
      healTimer.fill(0);

      // Helper: draw 1-cell Manhattan segment
      const drawH = (y, x0, x1) => {
        if (y < 2 || y >= H - 2) return;
        const a = Math.max(2, Math.min(x0, x1));
        const b = Math.min(W - 3, Math.max(x0, x1));
        const row = y * W;
        for (let x = a; x <= b; x++) blue[row + x] = 1;
      };
      const drawV = (x, y0, y1) => {
        if (x < 2 || x >= W - 2) return;
        const a = Math.max(2, Math.min(y0, y1));
        const b = Math.min(H - 3, Math.max(y0, y1));
        for (let y = a; y <= b; y++) blue[y * W + x] = 1;
      };
      const drawRect = (x0, y0, x1, y1) => {
        drawH(y0, x0, x1);
        drawH(y1, x0, x1);
        drawV(x0, y0, y1);
        drawV(x1, y0, y1);
      };

      // Architectural wafer grid: spaced loops & T-junction buses (avoiding 4-way + blocks!)
      const padX = Math.max(3, Math.round(W * 0.06));
      const padY = Math.max(3, Math.round(H * 0.08));
      const midY = Math.round(H * 0.5);
      const midX = Math.round(W * 0.5);

      // Outer architectural perimeter bus loop (anchors surviving neighbors everywhere)
      drawRect(padX, padY, W - 1 - padX, H - 1 - padY);

      // Inner horizontal spine passing cleanly through center (guarantees central traces!)
      const topBusY = Math.max(padY + 5, Math.round(H * 0.27));
      const botBusY = Math.min(H - 1 - padY - 5, Math.round(H * 0.73));
      if (botBusY - topBusY >= 8) {
        drawH(topBusY, padX, W - 1 - padX);
        drawH(botBusY, padX, W - 1 - padX);
      }
      // Central horizontal bus + vertical spurs (staggered T-junctions, ZERO 4-way '+' crosses!)
      drawH(midY, padX, W - 1 - padX);

      // Staggered vertical risers connecting top/mid/bottom buses with T-junction offsets >= 4 cells
      const nCols = Math.max(3, Math.min(7, Math.floor(W / 24)));
      const spanX = (W - 2 * padX);
      for (let c = 1; c < nCols; c++) {
        const vxTop = Math.round(padX + (spanX * c) / nCols);
        const vxBot = clamp(vxTop + 4, padX + 4, W - 1 - padX - 4);
        // Upper segment (T-junctions on top outer and topBus / midY)
        if (c % 2 === 1) {
          drawV(vxTop, padY, midY);
        } else if (botBusY - topBusY >= 8) {
          drawV(vxTop, topBusY, botBusY);
        } else {
          drawV(vxTop, padY, midY);
        }
        // Lower staggered segment (avoids 4-way cross at midY!)
        if (vxBot !== vxTop) {
          drawV(vxBot, midY, H - 1 - padY);
        }
      }

      // Central vertical trace slightly offset from midX T-junctions for clean center connectivity
      if (H >= 18 && W >= 24) {
        const cLeft = clamp(midX - Math.max(4, Math.round(W * 0.12)), padX + 4, midX - 3);
        const cRight = clamp(midX + Math.max(4, Math.round(W * 0.12)), midX + 3, W - 1 - padX - 4);
        const cTop = clamp(midY - Math.max(3, Math.round(H * 0.14)), padY + 3, midY - 3);
        const cBot = clamp(midY + Math.max(3, Math.round(H * 0.14)), midY + 3, H - 1 - padY - 3);
        // Clean inner rectangular micro-loop straddling the center!
        if (cRight - cLeft >= 6 && cBot - cTop >= 6) {
          drawRect(cLeft, cTop, cRight, cBot);
        }
      }

      // Copy blueprint into living conductors & count blueprint cells
      let bpCount = 0;
      for (let i = 0; i < this.nCells; i++) {
        if (blue[i] === 1) {
          state[i] = WW_CONDUCTOR;
          bpCount++;
        }
      }
      this._circuitBlueprintCount = bpCount;
      this._circuitIntactCount = bpCount;
      this._circuitSeveredCount = 0;

      // Seed initial living Wireworld logic pulses along perimeter & center traces
      this._seedCircuitPulseNear(padX + 4, padY, 1, 0);
      this._seedCircuitPulseNear(W - 1 - padX - 4, H - 1 - padY, -1, 0);
      this._seedCircuitPulseNear(midX, midY, 1, 0);
      if (botBusY - topBusY >= 8) {
        this._seedCircuitPulseNear(Math.round(W * 0.3), topBusY, 1, 0);
        this._seedCircuitPulseNear(Math.round(W * 0.7), botBusY, -1, 0);
      }

      this._recomputeCircuitStats();
      this._dirty = true;
    }

    _seedCircuitPulseNear(gx, gy, dirX, dirY) {
      const W = this.gridW;
      const H = this.gridH;
      const state = this._ccState;
      const cx = clamp(Math.round(gx), 1, W - 2);
      const cy = clamp(Math.round(gy), 1, H - 2);

      // Spiral search for nearest intact conductor cell
      let bestI = -1;
      let bestD2 = 1e9;
      const maxR = Math.min(18, Math.max(W, H) >> 1);
      for (let dy = -maxR; dy <= maxR; dy++) {
        const y = cy + dy;
        if (y < 1 || y >= H - 1) continue;
        const row = y * W;
        for (let dx = -maxR; dx <= maxR; dx++) {
          const x = cx + dx;
          if (x < 1 || x >= W - 1) continue;
          const i = row + x;
          if (state[i] === WW_CONDUCTOR) {
            const d2 = dx * dx + dy * dy;
            if (d2 < bestD2) {
              bestD2 = d2;
              bestI = i;
            }
          }
        }
      }
      if (bestI < 0) return false;

      // Place HEAD at bestI, and TAIL at one adjacent conductor to give clean directionality
      state[bestI] = WW_HEAD;
      const bx = bestI % W;
      const by = (bestI / W) | 0;
      const preferred = [
        [bx - dirX, by - dirY],
        [bx - 1, by],
        [bx + 1, by],
        [bx, by - 1],
        [bx, by + 1],
      ];
      for (let k = 0; k < preferred.length; k++) {
        const tx = preferred[k][0];
        const ty = preferred[k][1];
        if (tx >= 1 && tx < W - 1 && ty >= 1 && ty < H - 1) {
          const ti = ty * W + tx;
          if (state[ti] === WW_CONDUCTOR) {
            state[ti] = WW_TAIL;
            break;
          }
        }
      }
      this._dirty = true;
      return true;
    }

    _fireCircuitBurst(gx, gy, radius) {
      const W = this.gridW;
      const H = this.gridH;
      const state = this._ccState;
      const wound = this._ccWound;
      const cx = clamp(Math.round(gx), 1, W - 2);
      const cy = clamp(Math.round(gy), 1, H - 2);
      const maxR = clamp(Math.ceil(radius || 8), 4, 22);

      // Find up to 3 spaced intact conductors near (cx, cy) and launch bidirectional Wireworld bursts
      let fired = 0;
      const chosenX0 = -999, chosenY0 = -999;
      let cx1 = chosenX0, cy1 = chosenY0;
      let cx2 = chosenX0, cy2 = chosenY0;

      for (let ring = 0; ring <= maxR && fired < 3; ring++) {
        for (let dy = -ring; dy <= ring && fired < 3; dy++) {
          const y = cy + dy;
          if (y < 2 || y >= H - 2) continue;
          const row = y * W;
          for (let dx = -ring; dx <= ring && fired < 3; dx++) {
            if (Math.abs(dx) !== ring && Math.abs(dy) !== ring) continue;
            const x = cx + dx;
            if (x < 2 || x >= W - 2) continue;
            const i = row + x;
            if (state[i] !== WW_CONDUCTOR) continue;
            if (fired >= 1 && (dx - cx1) * (dx - cx1) + (dy - cy1) * (dy - cy1) < 20) continue;
            if (fired >= 2 && (dx - cx2) * (dx - cx2) + (dy - cy2) * (dy - cy2) < 20) continue;

            // Place TAIL at impact cell and HEAD on flanking conductor neighbors -> crisp twin outward pulses!
            let launchedNbrs = 0;
            if (state[i - 1] === WW_CONDUCTOR) { state[i - 1] = WW_HEAD; launchedNbrs++; }
            if (state[i + 1] === WW_CONDUCTOR) { state[i + 1] = WW_HEAD; launchedNbrs++; }
            if (launchedNbrs < 2 && state[i - W] === WW_CONDUCTOR) { state[i - W] = WW_HEAD; launchedNbrs++; }
            if (launchedNbrs < 2 && state[i + W] === WW_CONDUCTOR) { state[i + W] = WW_HEAD; launchedNbrs++; }
            if (launchedNbrs > 0) {
              state[i] = WW_TAIL;
              wound[i] = Math.max(wound[i], 0.42);
              if (fired === 0) { cx1 = dx; cy1 = dy; }
              else if (fired === 1) { cx2 = dx; cy2 = dy; }
              fired++;
            }
          }
        }
      }

      if (fired === 0) {
        this._seedCircuitPulseNear(gx, gy, 1, 0);
      } else {
        this._recomputeCircuitStats();
        this._dirty = true;
      }
      return fired;
    }

    _severCircuit(gx, gy, radius) {
      const W = this.gridW;
      const H = this.gridH;
      const r = clamp(radius, 1.5, Math.max(W, H) * 0.35);
      const r2 = r * r;
      const y0 = Math.max(1, Math.floor(gy - r));
      const y1 = Math.min(H - 2, Math.ceil(gy + r));
      const x0 = Math.max(1, Math.floor(gx - r));
      const x1 = Math.min(W - 2, Math.ceil(gx + r));

      const state = this._ccState;
      const blue = this._ccBlue;
      const wound = this._ccWound;
      const healTimer = this._ccHealTimer;
      let cutCount = 0;

      for (let y = y0; y <= y1; y++) {
        const dy = y - gy;
        const row = y * W;
        for (let x = x0; x <= x1; x++) {
          const dx = x - gx;
          if (dx * dx + dy * dy <= r2) {
            const i = row + x;
            if (state[i] !== WW_EMPTY) {
              state[i] = WW_EMPTY;
              wound[i] = 1.0;
              healTimer[i] = 9; // brief visible severed gap before local 3x3 regrowth begins
              cutCount++;
            } else if (blue[i] === 1) {
              wound[i] = Math.max(wound[i], 0.9);
              healTimer[i] = Math.max(healTimer[i], 6);
            }
          }
        }
      }

      if (cutCount > 0) {
        this._recomputeCircuitStats();
        this._dirty = true;
      }
      return cutCount;
    }

    _recomputeCircuitStats() {
      const N = this.nCells;
      const blue = this._ccBlue;
      const state = this._ccState;
      const wound = this._ccWound;

      let intact = 0;
      let severed = 0;
      let active = 0;
      let heads = 0;

      for (let i = 0; i < N; i++) {
        const st = state[i];
        const bp = blue[i];
        if (bp === 1) {
          if (st !== WW_EMPTY) intact++;
          else severed++;
        }
        if (st === WW_HEAD) heads++;
        if (st === WW_HEAD || st === WW_TAIL || wound[i] > 0.05 || (bp === 0 && st !== WW_EMPTY)) {
          active++;
        }
      }

      this._circuitIntactCount = intact;
      this._circuitSeveredCount = severed;
      this._circuitHeadCount = heads;
      this._activeCells = active;
      this._quiescentPct = ((N - active) / N) * 100.0;
    }

    _stepCircuit() {
      const W = this.gridW;
      const H = this.gridH;
      const N = this.nCells;
      const blue = this._ccBlue;
      const state = this._ccState;
      const next = this._ccStateNext;
      const wound = this._ccWound;
      const healTimer = this._ccHealTimer;
      const brake = this.h10Brake;
      const rng = this._rng;

      next.fill(WW_EMPTY);

      let heads = 0;

      for (let y = 1; y < H - 1; y++) {
        const row = y * W;
        for (let x = 1; x < W - 1; x++) {
          const i = row + x;
          const st = state[i];
          const bp = blue[i];

          // Decay wound smoothly
          if (wound[i] > 0) {
            const w = wound[i] * 0.91;
            wound[i] = w < 0.01 ? 0 : w;
          }

          if (st === WW_HEAD) {
            next[i] = WW_TAIL;
          } else if (st === WW_TAIL) {
            next[i] = WW_CONDUCTOR;
          } else if (st === WW_CONDUCTOR) {
            // If H10 brake is ON and this cell is ectopic non-blueprint overgrowth, prune it smoothly!
            if (brake && bp === 0) {
              next[i] = WW_EMPTY;
              wound[i] = Math.max(wound[i], 0.35);
              continue;
            }
            // Authentic Wireworld 3x3 Moore neighborhood head count
            let hCount = 0;
            if (state[i - W - 1] === WW_HEAD) hCount++;
            if (state[i - W]     === WW_HEAD) hCount++;
            if (state[i - W + 1] === WW_HEAD) hCount++;
            if (state[i - 1]     === WW_HEAD) hCount++;
            if (state[i + 1]     === WW_HEAD) hCount++;
            if (state[i + W - 1] === WW_HEAD) hCount++;
            if (state[i + W]     === WW_HEAD) hCount++;
            if (state[i + W + 1] === WW_HEAD) hCount++;

            if (hCount === 1 || hCount === 2) {
              next[i] = WW_HEAD;
              heads++;
            } else {
              next[i] = WW_CONDUCTOR;
            }
          } else {
            // EMPTY cell: check for strictly local 3x3 morphogenesis regrowth!
            if (bp === 1) {
              if (healTimer[i] > 0) {
                healTimer[i]--;
                wound[i] = Math.max(wound[i], 0.65);
                next[i] = WW_EMPTY;
              } else {
                // Regrow ONLY if an adjacent 3x3 living wire neighbor reaches across the gap!
                const hasLivingNbr =
                  state[i - 1] !== WW_EMPTY ||
                  state[i + 1] !== WW_EMPTY ||
                  state[i - W] !== WW_EMPTY ||
                  state[i + W] !== WW_EMPTY ||
                  state[i - W - 1] !== WW_EMPTY ||
                  state[i - W + 1] !== WW_EMPTY ||
                  state[i + W - 1] !== WW_EMPTY ||
                  state[i + W + 1] !== WW_EMPTY;

                if (hasLivingNbr) {
                  next[i] = WW_CONDUCTOR;
                  wound[i] = 0.85; // bright healing front glow
                } else {
                  wound[i] = Math.max(wound[i], 0.45);
                  next[i] = WW_EMPTY;
                }
              }
            } else if (!brake) {
              // H10 brake knocked out: ectopic Manhattan micro-trace proliferation from live pulses!
              let cardLive = 0;
              let cardHead = 0;
              if (state[i - 1] !== WW_EMPTY) { cardLive++; if (state[i - 1] === WW_HEAD) cardHead++; }
              if (state[i + 1] !== WW_EMPTY) { cardLive++; if (state[i + 1] === WW_HEAD) cardHead++; }
              if (state[i - W] !== WW_EMPTY) { cardLive++; if (state[i - W] === WW_HEAD) cardHead++; }
              if (state[i + W] !== WW_EMPTY) { cardLive++; if (state[i + W] === WW_HEAD) cardHead++; }
              if (cardLive === 1 && (cardHead > 0 || rng() < 0.045)) {
                next[i] = cardHead > 0 ? WW_HEAD : WW_CONDUCTOR;
                if (next[i] === WW_HEAD) heads++;
                wound[i] = 0.55;
              }
            }
          }
        }
      }

      // Swap buffers
      this._ccState = next;
      this._ccStateNext = state;

      // Fallback if user wiped every single living wire on the entire screen: re-nucleate 1 anchor seed
      let anyLive = false;
      for (let i = 0; i < N; i++) {
        if (this._ccState[i] !== WW_EMPTY) { anyLive = true; break; }
      }
      if (!anyLive) {
        for (let i = 0; i < N; i++) {
          if (blue[i] === 1) {
            this._ccState[i] = WW_CONDUCTOR;
            wound[i] = 1.0;
            break;
          }
        }
      }

      // Keep subtle background heartbeat pulses circulating if all pulses died during a slash
      if (heads < 3 && (this.steps % 12 === 0)) {
        const px = Math.floor(rng() * (W - 6)) + 3;
        const py = Math.floor(rng() * (H - 6)) + 3;
        this._seedCircuitPulseNear(px, py, rng() < 0.5 ? 1 : -1, 0);
      }

      this._recomputeCircuitStats();
      this._dirty = true;
    }

    // -----------------------------------------------------------------------
    // Mode 4: "ruliology" — Paper 4 262,144-Rule Outer-Totalistic Universe
    // -----------------------------------------------------------------------
    _initRuliology() {
      const N = this.nCells;
      if (!this._rCells || this._rCells.length !== N) {
        this._rCells = new Uint8Array(N);
        this._rCellsNext = new Uint8Array(N);
        this._rAge = new Uint8Array(N);
        this._rFade = new Float32Array(N);
        this._rChanged = new Uint8Array(N);
      }
      this._resetRuliology();
      this._rulReady = true;
    }

    _stampPattern(gx, gy, pattern) {
      const W = this.gridW;
      const H = this.gridH;
      const cells = this._rCells;
      const age = this._rAge;
      const fade = this._rFade;
      const changed = this._rChanged;
      const cx = Math.round(gx);
      const cy = Math.round(gy);
      for (let k = 0; k < pattern.length; k++) {
        const x = ((cx + pattern[k][1]) % W + W) % W;
        const y = ((cy + pattern[k][0]) % H + H) % H;
        const i = y * W + x;
        cells[i] = 1;
        age[i] = 1;
        fade[i] = 1.0;
        changed[i] = 1;
      }
      this._dirty = true;
    }

    _stampCanonicalRuliology(gx, gy) {
      // Cycles canonical patterns on click: Glider -> LWSS -> R-Pentomino -> Pulsar
      const idx = this._rulStampIdx;
      this._rulStampIdx = (idx + 1) & 3;
      if (idx === 0) {
        const gIdx = Math.floor(this._rng() * GLIDERS.length);
        this._stampPattern(gx, gy, GLIDERS[gIdx]);
      } else if (idx === 1) {
        this._stampPattern(gx, gy, this._rng() < 0.5 ? LWSS_EAST : LWSS_WEST);
      } else if (idx === 2) {
        this._stampPattern(gx, gy, R_PENTOMINO);
      } else {
        this._stampPattern(gx, gy, PULSAR);
      }
      this._recomputeRuliologyStats();
    }

    _paintRuliology(gx, gy, radius, stampCanonical) {
      const W = this.gridW;
      const H = this.gridH;
      const cells = this._rCells;
      const age = this._rAge;
      const fade = this._rFade;
      const changed = this._rChanged;
      const rng = this._rng;

      if (stampCanonical) {
        this._stampCanonicalRuliology(gx, gy);
        return;
      }

      const r = clamp(radius, 1.2, Math.max(W, H) * 0.25);
      const r2 = r * r;
      const y0 = Math.max(0, Math.floor(gy - r));
      const y1 = Math.min(H - 1, Math.ceil(gy + r));
      const x0 = Math.max(0, Math.floor(gx - r));
      const x1 = Math.min(W - 1, Math.ceil(gx + r));

      for (let y = y0; y <= y1; y++) {
        const dy = y - gy;
        const row = y * W;
        for (let x = x0; x <= x1; x++) {
          const dx = x - gx;
          if (dx * dx + dy * dy <= r2 && rng() < 0.42) {
            const i = row + x;
            cells[i] = 1;
            age[i] = 1;
            fade[i] = 0.9;
            changed[i] = 1;
          }
        }
      }
      this._dirty = true;
    }

    _resetRuliology() {
      this._rCells.fill(0);
      this._rCellsNext.fill(0);
      this._rAge.fill(0);
      this._rFade.fill(0);
      this._rChanged.fill(0);

      const W = this.gridW;
      const H = this.gridH;

      // Clean architectural scatter of gliders & small R-pentominoes in viewport margins
      this._stampPattern(W * 0.14, H * 0.20, GLIDERS[0]);
      this._stampPattern(W * 0.86, H * 0.18, GLIDERS[1]);
      this._stampPattern(W * 0.16, H * 0.80, GLIDERS[2]);
      this._stampPattern(W * 0.84, H * 0.78, GLIDERS[3]);
      this._stampPattern(W * 0.82, H * 0.48, R_PENTOMINO);
      this._stampPattern(W * 0.18, H * 0.52, R_PENTOMINO);

      this._recomputeRuliologyStats();
      this._dirty = true;
    }

    _recomputeRuliologyStats() {
      const N = this.nCells;
      const changed = this._rChanged;
      const fade = this._rFade;
      let active = 0;
      for (let i = 0; i < N; i++) {
        if (changed[i] === 1 || fade[i] > 0.12) active++;
      }
      this._activeCells = active;
      this._quiescentPct = ((N - active) / N) * 100.0;
    }

    _stepRuliology() {
      const W = this.gridW;
      const H = this.gridH;
      const cells = this._rCells;
      const next = this._rCellsNext;
      const age = this._rAge;
      const fade = this._rFade;
      const changed = this._rChanged;
      const brake = this.h10Brake;

      // When H10 brake is OFF, relax birth/survival into active expanding wave chaos (add B2/B3 + S234)
      const bMask = brake ? this._rulBMask : (this._rulBMask | (1 << 2) | (1 << 3));
      const sMask = brake ? this._rulSMask : (this._rulSMask | (1 << 2) | (1 << 3) | (1 << 4));
      const cooling = brake && this._rulCoolTicks > 0;
      if (cooling) this._rulCoolTicks--;
      const rng = this._rng;

      let liveCount = 0;
      for (let y = 0; y < H; y++) {
        const yUp = (y === 0 ? H - 1 : y - 1) * W;
        const yMid = y * W;
        const yDn = (y === H - 1 ? 0 : y + 1) * W;
        for (let x = 0; x < W; x++) {
          const xL = x === 0 ? W - 1 : x - 1;
          const xR = x === W - 1 ? 0 : x + 1;
          const i = yMid + x;

          const nb =
            cells[yUp + xL] + cells[yUp + x] + cells[yUp + xR] +
            cells[yMid + xL]                 + cells[yMid + xR] +
            cells[yDn + xL] + cells[yDn + x] + cells[yDn + xR];

          const cur = cells[i];
          let alive = cur ? ((sMask >> nb) & 1) : ((bMask >> nb) & 1);
          // Smooth contraction right after restoring H10 brake: thin overcrowded clusters gently
          if (cooling && alive && nb >= 4 && rng() < 0.35) {
            alive = 0;
          }
          next[i] = alive;

          if (alive) {
            liveCount++;
            age[i] = cur ? (age[i] < 250 ? age[i] + 1 : 250) : 1;
          } else {
            age[i] = 0;
          }

          if (alive !== cur) {
            changed[i] = 1;
            fade[i] = alive ? 1.0 : 0.72;
          } else {
            changed[i] = 0;
            const f = fade[i] * 0.80;
            fade[i] = f < 0.01 ? 0 : f;
          }
        }
      }

      // Swap buffers
      this._rCells = next;
      this._rCellsNext = cells;

      // If H10 is OFF and universe is sparse, inject a fresh glider burst so overgrowth blooms
      if (!brake && liveCount < this.nCells * 0.12) {
        const rng = this._rng;
        this._paintRuliology(rng() * W, rng() * H, 3.0, false);
      }

      this._recomputeRuliologyStats();
      this._dirty = true;
    }

    // -----------------------------------------------------------------------
    // Mode 5: "continuum" — Wolfram W5 + Active Matter Kuramoto Sync
    // -----------------------------------------------------------------------
    _initContinuum() {
      const W = this.gridW;
      const H = this.gridH;
      // Sub-lattice stride yielding ~350-600 spatial oscillators on full screen,
      // and clean proportional density on small headless grids
      const stride = Math.max(2, Math.min(8, Math.round(Math.min(W, H) / 18)));
      const oscW = Math.max(6, Math.floor(W / stride));
      const oscH = Math.max(4, Math.floor(H / stride));
      const nOsc = oscW * oscH;

      this._cOscW = oscW;
      this._cOscH = oscH;
      this._cNumOsc = nOsc;
      this._cStride = stride;

      this._cX = new Float32Array(nOsc);       // normalized [0..1] X coordinate
      this._cY = new Float32Array(nOsc);       // normalized [0..1] Y coordinate
      this._cTheta = new Float32Array(nOsc);   // phase [0..2π)
      this._cThetaNext = new Float32Array(nOsc);
      this._cOmega = new Float32Array(nOsc);   // natural frequency
      this._cWound = new Float32Array(nOsc);   // local desync wound [0..1]
      this._cDesync = new Float32Array(nOsc);  // instantaneous 1 - r_i

      // Build organic jittered spatial graph + flat CSR neighbor list (max 6 neighbors per node)
      const rng = createRng(0x4b555241 ^ (oscW * 31337) ^ (oscH * 7919));
      const marginX = 0.5 / oscW;
      const marginY = 0.5 / oscH;

      for (let oy = 0; oy < oscH; oy++) {
        for (let ox = 0; ox < oscW; ox++) {
          const idx = oy * oscW + ox;
          const jx = (rng() - 0.5) * 0.44 / oscW;
          const jy = (rng() - 0.5) * 0.44 / oscH;
          this._cX[idx] = clamp((ox + 0.5) / oscW + jx, marginX * 0.4, 1.0 - marginX * 0.4);
          this._cY[idx] = clamp((oy + 0.5) / oscH + jy, marginY * 0.4, 1.0 - marginY * 0.4);
        }
      }

      // Flat CSR adjacency: 4-connected + alternating diagonals (triangulated irregular mesh!)
      const maxEdges = nOsc * 6;
      const nbrOffset = new Int32Array(nOsc + 1);
      const nbrIdx = new Int32Array(maxEdges);
      let cursor = 0;

      for (let oy = 0; oy < oscH; oy++) {
        for (let ox = 0; ox < oscW; ox++) {
          const idx = oy * oscW + ox;
          nbrOffset[idx] = cursor;
          if (ox > 0)        nbrIdx[cursor++] = idx - 1;
          if (ox < oscW - 1) nbrIdx[cursor++] = idx + 1;
          if (oy > 0)        nbrIdx[cursor++] = idx - oscW;
          if (oy < oscH - 1) nbrIdx[cursor++] = idx + oscW;
          // Alternating diagonal triangulation links for natural isotropic wave propagation
          if (((ox + oy) & 1) === 0) {
            if (ox > 0 && oy > 0)               nbrIdx[cursor++] = idx - oscW - 1;
            if (ox < oscW - 1 && oy < oscH - 1) nbrIdx[cursor++] = idx + oscW + 1;
          } else {
            if (ox < oscW - 1 && oy > 0)        nbrIdx[cursor++] = idx - oscW + 1;
            if (ox > 0 && oy < oscH - 1)        nbrIdx[cursor++] = idx + oscW - 1;
          }
        }
      }
      nbrOffset[nOsc] = cursor;
      this._cNbrOffset = nbrOffset;
      this._cNbrIdx = nbrIdx;

      this._resetContinuum();
      this._contReady = true;
    }

    _resetContinuum() {
      const nOsc = this._cNumOsc;
      const preset = CONTINUUM_PRESETS[this._contPresetIdx];
      const rng = this._rng;

      for (let i = 0; i < nOsc; i++) {
        // Gentle coherent travelling wave across viewport at start
        const phase = (this._cX[i] * 2.2 + this._cY[i] * 1.4) * Math.PI * 0.65;
        this._cTheta[i] = ((phase % TWO_PI) + TWO_PI) % TWO_PI;
        this._cThetaNext[i] = this._cTheta[i];
        this._cOmega[i] = preset.omegaBase + (rng() - 0.5) * 2.0 * preset.omegaSpread;
        this._cWound[i] = 0;
        this._cDesync[i] = 0;
      }
      this._recomputeContinuumStats();
      this._dirty = true;
    }

    _perturbContinuum(gx, gy, radius, strength) {
      const nx = gx / this.gridW;
      const ny = gy / this.gridH;
      const nr = clamp(radius / Math.min(this.gridW, this.gridH), 0.05, 0.45);
      const nr2 = nr * nr;
      const nOsc = this._cNumOsc;
      const cx = this._cX;
      const cy = this._cY;
      const theta = this._cTheta;
      const wound = this._cWound;
      const rng = this._rng;
      const str = clamp(Math.abs(strength || 1.0), 0.2, 1.5);

      for (let i = 0; i < nOsc; i++) {
        const dx = cx[i] - nx;
        const dy = cy[i] - ny;
        const d2 = dx * dx + dy * dy;
        if (d2 < nr2) {
          const falloff = 1.0 - Math.sqrt(d2) / nr;
          // Inject localized phase desynchronization + vortex twist
          const kick = (Math.atan2(dy, dx) + (rng() - 0.5) * Math.PI * 2.2) * falloff * str;
          let th = theta[i] + kick;
          th = ((th % TWO_PI) + TWO_PI) % TWO_PI;
          theta[i] = th;
          const w = Math.min(1.0, falloff * 1.25 * str);
          if (w > wound[i]) wound[i] = w;
        }
      }
      this._dirty = true;
    }

    _recomputeContinuumStats() {
      const nOsc = this._cNumOsc;
      const theta = this._cTheta;
      const wound = this._cWound;
      let sumCos = 0;
      let sumSin = 0;
      let desynced = 0;

      for (let i = 0; i < nOsc; i++) {
        sumCos += Math.cos(theta[i]);
        sumSin += Math.sin(theta[i]);
        if (wound[i] > 0.14) desynced++;
      }
      this._orderParam = Math.hypot(sumCos, sumSin) / Math.max(1, nOsc);
      // Map oscillator activity proportionally onto totalCells so stats stay consistent across modes
      const frac = desynced / Math.max(1, nOsc);
      this._activeCells = Math.round(frac * this.nCells);
      this._quiescentPct = (1.0 - frac) * 100.0;
    }

    _stepContinuum() {
      const nOsc = this._cNumOsc;
      const theta = this._cTheta;
      const next = this._cThetaNext;
      const omega = this._cOmega;
      const wound = this._cWound;
      const desync = this._cDesync;
      const nbrOffset = this._cNbrOffset;
      const nbrIdx = this._cNbrIdx;

      const preset = CONTINUUM_PRESETS[this._contPresetIdx];
      const brake = this.h10Brake;
      // H10 brake ON: smooth synchronization (K > 0); H10 OFF: repulsive turbulence & chimera fracture!
      const K = brake ? preset.K : -0.18;
      const alpha = brake ? preset.alpha : 0.72;
      const omegaScale = brake ? 1.0 : 2.1;

      for (let i = 0; i < nOsc; i++) {
        const ti = theta[i];
        const start = nbrOffset[i];
        const end = nbrOffset[i + 1];
        const deg = end - start;

        let couple = 0;
        let locCos = 0;
        let locSin = 0;

        for (let e = start; e < end; e++) {
          const diff = theta[nbrIdx[e]] - ti;
          couple += Math.sin(diff - alpha);
          locCos += Math.cos(diff);
          locSin += Math.sin(diff);
        }

        const invDeg = deg > 0 ? 1.0 / deg : 0;
        let nt = ti + omega[i] * omegaScale + K * invDeg * couple;
        // Keep angle cleanly wrapped in [0, 2π)
        nt = nt % TWO_PI;
        if (nt < 0) nt += TWO_PI;
        next[i] = nt;

        // Local phase coherence r_i in [0, 1] -> desync wound = 1 - r_i
        const ri = Math.hypot(locCos, locSin) * invDeg;
        const ds = clamp(1.0 - ri, 0, 1);
        desync[i] = ds;

        const decayed = wound[i] * (brake ? 0.91 : 0.96);
        wound[i] = ds > decayed ? ds : decayed;
      }

      this._cTheta = next;
      this._cThetaNext = theta;

      this._recomputeContinuumStats();
      this._dirty = true;
    }

    // -----------------------------------------------------------------------
    // Shared Contractive Cellular Signal Trace Layer (emitTrace across all 5 modes)
    // -----------------------------------------------------------------------
    _clearTraces() {
      this._trField.fill(0);
      this._trFieldNext.fill(0);
      this._trColor.fill(0);
      this._trActive.fill(0);
      this._trT.fill(0);
      this._trHasEnergy = false;
      this._trActiveCount = 0;
    }

    emitTraceGrid(gx0, gy0, gx1, gy1, kind) {
      const W = this.gridW;
      const H = this.gridH;
      const x0 = clamp(Number.isFinite(gx0) ? gx0 : W * 0.5, 1, W - 2);
      const y0 = clamp(Number.isFinite(gy0) ? gy0 : H * 0.5, 1, H - 2);
      const x1 = clamp(Number.isFinite(gx1) ? gx1 : W * 0.5, 1, W - 2);
      const y1 = clamp(Number.isFinite(gy1) ? gy1 : H * 0.5, 1, H - 2);

      const dx = x1 - x0;
      const dy = y1 - y0;
      const adx = Math.abs(dx);
      const ady = Math.abs(dy);

      // Clean 45-degree chamfered octilinear architectural trace elbow
      let ex, ey;
      if (adx >= ady) {
        ex = x0 + (dx >= 0 ? ady : -ady);
        ey = y1;
      } else {
        ex = x1;
        ey = y0 + (dy >= 0 ? adx : -adx);
      }

      const len1 = Math.hypot(ex - x0, ey - y0);
      const len2 = Math.hypot(x1 - ex, y1 - ey);
      const totalLen = Math.max(1.0, len1 + len2);

      const slot = this._trCursor;
      this._trCursor = (slot + 1) % MAX_TRACES;
      this._trX0[slot] = x0;
      this._trY0[slot] = y0;
      this._trEX[slot] = ex;
      this._trEY[slot] = ey;
      this._trX1[slot] = x1;
      this._trY1[slot] = y1;
      this._trLegFrac[slot] = clamp(len1 / totalLen, 0, 1);
      this._trT[slot] = 0;
      // Fast tactile sweep completing in ~14-24 steps depending on span
      this._trSpeed[slot] = clamp(2.8 / totalLen, 0.042, 0.14);
      this._trKind[slot] = parseTraceKind(kind);
      this._trMidMark[slot] = 0;
      this._trActive[slot] = 1;
      this._trHasEnergy = true;

      // Immediately ignite origin cell so step-0 render shows crisp feedback
      this._stampTraceDisk(x0, y0, 1.5, 1.0, this._trKind[slot]);
      if (this.mode === "wound") {
        this._ensureModeReady("wound");
        this._injectWoundImpulse(x0, y0, 2.0, 0.45, false);
      }
      this._dirty = true;
    }

    _stampTraceDisk(px, py, radius, energy, kindIdx) {
      const W = this.gridW;
      const H = this.gridH;
      const field = this._trField;
      const color = this._trColor;
      const rCeil = Math.ceil(radius);
      const cx = Math.round(px);
      const cy = Math.round(py);
      const y0 = Math.max(1, cy - rCeil);
      const y1 = Math.min(H - 2, cy + rCeil);
      const x0 = Math.max(1, cx - rCeil);
      const x1 = Math.min(W - 2, cx + rCeil);
      const invR = 1.0 / Math.max(0.5, radius);

      for (let y = y0; y <= y1; y++) {
        const dy = y - py;
        const row = y * W;
        for (let x = x0; x <= x1; x++) {
          const dx = x - px;
          const d = Math.hypot(dx, dy);
          if (d <= radius) {
            const val = energy * (1.0 - 0.65 * d * invR);
            const i = row + x;
            if (val > field[i]) {
              field[i] = val > 1.35 ? 1.35 : val;
              color[i] = kindIdx;
            }
          }
        }
      }
    }

    _sampleTraceCoord(slot, t, out) {
      const f = this._trLegFrac[slot];
      if (f > 0.001 && t <= f) {
        const u = t / f;
        out[0] = this._trX0[slot] + (this._trEX[slot] - this._trX0[slot]) * u;
        out[1] = this._trY0[slot] + (this._trEY[slot] - this._trY0[slot]) * u;
      } else {
        const denom = Math.max(0.001, 1.0 - f);
        const u = clamp((t - f) / denom, 0, 1);
        out[0] = this._trEX[slot] + (this._trX1[slot] - this._trEX[slot]) * u;
        out[1] = this._trEY[slot] + (this._trY1[slot] - this._trEY[slot]) * u;
      }
    }

    _coupleTraceToSubstrate(px, py, dx, dy, slot, tCur) {
      const m = this.mode;
      if (m === "wound") {
        this._ensureModeReady("wound");
        this._injectWoundImpulse(px, py, 1.85, 0.36, false);
      } else if (m === "grayscott") {
        this._ensureModeReady("grayscott");
        const W = this.gridW;
        const H = this.gridH;
        const cx = clamp(Math.round(px), 1, W - 2);
        const cy = clamp(Math.round(py), 1, H - 2);
        for (let oy = -1; oy <= 1; oy++) {
          const row = (cy + oy) * W;
          for (let ox = -1; ox <= 1; ox++) {
            if (ox * ox + oy * oy <= 1) {
              const i = row + (cx + ox);
              if (this._gsV[i] < 0.24) {
                this._gsV[i] = 0.24;
                this._gsU[i] = Math.min(this._gsU[i], 0.56);
              }
              if (this._gsWound[i] < 0.65) this._gsWound[i] = 0.65;
            }
          }
        }
      } else if (m === "circuit") {
        this._ensureModeReady("circuit");
        // Light up any nearby living conductor wire touched by the traveling trace
        const W = this.gridW;
        const H = this.gridH;
        const cx = clamp(Math.round(px), 2, W - 3);
        const cy = clamp(Math.round(py), 2, H - 3);
        const state = this._ccState;
        let pulsed = false;
        for (let oy = -2; oy <= 2 && !pulsed; oy++) {
          const row = (cy + oy) * W;
          for (let ox = -2; ox <= 2 && !pulsed; ox++) {
            const i = row + (cx + ox);
            if (state[i] === WW_CONDUCTOR) {
              state[i] = WW_HEAD;
              this._ccWound[i] = Math.max(this._ccWound[i], 0.38);
              pulsed = true;
            }
          }
        }
      } else if (m === "ruliology") {
        this._ensureModeReady("ruliology");
        const mark = this._trMidMark[slot];
        if ((mark === 0 && tCur >= 0.16) || (mark === 1 && tCur >= 0.58)) {
          this._trMidMark[slot] = mark + 1;
          // Choose glider heading matching trace direction
          const gIdx = (dy >= 0 ? 0 : 2) + (dx >= 0 ? 0 : 1);
          this._stampPattern(px, py, GLIDERS[gIdx]);
        }
      } else if (m === "continuum") {
        this._ensureModeReady("continuum");
        const nx = px / this.gridW;
        const ny = py / this.gridH;
        const nr = 0.085;
        const nr2 = nr * nr;
        const nOsc = this._cNumOsc;
        const cx = this._cX;
        const cy = this._cY;
        const theta = this._cTheta;
        const wound = this._cWound;
        for (let i = 0; i < nOsc; i++) {
          const ddx = cx[i] - nx;
          const ddy = cy[i] - ny;
          const d2 = ddx * ddx + ddy * ddy;
          if (d2 < nr2) {
            const fall = 1.0 - Math.sqrt(d2) / nr;
            let th = theta[i] + 0.65 * fall;
            th = ((th % TWO_PI) + TWO_PI) % TWO_PI;
            theta[i] = th;
            const w = Math.min(0.85, fall * 0.72);
            if (w > wound[i]) wound[i] = w;
          }
        }
      }
    }

    _stepTraces() {
      if (!this._trHasEnergy) return;

      const W = this.gridW;
      const H = this.gridH;
      const N = this.nCells;
      let anyTravel = false;
      const pt = [0, 0];

      for (let s = 0; s < MAX_TRACES; s++) {
        if (this._trActive[s] === 0) continue;
        anyTravel = true;
        const tPrev = this._trT[s];
        const tCur = Math.min(1.0, tPrev + this._trSpeed[s]);
        this._trT[s] = tCur;
        const kindIdx = this._trKind[s];

        // Sub-sample traveling segment so trace line is crisp and continuous
        const sub = 5;
        for (let j = 1; j <= sub; j++) {
          const tj = tPrev + (tCur - tPrev) * (j / sub);
          this._sampleTraceCoord(s, tj, pt);
          this._stampTraceDisk(pt[0], pt[1], 1.35, 1.12, kindIdx);
        }

        // Couple traveling pulse head authentically into the active substrate
        this._sampleTraceCoord(s, tCur, pt);
        const dx = this._trX1[s] - this._trX0[s];
        const dy = this._trY1[s] - this._trY0[s];
        this._coupleTraceToSubstrate(pt[0], pt[1], dx, dy, s, tCur);

        if (tCur >= 1.0) {
          this._trActive[s] = 0;
          // Crisp arrival bloom at destination
          this._stampTraceDisk(this._trX1[s], this._trY1[s], 2.2, 1.0, kindIdx);
        }
      }

      // Contractive 3x3 local harmonic relaxation (rho = 0.89 < 1 -> guaranteed stillness!)
      const field = this._trField;
      const next = this._trFieldNext;
      const color = this._trColor;
      let activeCount = 0;

      for (let y = 1; y < H - 1; y++) {
        const row = y * W;
        for (let x = 1; x < W - 1; x++) {
          const i = row + x;
          const cur = field[i];
          const l = field[i - 1];
          const r = field[i + 1];
          const u = field[i - W];
          const d = field[i + W];

          if (cur === 0 && l === 0 && r === 0 && u === 0 && d === 0) {
            next[i] = 0;
            continue;
          }

          const val = (cur * 0.82 + (l + r + u + d) * 0.045) * 0.89;
          if (val < 0.008) {
            next[i] = 0;
          } else {
            next[i] = val;
            activeCount++;
            if (cur === 0) {
              // Inherit color from strongest cardinal neighbor
              if (l >= r && l >= u && l >= d) color[i] = color[i - 1];
              else if (r >= u && r >= d) color[i] = color[i + 1];
              else if (u >= d) color[i] = color[i - W];
              else color[i] = color[i + W];
            }
          }
        }
      }

      this._trField = next;
      this._trFieldNext = field;
      this._trActiveCount = activeCount;
      this._trHasEnergy = anyTravel || activeCount > 0;

      if (this.mode === "wound") {
        const combined = Math.min(N, Math.max(this._wActiveCount || 0, activeCount));
        this._activeCells = combined;
        this._quiescentPct = ((N - combined) / N) * 100.0;
      }
      this._dirty = true;
    }

    stepTracesOnly() {
      this._stepTraces();
    }

    // -----------------------------------------------------------------------
    // Unified Step, Controls & Interaction
    // -----------------------------------------------------------------------
    step(count) {
      const n = count === undefined ? 1 : Math.max(1, count | 0);
      for (let k = 0; k < n; k++) {
        this.steps++;
        if (this.mode === "wound") this._stepWound();
        else if (this.mode === "grayscott") this._stepGrayScott();
        else if (this.mode === "circuit") this._stepCircuit();
        else if (this.mode === "ruliology") this._stepRuliology();
        else if (this.mode === "continuum") this._stepContinuum();
        if (this._trHasEnergy) this._stepTraces();
      }
      return this;
    }

    setMode(modeName) {
      if (!isValidMode(modeName)) return this.mode;
      this.mode = modeName;
      this._ensureModeReady(modeName);
      // Refresh active/quiescent telemetry immediately for the newly active substrate
      if (modeName === "wound") {
        this._activeCells = this._wActiveCount || 0;
        this._quiescentPct = ((this.nCells - this._activeCells) / this.nCells) * 100.0;
      } else if (modeName === "grayscott") {
        this._recomputeGrayScottStats();
      } else if (modeName === "circuit") {
        this._recomputeCircuitStats();
      } else if (modeName === "ruliology") {
        this._recomputeRuliologyStats();
      } else if (modeName === "continuum") {
        this._recomputeContinuumStats();
      }
      this._dirty = true;
      return this.mode;
    }

    getMode() {
      return this.mode;
    }

    setXray(flag) {
      this.xray = !!flag;
      this._dirty = true;
    }

    setZenMode(flag) {
      this.zenMode = !!flag;
      this._dirty = true;
    }

    getZenMode() {
      return this.zenMode;
    }

    setOpacityScale(scale) {
      const s = Number(scale);
      if (!Number.isFinite(s)) return this.opacityScale;
      this.opacityScale = clamp(s, 0.2, 2.0);
      this._dirty = true;
      return this.opacityScale;
    }

    getOpacityScale() {
      return this.opacityScale;
    }

    setH10Brake(flag) {
      const next = !!flag;
      if (this.h10Brake === next) return;
      this.h10Brake = next;
      // When H10 boundary brake is knocked out on a calm substrate, spark visible overgrowth right away
      if (!next) {
        if (this.mode === "wound" && !this._wHasActive) {
          this._injectWoundImpulse(this.gridW * 0.28, this.gridH * 0.36, 3.4, 0.95, false);
          this._injectWoundImpulse(this.gridW * 0.72, this.gridH * 0.64, 3.4, -0.95, false);
        } else if (this.mode === "grayscott") {
          this._seedGrayScottCluster(this.gridW * 0.5, this.gridH * 0.5, Math.max(2.5, Math.min(this.gridW, this.gridH) * 0.05));
        } else if (this.mode === "continuum") {
          this._perturbContinuum(this.gridW * 0.5, this.gridH * 0.5, Math.min(this.gridW, this.gridH) * 0.28, 1.2);
        }
      } else {
        // Restoring H10 brake: gentle contraction cooldown for dense ruliology overgrowth
        this._rulCoolTicks = 14;
      }
      this._dirty = true;
    }

    clear() {
      this._ensureModeReady(this.mode);
      this._clearTraces();
      if (this.mode === "wound") this._resetWound();
      else if (this.mode === "grayscott") this._resetGrayScott();
      else if (this.mode === "circuit") this._buildCircuitLayout();
      else if (this.mode === "ruliology") this._resetRuliology();
      else if (this.mode === "continuum") this._resetContinuum();
      this._dirty = true;
    }

    cycleRule() {
      if (this.mode === "ruliology") {
        this._rulPresetIdx = (this._rulPresetIdx + 1) % RULIOLOGY_PRESETS.length;
        const p = RULIOLOGY_PRESETS[this._rulPresetIdx];
        this._rulBMask = p.bMask;
        this._rulSMask = p.sMask;
        this._rulName = p.name;
        this._dirty = true;
        return p.name;
      }
      if (this.mode === "grayscott") {
        this._gsPresetIdx = (this._gsPresetIdx + 1) % GRAYSCOTT_PRESETS.length;
        const p = GRAYSCOTT_PRESETS[this._gsPresetIdx];
        this._dirty = true;
        return p.name;
      }
      if (this.mode === "continuum") {
        this._contPresetIdx = (this._contPresetIdx + 1) % CONTINUUM_PRESETS.length;
        const p = CONTINUUM_PRESETS[this._contPresetIdx];
        const rng = this._rng;
        if (this._contReady) {
          for (let i = 0; i < this._cNumOsc; i++) {
            this._cOmega[i] = p.omegaBase + (rng() - 0.5) * 2.0 * p.omegaSpread;
          }
        }
        this._dirty = true;
        return p.name;
      }
      return this.getRuleName();
    }

    setRule(bMask, sMask, ruleName) {
      this._rulBMask = (bMask >>> 0) & 0x1ff;
      this._rulSMask = (sMask >>> 0) & 0x1ff;
      this._rulName = ruleName || formatBSRule(this._rulBMask, this._rulSMask);
      this._dirty = true;
      return this._rulName;
    }

    getRuleName() {
      if (this.mode === "wound") return this.h10Brake ? "Contractive (ρ<1)" : "Overgrowth (H10 Off)";
      if (this.mode === "grayscott") return GRAYSCOTT_PRESETS[this._gsPresetIdx].name;
      if (this.mode === "circuit") return "Wireworld W1.5";
      if (this.mode === "ruliology") return this._rulName;
      if (this.mode === "continuum") return CONTINUUM_PRESETS[this._contPresetIdx].name;
      return "";
    }

    pulseGrid(gx, gy, radiusCells, strength) {
      const r = radiusCells === undefined ? Math.max(3, Math.round(Math.min(this.gridW, this.gridH) * 0.08)) : radiusCells;
      const s = strength === undefined ? 1.0 : strength;
      this._ensureModeReady(this.mode);

      if (this.mode === "wound") {
        this._injectWoundImpulse(gx, gy, r, s, true);
      } else if (this.mode === "grayscott") {
        // Clicks seed crisp symmetric 6-fold catalyst rings
        this._seedGrayScottRing(gx, gy, Math.max(3.2, r * 0.72));
      } else if (this.mode === "circuit") {
        if (s < 0) {
          this._severCircuit(gx, gy, Math.max(2, r * 0.65));
        } else {
          // Clicks inject crisp bidirectional propagating signal bursts
          this._fireCircuitBurst(gx, gy, Math.max(6, r * 1.35));
        }
      } else if (this.mode === "ruliology") {
        // Clicks stamp cycling canonical Life patterns (Glider / LWSS / R-Pentomino / Pulsar)
        this._paintRuliology(gx, gy, Math.max(2, r * 0.6), true);
      } else if (this.mode === "continuum") {
        this._perturbContinuum(gx, gy, Math.max(4, r * 1.6), s);
      }
    }

    stampGliderGrid(gx, gy) {
      this._ensureModeReady("ruliology");
      const gIdx = Math.floor(this._rng() * GLIDERS.length);
      this._stampPattern(gx, gy, GLIDERS[gIdx]);
    }

    disturbGrid(gx, gy, radiusCells, strength) {
      const r = radiusCells === undefined ? Math.max(2, Math.round(Math.min(this.gridW, this.gridH) * 0.05)) : radiusCells;
      const s = strength === undefined ? 0.65 : strength;
      this._ensureModeReady(this.mode);

      if (this.mode === "wound") {
        this._injectWoundImpulse(gx, gy, r, s, false);
      } else if (this.mode === "grayscott") {
        this._seedGrayScottCluster(gx, gy, Math.max(1.8, r * 0.55));
      } else if (this.mode === "circuit") {
        if (s < 0) this._severCircuit(gx, gy, Math.max(2, r * 0.65));
        else this._seedCircuitPulseNear(gx, gy, 1, 0);
      } else if (this.mode === "ruliology") {
        this._paintRuliology(gx, gy, Math.max(1.6, r * 0.5), false);
      } else if (this.mode === "continuum") {
        this._perturbContinuum(gx, gy, Math.max(3.5, r * 1.4), s);
      }
    }

    severGrid(gx, gy, radiusCells) {
      const r = radiusCells === undefined ? 3.5 : radiusCells;
      this._ensureModeReady(this.mode);
      if (this.mode === "circuit") {
        return this._severCircuit(gx, gy, r);
      }
      // In non-circuit modes, sever acts as a strong negative perturbation
      this.disturbGrid(gx, gy, r, -1.0);
      return 0;
    }

    getStats() {
      const stats = {
        mode: this.mode,
        gridW: this.gridW,
        gridH: this.gridH,
        activeCells: this._activeCells,
        totalCells: this.nCells,
        quiescentPct: Math.round(clamp(this._quiescentPct, 0, 100) * 10) / 10,
        ruleName: this.getRuleName(),
        xray: this.xray,
        h10Brake: this.h10Brake,
        zenMode: this.zenMode,
        opacityScale: this.opacityScale,
        steps: this.steps,
      };
      if (this.mode === "circuit") {
        stats.intactWires = this._circuitIntactCount;
        stats.blueprintWires = this._circuitBlueprintCount;
        stats.severedWires = this._circuitSeveredCount;
      } else if (this.mode === "continuum") {
        stats.orderParam = Math.round(this._orderParam * 1000) / 1000;
        stats.oscillators = this._cNumOsc;
      }
      return stats;
    }

    // -----------------------------------------------------------------------
    // Crisp White-Paper Pixel Renderer (DOM-Free: writes directly to RGBA buffer)
    // -----------------------------------------------------------------------
    _compositeTraceOverlay(px, gain, xrayGain) {
      if (!this._trHasEnergy) return;
      const N = this.nCells;
      const field = this._trField;
      const color = this._trColor;
      const xray = this.xray;

      for (let i = 0; i < N; i++) {
        const val = field[i];
        if (val < 0.01) continue;
        const p = i * 4;
        if (xray) {
          const heat = Math.min(1.0, 0.30 + val * 0.70);
          const a = clamp((0.28 + val * 0.50) * xrayGain, 0, 0.94);
          let r, g, b;
          if (heat < 0.45) {
            const u = heat / 0.45;
            r = 219 + (15 - 219) * u;
            g = 234 + (95 - 234) * u;
            b = 254 + (140 - 254) * u;
          } else {
            const u = (heat - 0.45) / 0.55;
            r = 15 + (205 - 15) * u;
            g = 95 + (62 - 95) * u;
            b = 140 + (48 - 140) * u;
          }
          const inv = 1 - a;
          px[p]     = (px[p] * inv + r * a) | 0;
          px[p + 1] = (px[p + 1] * inv + g * a) | 0;
          px[p + 2] = (px[p + 2] * inv + b * a) | 0;
        } else {
          const col = TRACE_COLORS[color[i] & 3];
          const a = clamp(val * 0.36 * gain, 0, 0.88);
          const inv = 1 - a;
          px[p]     = (px[p] * inv + col[0] * a) | 0;
          px[p + 1] = (px[p + 1] * inv + col[1] * a) | 0;
          px[p + 2] = (px[p + 2] * inv + col[2] * a) | 0;
        }
      }
    }

    renderPixels(px) {
      const N = this.nCells;
      const xray = this.xray;
      const gain = this._getVisualGain();
      const xrayGain = clamp(this.opacityScale * (this.zenMode ? 1.35 : 1.0), 0.35, 1.4);

      if (this.mode === "wound") {
        const u = this._wU;
        const wound = this._wWound;
        const active = this._wActive;
        for (let i = 0; i < N; i++) {
          const p = i * 4;
          const ui = u[i];
          const w = wound[i];
          if (w < 0.005 && Math.abs(ui) < 0.004) {
            if (xray && active[i]) {
              writeBlendWhite(px, p, COL_TEAL, clamp(0.05 * xrayGain, 0, 0.14));
            } else {
              px[p] = 255; px[p + 1] = 255; px[p + 2] = 255; px[p + 3] = 255;
            }
            continue;
          }
          if (xray) {
            const heat = Math.min(1.0, w * 0.95);
            writeXrayHeat(px, p, heat, clamp((0.22 + heat * 0.56) * xrayGain, 0, 0.94));
          } else {
            // Subtle Distill white-paper wavelet: teal crest, soft ink trough, whisper of vermilion at steep wound
            if (ui >= 0) {
              const crest = Math.min(1.0, ui * 1.15);
              const woundHint = Math.min(1.0, Math.max(0, w - 0.55) * 1.4);
              const r = COL_TEAL[0] * (1 - woundHint) + COL_VERMILION[0] * woundHint;
              const g = COL_TEAL[1] * (1 - woundHint) + COL_VERMILION[1] * woundHint;
              const b = COL_TEAL[2] * (1 - woundHint) + COL_VERMILION[2] * woundHint;
              const a = clamp(Math.min(0.24, crest * 0.20 + w * 0.06) * gain, 0, 0.86);
              const inv = 1 - a;
              px[p]     = (255 * inv + r * a) | 0;
              px[p + 1] = (255 * inv + g * a) | 0;
              px[p + 2] = (255 * inv + b * a) | 0;
              px[p + 3] = 255;
            } else {
              const trough = Math.min(1.0, -ui * 1.15);
              writeBlendWhite(px, p, COL_INK, clamp(Math.min(0.14, trough * 0.13) * gain, 0, 0.68));
            }
          }
        }
        this._compositeTraceOverlay(px, gain, xrayGain);
        return;
      }

      if (this.mode === "grayscott") {
        const v = this._gsV;
        const wound = this._gsWound;
        for (let i = 0; i < N; i++) {
          const p = i * 4;
          const vi = v[i];
          const w = wound[i];
          if (xray) {
            if (w > 0.04) {
              const heat = Math.min(1.0, w * 1.15);
              writeXrayHeat(px, p, heat, clamp((0.20 + heat * 0.58) * xrayGain, 0, 0.94));
            } else if (vi > 0.08) {
              writeBlendWhite(px, p, COL_SLATE, clamp(Math.min(0.10, vi * 0.24) * xrayGain, 0, 0.28));
            } else {
              px[p] = 255; px[p + 1] = 255; px[p + 2] = 255; px[p + 3] = 255;
            }
          } else {
            if (vi < 0.035) {
              px[p] = 255; px[p + 1] = 255; px[p + 2] = 255; px[p + 3] = 255;
            } else {
              // Ultra-delicate architectural slate-teal wash with soft emerald reaction rim
              const density = Math.min(1.0, (vi - 0.035) * 2.8);
              const rim = Math.min(1.0, w * 1.4);
              const r = COL_TEAL[0] * (1 - rim * 0.4) + COL_EMERALD[0] * (rim * 0.4);
              const g = COL_TEAL[1] * (1 - rim * 0.4) + COL_EMERALD[1] * (rim * 0.4);
              const b = COL_TEAL[2] * (1 - rim * 0.4) + COL_EMERALD[2] * (rim * 0.4);
              const a = clamp(density * 0.185 * gain, 0, 0.74);
              const inv = 1 - a;
              px[p]     = (255 * inv + r * a) | 0;
              px[p + 1] = (255 * inv + g * a) | 0;
              px[p + 2] = (255 * inv + b * a) | 0;
              px[p + 3] = 255;
            }
          }
        }
        this._compositeTraceOverlay(px, gain, xrayGain);
        return;
      }

      if (this.mode === "circuit") {
        const state = this._ccState;
        const blue = this._ccBlue;
        const wound = this._ccWound;
        for (let i = 0; i < N; i++) {
          const p = i * 4;
          const st = state[i];
          const w = wound[i];
          if (xray) {
            if (w > 0.06) {
              writeXrayHeat(px, p, Math.min(1.0, 0.35 + w * 0.65), clamp((0.32 + w * 0.55) * xrayGain, 0, 0.94));
            } else if (st === WW_HEAD) {
              writeBlendWhite(px, p, COL_TEAL, clamp(0.72 * xrayGain, 0, 0.95));
            } else if (st === WW_TAIL) {
              writeBlendWhite(px, p, COL_EMERALD, clamp(0.42 * xrayGain, 0, 0.82));
            } else if (st === WW_CONDUCTOR || blue[i] === 1) {
              writeBlendWhite(px, p, COL_SLATE, clamp(0.10 * xrayGain, 0, 0.28));
            } else {
              px[p] = 255; px[p + 1] = 255; px[p + 2] = 255; px[p + 3] = 255;
            }
          } else {
            if (st === WW_HEAD) {
              writeBlendWhite(px, p, COL_TEAL, clamp(0.62 * gain, 0, 0.94));
            } else if (st === WW_TAIL) {
              writeBlendWhite(px, p, COL_EMERALD, clamp(0.38 * gain, 0, 0.84));
            } else if (st === WW_CONDUCTOR) {
              if (w > 0.08) {
                // Freshly regrown wire flashes subtle vermilion healing glow
                const mix = Math.min(1.0, w);
                const r = COL_INK[0] * (1 - mix) + COL_VERMILION[0] * mix;
                const g = COL_INK[1] * (1 - mix) + COL_VERMILION[1] * mix;
                const b = COL_INK[2] * (1 - mix) + COL_VERMILION[2] * mix;
                const a = clamp((0.14 + mix * 0.36) * gain, 0, 0.90);
                const inv = 1 - a;
                px[p]     = (255 * inv + r * a) | 0;
                px[p + 1] = (255 * inv + g * a) | 0;
                px[p + 2] = (255 * inv + b * a) | 0;
                px[p + 3] = 255;
              } else {
                writeBlendWhite(px, p, COL_INK, clamp(0.11 * gain, 0, 0.42));
              }
            } else if (w > 0.05) {
              // Severed gap glowing subtle vermilion wound
              writeBlendWhite(px, p, COL_VERMILION, clamp(Math.min(0.45, w * 0.44) * gain, 0, 0.88));
            } else {
              px[p] = 255; px[p + 1] = 255; px[p + 2] = 255; px[p + 3] = 255;
            }
          }
        }
        this._compositeTraceOverlay(px, gain, xrayGain);
        return;
      }

      if (this.mode === "ruliology") {
        const cells = this._rCells;
        const age = this._rAge;
        const fade = this._rFade;
        const changed = this._rChanged;
        for (let i = 0; i < N; i++) {
          const p = i * 4;
          const alive = cells[i] === 1;
          const f = fade[i];
          if (xray) {
            if (changed[i] === 1 || f > 0.12) {
              const heat = changed[i] === 1 ? 0.78 : Math.min(0.65, f * 0.85);
              writeXrayHeat(px, p, heat, clamp((0.25 + heat * 0.55) * xrayGain, 0, 0.94));
            } else if (alive) {
              // Quiescent still-life cell in whisper-faint gray
              writeBlendWhite(px, p, COL_SLATE, clamp(0.08 * xrayGain, 0, 0.24));
            } else {
              px[p] = 255; px[p + 1] = 255; px[p + 2] = 255; px[p + 3] = 255;
            }
          } else {
            if (alive) {
              if (age[i] <= 2) {
                // Newly born cell: refined academic teal accent
                writeBlendWhite(px, p, COL_TEAL, clamp(0.24 * gain, 0, 0.78));
              } else {
                // Mature architectural ink micro-cell (~14% ink contrast at 1x, ~28% in Zen)
                writeBlendWhite(px, p, COL_INK, clamp(0.14 * gain, 0, 0.58));
              }
            } else if (f > 0.06) {
              writeBlendWhite(px, p, COL_SLATE, clamp(f * 0.065 * gain, 0, 0.28));
            } else {
              px[p] = 255; px[p + 1] = 255; px[p + 2] = 255; px[p + 3] = 255;
            }
          }
        }
        this._compositeTraceOverlay(px, gain, xrayGain);
        return;
      }

      // Fallback pixel raster for "continuum" (used by headless renderRGBA tests)
      px.fill(255);
      const W = this.gridW;
      const H = this.gridH;
      const nOsc = this._cNumOsc;
      const cGain = this.opacityScale * (this.zenMode ? 2.15 : 1.0);
      for (let i = 0; i < nOsc; i++) {
        const x = clamp(Math.round(this._cX[i] * (W - 1)), 0, W - 1);
        const y = clamp(Math.round(this._cY[i] * (H - 1)), 0, H - 1);
        const p = (y * W + x) * 4;
        const w = this._cWound[i];
        if (xray) {
          writeXrayHeat(px, p, Math.min(1.0, w * 1.3), clamp((0.2 + w * 0.7) * xrayGain, 0, 0.95));
        } else if (w > 0.18) {
          writeBlendWhite(px, p, COL_VERMILION, clamp(Math.min(0.26, 0.095 + w * 0.21) * cGain, 0, 0.68));
        } else {
          const s = 0.5 + 0.5 * Math.cos(this._cTheta[i]);
          writeBlendWhite(px, p, s > 0.5 ? COL_TEAL : COL_INK, clamp((0.055 + s * 0.065) * cGain, 0, 0.42));
        }
      }
      this._compositeTraceOverlay(px, gain, xrayGain);
    }

    // -----------------------------------------------------------------------
    // Crisp High-DPI Vector Renderer for "continuum" (Kuramoto Phase Graph)
    // -----------------------------------------------------------------------
    renderContinuumCanvas(ctx, cssW, cssH) {
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, cssW, cssH);

      const nOsc = this._cNumOsc;
      const cx = this._cX;
      const cy = this._cY;
      const theta = this._cTheta;
      const wound = this._cWound;
      const nbrOffset = this._cNbrOffset;
      const nbrIdx = this._cNbrIdx;
      const xray = this.xray;
      const cGain = this.opacityScale * (this.zenMode ? 2.15 : 1.0);
      const xrayGain = clamp(this.opacityScale * (this.zenMode ? 1.35 : 1.0), 0.35, 1.4);

      const spacing = Math.min(cssW / this._cOscW, cssH / this._cOscH);
      const vecLen = clamp(spacing * 0.25, 4.2, 11.0);
      const dotR = clamp(spacing * 0.044, 1.0, 1.85);

      // 1. Whisper-delicate architectural neighbor graph edges (each undirected edge once: j > i)
      ctx.lineWidth = this.zenMode ? 0.85 : 0.65;
      ctx.beginPath();
      for (let i = 0; i < nOsc; i++) {
        const x1 = cx[i] * cssW;
        const y1 = cy[i] * cssH;
        const start = nbrOffset[i];
        const end = nbrOffset[i + 1];
        for (let e = start; e < end; e++) {
          const j = nbrIdx[e];
          if (j <= i) continue;
          const wi = wound[i];
          const wj = wound[j];
          if ((wi + wj) < 0.36) {
            ctx.moveTo(x1, y1);
            ctx.lineTo(cx[j] * cssW, cy[j] * cssH);
          }
        }
      }
      const edgeA = xray ? clamp(0.045 * xrayGain, 0, 0.14) : clamp(0.025 * cGain, 0, 0.12);
      ctx.strokeStyle = xray
        ? ("rgba(92, 100, 112, " + edgeA.toFixed(3) + ")")
        : ("rgba(24, 28, 34, " + edgeA.toFixed(3) + ")");
      ctx.stroke();

      // Wounded / phase-sheared edges in soft editorial vermilion (richer in Zen)
      ctx.beginPath();
      for (let i = 0; i < nOsc; i++) {
        const x1 = cx[i] * cssW;
        const y1 = cy[i] * cssH;
        const start = nbrOffset[i];
        const end = nbrOffset[i + 1];
        for (let e = start; e < end; e++) {
          const j = nbrIdx[e];
          if (j <= i) continue;
          if ((wound[i] + wound[j]) >= 0.36) {
            ctx.moveTo(x1, y1);
            ctx.lineTo(cx[j] * cssW, cy[j] * cssH);
          }
        }
      }
      const wEdgeA = xray ? clamp(0.40 * xrayGain, 0, 0.85) : clamp(0.09 * cGain, 0, 0.38);
      ctx.strokeStyle = "rgba(192, 57, 43, " + wEdgeA.toFixed(3) + ")";
      ctx.stroke();

      // 2. Delicate micro-vector phase needles & coherence dots
      ctx.lineCap = "round";
      for (let i = 0; i < nOsc; i++) {
        const x = cx[i] * cssW;
        const y = cy[i] * cssH;
        const th = theta[i];
        const w = wound[i];
        const cosT = Math.cos(th);
        const sinT = Math.sin(th);

        let strokeStyle;
        let fillStyle;
        let lw = this.zenMode ? 1.15 : 0.85;

        if (xray) {
          if (w > 0.14) {
            const t = Math.min(1.0, w * 1.4);
            if (t < 0.45) {
              const a = clamp((0.26 + t * 0.82) * xrayGain, 0, 0.94);
              strokeStyle = "rgba(15, 95, 140, " + a.toFixed(3) + ")";
              fillStyle = strokeStyle;
            } else {
              const a = clamp((0.36 + (t - 0.45) * 0.85) * xrayGain, 0, 0.94);
              strokeStyle = "rgba(192, 57, 43, " + a.toFixed(3) + ")";
              fillStyle = strokeStyle;
            }
            lw = 1.4;
          } else {
            const a = clamp(0.08 * xrayGain, 0, 0.24);
            strokeStyle = "rgba(92, 100, 112, " + a.toFixed(3) + ")";
            fillStyle = strokeStyle;
          }
        } else if (w > 0.16) {
          // Soft editorial vermilion desync at 1.0x (~0.10-0.26), popping cleanly in Zen (~0.21-0.56)
          const a = clamp(Math.min(0.26, 0.095 + w * 0.21) * cGain, 0, 0.68);
          strokeStyle = "rgba(192, 57, 43, " + a.toFixed(3) + ")";
          fillStyle = strokeStyle;
          lw = this.zenMode ? 1.35 : 0.95;
        } else {
          // Whisper-quiet editorial wave shimmer at 1.0x (~0.055-0.12), crisp gallery clarity in Zen (~0.12-0.26)
          const wave = 0.5 + 0.5 * cosT;
          const em = 0.5 + 0.5 * sinT;
          if (wave > 0.55) {
            const a = clamp((0.055 + (wave - 0.55) * 0.14) * cGain, 0, 0.48);
            strokeStyle = "rgba(15, 95, 140, " + a.toFixed(3) + ")";
            fillStyle = strokeStyle;
          } else if (em > 0.62) {
            const a = clamp((0.050 + (em - 0.62) * 0.12) * cGain, 0, 0.42);
            strokeStyle = "rgba(25, 122, 86, " + a.toFixed(3) + ")";
            fillStyle = strokeStyle;
          } else {
            const aS = clamp(0.055 * cGain, 0, 0.30);
            const aF = clamp(0.065 * cGain, 0, 0.34);
            strokeStyle = "rgba(24, 28, 34, " + aS.toFixed(3) + ")";
            fillStyle = "rgba(24, 28, 34, " + aF.toFixed(3) + ")";
          }
        }

        // Micro-vector needle
        ctx.lineWidth = lw;
        ctx.strokeStyle = strokeStyle;
        ctx.beginPath();
        ctx.moveTo(x - cosT * (vecLen * 0.28), y - sinT * (vecLen * 0.28));
        ctx.lineTo(x + cosT * vecLen, y + sinT * vecLen);
        ctx.stroke();

        // Anchor dot
        ctx.fillStyle = fillStyle;
        ctx.beginPath();
        ctx.arc(x, y, dotR, 0, TWO_PI);
        ctx.fill();

        // Soft desync halo on strongly perturbed oscillators
        if (w > 0.34) {
          ctx.lineWidth = 0.75;
          const ha = clamp(Math.min(0.14, (w - 0.3) * 0.24) * cGain, 0, 0.42);
          ctx.strokeStyle = "rgba(192, 57, 43, " + ha.toFixed(3) + ")";
          ctx.beginPath();
          ctx.arc(x, y, dotR + 2.8 + w * 4.0, 0, TWO_PI);
          ctx.stroke();
        }
      }

      // 3. Crisp vector overlay for active emitTrace() pulses in continuum mode
      if (this._trHasEnergy) {
        const sx = cssW / this.gridW;
        const sy = cssH / this.gridH;
        const pt = [0, 0];
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        for (let s = 0; s < MAX_TRACES; s++) {
          if (this._trActive[s] === 0) continue;
          const col = xray ? COL_VERMILION : TRACE_COLORS[this._trKind[s] & 3];
          const tCur = this._trT[s];
          const tTail = Math.max(0, tCur - 0.34);
          this._sampleTraceCoord(s, tTail, pt);
          const tx0 = pt[0] * sx;
          const ty0 = pt[1] * sy;
          this._sampleTraceCoord(s, tCur, pt);
          const tx1 = pt[0] * sx;
          const ty1 = pt[1] * sy;

          const aLine = clamp(0.24 * cGain, 0, 0.78);
          ctx.strokeStyle = "rgba(" + col[0] + "," + col[1] + "," + col[2] + "," + aLine.toFixed(3) + ")";
          ctx.lineWidth = this.zenMode ? 1.8 : 1.2;
          ctx.beginPath();
          ctx.moveTo(tx0, ty0);
          // Include elbow if tail..head spans across leg boundary
          const f = this._trLegFrac[s];
          if (tTail < f && tCur > f) {
            ctx.lineTo(this._trEX[s] * sx, this._trEY[s] * sy);
          }
          ctx.lineTo(tx1, ty1);
          ctx.stroke();

          ctx.fillStyle = "rgba(" + col[0] + "," + col[1] + "," + col[2] + "," + clamp(0.42 * cGain, 0, 0.90).toFixed(3) + ")";
          ctx.beginPath();
          ctx.arc(tx1, ty1, this.zenMode ? 3.0 : 2.1, 0, TWO_PI);
          ctx.fill();
        }
      }
    }
  }

  // =========================================================================
  // Browser Mount Controller (Full-Viewport 60 FPS, DPR-Aware, Pointer-Safe)
  // =========================================================================
  function computeGridDims(vw, vh, cellSize) {
    const cs = clamp(cellSize || 6, 3, 20);
    const aspect = vw / Math.max(1, vh);
    let gw = Math.max(48, Math.round(vw / cs));
    let gh = Math.max(32, Math.round(vh / cs));
    // Auto-cap for guaranteed 60 FPS on 4K / ultrawide monitors
    if (gw > 220) {
      gw = 220;
      gh = Math.max(28, Math.round(gw / aspect));
    }
    if (gh > 140) {
      gh = 140;
      gw = Math.max(40, Math.round(gh * aspect));
    }
    gw = clamp(gw, 32, 220);
    gh = clamp(gh, 24, 140);
    return { gw, gh };
  }

  function isInteractiveControlTarget(target) {
    if (!target || typeof target.closest !== "function") return false;
    return !!target.closest("button, a, input, select, textarea, label, [role='button'], [data-no-bg-input]");
  }

  function isOptOutTarget(target) {
    if (!target || typeof target.closest !== "function") return false;
    return !!target.closest("[data-no-bg-input]");
  }

  function mount(canvasEl, options) {
    const opts = options || {};
    const initialMode = isValidMode(opts.mode) ? opts.mode : "wound";
    const cellSize = opts.cellSize || 6;
    const interactive = opts.interactive !== false;

    const hasWin = typeof window !== "undefined";
    const hasDoc = typeof document !== "undefined";

    if (!canvasEl || !canvasEl.getContext) {
      // Graceful fallback to headless controller if called without a real canvas
      const fallback = createHeadless(120, 72, initialMode);
      if (opts.opacityScale !== undefined) fallback.setOpacityScale(opts.opacityScale);
      if (opts.zenMode !== undefined) fallback.setZenMode(opts.zenMode);
      return fallback;
    }

    const ctx = canvasEl.getContext("2d", { alpha: false });
    let cssW = hasWin ? Math.max(320, window.innerWidth) : 1280;
    let cssH = hasWin ? Math.max(240, window.innerHeight) : 720;
    let dpr = hasWin ? Math.min(window.devicePixelRatio || 1, 2) : 1;

    const initDims = computeGridDims(cssW, cssH, cellSize);
    let engine = new AutomatonEngine(initDims.gw, initDims.gh, initialMode);
    if (opts.opacityScale !== undefined) engine.setOpacityScale(opts.opacityScale);
    if (opts.zenMode !== undefined) engine.setZenMode(opts.zenMode);

    // Persistent tiny offscreen canvas for pixel substrates (zero realloc on mode switch)
    let offCanvas = hasDoc ? document.createElement("canvas") : null;
    let offCtx = null;
    let offImgData = null;

    function configureBuffers(preserveState) {
      const rect = canvasEl.getBoundingClientRect ? canvasEl.getBoundingClientRect() : null;
      cssW = Math.max(160, Math.round((rect && rect.width > 0) ? rect.width : (hasWin ? window.innerWidth : 1280)));
      cssH = Math.max(120, Math.round((rect && rect.height > 0) ? rect.height : (hasWin ? window.innerHeight : 720)));
      dpr = hasWin ? Math.min(window.devicePixelRatio || 1, 2) : 1;

      const targetW = Math.round(cssW * dpr);
      const targetH = Math.round(cssH * dpr);
      if (canvasEl.width !== targetW || canvasEl.height !== targetH) {
        canvasEl.width = targetW;
        canvasEl.height = targetH;
      }

      const dims = computeGridDims(cssW, cssH, cellSize);
      if (!preserveState || dims.gw !== engine.gridW || dims.gh !== engine.gridH) {
        const prevMode = engine.mode;
        const prevXray = engine.xray;
        const prevBrake = engine.h10Brake;
        const prevZen = engine.zenMode;
        const prevOpacity = engine.opacityScale;
        const prevGsIdx = engine._gsPresetIdx;
        const prevRulIdx = engine._rulPresetIdx;
        const prevBMask = engine._rulBMask;
        const prevSMask = engine._rulSMask;
        const prevRulName = engine._rulName;
        const prevContIdx = engine._contPresetIdx;

        engine = new AutomatonEngine(dims.gw, dims.gh, prevMode);
        engine.xray = prevXray;
        engine.h10Brake = prevBrake;
        engine.zenMode = prevZen;
        engine.opacityScale = prevOpacity;
        engine._gsPresetIdx = prevGsIdx;
        engine._rulPresetIdx = prevRulIdx;
        engine._rulBMask = prevBMask;
        engine._rulSMask = prevSMask;
        engine._rulName = prevRulName;
        engine._contPresetIdx = prevContIdx;
      }

      if (offCanvas) {
        if (offCanvas.width !== engine.gridW || offCanvas.height !== engine.gridH || !offImgData) {
          offCanvas.width = engine.gridW;
          offCanvas.height = engine.gridH;
          offCtx = offCanvas.getContext("2d");
          offImgData = offCtx.createImageData(engine.gridW, engine.gridH);
        }
      }
      engine._dirty = true;
    }

    configureBuffers(true);

    // Coordinate conversion from viewport client pixels to grid cells
    function clientToGrid(clientX, clientY, radiusPx) {
      const rect = canvasEl.getBoundingClientRect ? canvasEl.getBoundingClientRect() : null;
      const left = rect ? rect.left : 0;
      const top = rect ? rect.top : 0;
      const w = (rect && rect.width > 0) ? rect.width : cssW;
      const h = (rect && rect.height > 0) ? rect.height : cssH;
      const gx = ((clientX - left) / w) * engine.gridW;
      const gy = ((clientY - top) / h) * engine.gridH;
      const scale = (engine.gridW / w + engine.gridH / h) * 0.5;
      const rCells = (radiusPx !== undefined ? radiusPx : 42) * scale;
      return { gx, gy, rCells };
    }

    function renderFrame() {
      if (!ctx) return;
      if (engine.mode === "continuum") {
        ctx.save();
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        engine.renderContinuumCanvas(ctx, cssW, cssH);
        ctx.restore();
        engine._dirty = false;
        return;
      }

      if (!offCtx || !offImgData) return;
      engine.renderPixels(offImgData.data);
      offCtx.putImageData(offImgData, 0, 0);

      ctx.save();
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      // Organic ink-wash smoothing for Gray-Scott; razor-crisp cellular pixels for Wound/Circuit/Ruliology
      ctx.imageSmoothingEnabled = (engine.mode === "grayscott");
      ctx.drawImage(offCanvas, 0, 0, canvasEl.width, canvasEl.height);
      ctx.restore();
      engine._dirty = false;
    }

    // Paint clean initial white-paper frame immediately
    renderFrame();

    // Animation Loop (pauses automatically when tab is hidden)
    let rafId = 0;
    let destroyed = false;
    let paused = hasDoc ? !!document.hidden : false;
    let frameTick = 0;

    function tick() {
      if (destroyed || paused) {
        rafId = 0;
        return;
      }
      frameTick++;

      const m = engine.mode;
      if (m === "wound") {
        // 60 Hz silky ripples & signal traces; skips both physics and draw when 100% quiescent!
        const wasDirty = engine._dirty;
        if (engine._wHasActive || engine._trHasEnergy || !engine.h10Brake) {
          engine.step(1);
          renderFrame();
        } else if (wasDirty) {
          renderFrame();
        }
      } else if (m === "grayscott") {
        engine.step(1);
        renderFrame();
      } else if (m === "circuit") {
        if (frameTick % 3 === 0) {
          engine.step(1);
          renderFrame();
        } else if (engine._trHasEnergy) {
          engine.stepTracesOnly();
          renderFrame();
        } else if (engine._dirty) {
          renderFrame();
        }
      } else if (m === "ruliology") {
        if (frameTick % 5 === 0) {
          engine.step(1);
          renderFrame();
        } else if (engine._trHasEnergy) {
          engine.stepTracesOnly();
          renderFrame();
        } else if (engine._dirty) {
          renderFrame();
        }
      } else if (m === "continuum") {
        engine.step(1);
        renderFrame();
      }

      rafId = hasWin && window.requestAnimationFrame ? window.requestAnimationFrame(tick) : 0;
    }

    function startLoop() {
      if (destroyed || paused || rafId) return;
      if (hasWin && window.requestAnimationFrame) {
        rafId = window.requestAnimationFrame(tick);
      }
    }

    function stopLoop() {
      if (rafId && hasWin && window.cancelAnimationFrame) {
        window.cancelAnimationFrame(rafId);
      }
      rafId = 0;
    }

    // Pointer Interaction on `window` (works seamlessly with canvas pointer-events: none!)
    let isPointerDown = false;
    let dragActive = false;
    let lastX = null;
    let lastY = null;
    let lastHoverCircuitTs = 0;
    let lastHoverRulTs = 0;

    function onPointerDown(e) {
      if (destroyed || isOptOutTarget(e.target)) return;
      isPointerDown = true;
      dragActive = !isInteractiveControlTarget(e.target);
      lastX = e.clientX;
      lastY = e.clientY;

      const c = clientToGrid(e.clientX, e.clientY, 42);
      engine.pulseGrid(c.gx, c.gy, c.rCells, 1.0);
    }

    function onPointerMove(e) {
      if (destroyed || isOptOutTarget(e.target)) {
        lastX = null;
        lastY = null;
        return;
      }

      const x = e.clientX;
      const y = e.clientY;
      const prevX = lastX === null ? x : lastX;
      const prevY = lastY === null ? y : lastY;
      lastX = x;
      lastY = y;

      const dx = x - prevX;
      const dy = y - prevY;
      const dist = Math.hypot(dx, dy);
      if (dist < 1.5) return;

      const m = engine.mode;
      const now = Date.now();

      if (m === "circuit") {
        if (isPointerDown && dragActive) {
          // Dragging across wires SEVERS cells along interpolated path!
          const steps = Math.min(8, Math.max(1, Math.ceil(dist / 10)));
          for (let s = 1; s <= steps; s++) {
            const t = s / steps;
            const c = clientToGrid(prevX + dx * t, prevY + dy * t, 20);
            engine.severGrid(c.gx, c.gy, Math.max(1.8, c.rCells));
          }
        } else if (now - lastHoverCircuitTs > 150) {
          lastHoverCircuitTs = now;
          const c = clientToGrid(x, y, 22);
          engine.disturbGrid(c.gx, c.gy, c.rCells, 0.7);
        }
        return;
      }

      if (m === "ruliology") {
        if (isPointerDown && dragActive) {
          const c = clientToGrid(x, y, 24);
          engine.disturbGrid(c.gx, c.gy, c.rCells, 1.0);
        } else if (now - lastHoverRulTs > 130 && dist > 6) {
          lastHoverRulTs = now;
          const c = clientToGrid(x, y, 16);
          engine.stampGliderGrid(c.gx, c.gy);
        }
        return;
      }

      // Wound, Gray-Scott, Continuum: silky interpolated pointer ripples / trails
      const steps = Math.min(6, Math.max(1, Math.ceil(dist / 16)));
      const rad = (isPointerDown && dragActive) ? 34 : 22;
      const str = (isPointerDown && dragActive) ? 0.92 : clamp(0.32 + dist * 0.012, 0.32, 0.75);
      for (let s = 1; s <= steps; s++) {
        const t = s / steps;
        const c = clientToGrid(prevX + dx * t, prevY + dy * t, rad);
        engine.disturbGrid(c.gx, c.gy, c.rCells, str);
      }
    }

    function onPointerUp() {
      isPointerDown = false;
      dragActive = false;
    }

    // Events do not bubble across a browsing context. Feed a same-origin
    // viewer into the very same gesture history as the surrounding page.
    let frameInput = null;
    function setPointerFrame(frame) {
      if (frameInput) frameInput.abort();
      frameInput = null;
      onPointerUp();
      lastX = lastY = null;
      if (!frame || destroyed || !interactive) return;

      frameInput = new AbortController();
      const options = { capture: true, passive: true, signal: frameInput.signal };
      const child = frame.contentWindow;
      const translate = handler => event => {
        if (!event.isPrimary) return;
        const rect = frame.getBoundingClientRect();
        handler({ target: event.target, clientX: rect.left + event.clientX, clientY: rect.top + event.clientY });
      };
      child.addEventListener("pointerdown", translate(onPointerDown), options);
      child.addEventListener("pointermove", translate(onPointerMove), options);
      child.addEventListener("pointerup", onPointerUp, options);
      child.addEventListener("pointercancel", onPointerUp, options);
    }

    let resizeTimer = 0;
    function onResize() {
      if (destroyed) return;
      if (resizeTimer) clearTimeout(resizeTimer);
      resizeTimer = setTimeout(function () {
        resizeTimer = 0;
        if (destroyed) return;
        configureBuffers(true);
        renderFrame();
      }, 110);
    }

    function onVisibilityChange() {
      if (destroyed || !hasDoc) return;
      paused = !!document.hidden;
      if (paused) stopLoop();
      else startLoop();
    }

    if (hasWin) {
      window.addEventListener("resize", onResize, { passive: true });
      if (interactive) {
        window.addEventListener("pointermove", onPointerMove, { passive: true });
        window.addEventListener("pointerdown", onPointerDown, { passive: true });
        window.addEventListener("pointerup", onPointerUp, { passive: true });
        window.addEventListener("pointercancel", onPointerUp, { passive: true });
      }
    }
    if (hasDoc) {
      document.addEventListener("visibilitychange", onVisibilityChange);
    }

    startLoop();

    return {
      setPointerFrame,
      setMode: function (modeName) {
        const m = engine.setMode(modeName);
        renderFrame();
        return m;
      },
      getMode: function () {
        return engine.getMode();
      },
      setXray: function (bool) {
        engine.setXray(bool);
        renderFrame();
      },
      setH10Brake: function (bool) {
        engine.setH10Brake(bool);
        renderFrame();
      },
      setZenMode: function (bool) {
        engine.setZenMode(bool);
        renderFrame();
      },
      getZenMode: function () {
        return engine.getZenMode();
      },
      setOpacityScale: function (scale) {
        const s = engine.setOpacityScale(scale);
        renderFrame();
        return s;
      },
      getOpacityScale: function () {
        return engine.getOpacityScale();
      },
      emitTrace: function (x0, y0, x1, y1, kind) {
        const c0 = clientToGrid(x0, y0, 0);
        const c1 = clientToGrid(x1, y1, 0);
        engine.emitTraceGrid(c0.gx, c0.gy, c1.gx, c1.gy, kind);
        renderFrame();
      },
      pulseAt: function (clientX, clientY, radiusPx, strength) {
        const c = clientToGrid(clientX, clientY, radiusPx === undefined ? 42 : radiusPx);
        engine.pulseGrid(c.gx, c.gy, c.rCells, strength === undefined ? 1.0 : strength);
        renderFrame();
      },
      disturbAt: function (clientX, clientY, radiusPx, strength) {
        const c = clientToGrid(clientX, clientY, radiusPx === undefined ? 26 : radiusPx);
        engine.disturbGrid(c.gx, c.gy, c.rCells, strength === undefined ? 0.65 : strength);
        renderFrame();
      },
      severAt: function (clientX, clientY, radiusPx) {
        const c = clientToGrid(clientX, clientY, radiusPx === undefined ? 24 : radiusPx);
        const cuts = engine.severGrid(c.gx, c.gy, Math.max(1.8, c.rCells));
        renderFrame();
        return cuts;
      },
      clear: function () {
        engine.clear();
        renderFrame();
      },
      cycleRule: function () {
        const name = engine.cycleRule();
        renderFrame();
        return name;
      },
      setRule: function (bMask, sMask, ruleName) {
        const name = engine.setRule(bMask, sMask, ruleName);
        renderFrame();
        return name;
      },
      step: function (n) {
        engine.step(n === undefined ? 1 : n);
        renderFrame();
      },
      getStats: function () {
        return engine.getStats();
      },
      destroy: function () {
        if (destroyed) return;
        destroyed = true;
        setPointerFrame(null);
        stopLoop();
        if (resizeTimer) {
          clearTimeout(resizeTimer);
          resizeTimer = 0;
        }
        if (hasWin) {
          window.removeEventListener("resize", onResize);
          if (interactive) {
            window.removeEventListener("pointermove", onPointerMove);
            window.removeEventListener("pointerdown", onPointerDown);
            window.removeEventListener("pointerup", onPointerUp);
            window.removeEventListener("pointercancel", onPointerUp);
          }
        }
        if (hasDoc) {
          document.removeEventListener("visibilitychange", onVisibilityChange);
        }
      },
    };
  }

  // =========================================================================
  // Headless Controller (Node.js Testing Without DOM)
  // =========================================================================
  function createHeadless(gridW, gridH, mode) {
    const engine = new AutomatonEngine(gridW || 80, gridH || 50, mode || "wound");
    let rgbaScratch = null;

    return {
      engine: engine,
      step: function (n) {
        engine.step(n === undefined ? 1 : n);
        return this;
      },
      setMode: function (modeName) {
        return engine.setMode(modeName);
      },
      getMode: function () {
        return engine.getMode();
      },
      setXray: function (bool) {
        engine.setXray(bool);
      },
      setH10Brake: function (bool) {
        engine.setH10Brake(bool);
      },
      setZenMode: function (bool) {
        engine.setZenMode(bool);
      },
      getZenMode: function () {
        return engine.getZenMode();
      },
      setOpacityScale: function (scale) {
        return engine.setOpacityScale(scale);
      },
      getOpacityScale: function () {
        return engine.getOpacityScale();
      },
      emitTrace: function (gx0, gy0, gx1, gy1, kind) {
        engine.emitTraceGrid(gx0, gy0, gx1, gy1, kind);
      },
      pulseAt: function (gx, gy, radiusCells, strength) {
        engine.pulseGrid(gx, gy, radiusCells, strength);
      },
      disturbAt: function (gx, gy, radiusCells, strength) {
        engine.disturbGrid(gx, gy, radiusCells, strength);
      },
      severAt: function (gx, gy, radiusCells) {
        return engine.severGrid(gx, gy, radiusCells);
      },
      clear: function () {
        engine.clear();
      },
      cycleRule: function () {
        return engine.cycleRule();
      },
      setRule: function (bMask, sMask, ruleName) {
        return engine.setRule(bMask, sMask, ruleName);
      },
      getStats: function () {
        return engine.getStats();
      },
      renderRGBA: function (outBuf) {
        const len = engine.nCells * 4;
        const buf = outBuf && outBuf.length >= len
          ? outBuf
          : (rgbaScratch && rgbaScratch.length === len ? rgbaScratch : (rgbaScratch = new Uint8ClampedArray(len)));
        engine.renderPixels(buf);
        return buf;
      },
      destroy: function () {
        // No-op in headless mode
      },
    };
  }

  // Public Export
  const VitaBgAutomaton = {
    MODES: MODES.slice(),
    GRAYSCOTT_PRESETS: GRAYSCOTT_PRESETS.slice(),
    RULIOLOGY_PRESETS: RULIOLOGY_PRESETS.slice(),
    CONTINUUM_PRESETS: CONTINUUM_PRESETS.slice(),
    mount: mount,
    createHeadless: createHeadless,
  };

  if (typeof window !== "undefined") {
    window.VitaBgAutomaton = VitaBgAutomaton;
  } else if (root && typeof root === "object") {
    root.VitaBgAutomaton = VitaBgAutomaton;
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = VitaBgAutomaton;
  }
})(typeof window !== "undefined" ? window : (typeof globalThis !== "undefined" ? globalThis : this));
