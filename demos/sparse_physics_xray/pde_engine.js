/**
 * VITA Sparse Physics & Rule-Space X-Ray — Real-Time Physics Engine
 *
 * Pure zero-dependency classic JS module exposing:
 *   - window.VitaPhysicsEngine (browser / file:// / GitHub Pages)
 *   - module.exports (Node.js headless verification)
 *
 * Engines:
 *   1. GrayScottEngine  (128x128, 9-pt isotropic stencil, wound-triggered S1/S2 sparsity)
 *   2. VortexFluidEngine (96x96, 2D incompressible Navier-Stokes vorticity-streamfunction,
 *                         multigrid Poisson + BFECC semi-Lagrangian, live E & Z decay, S1/S2 gate)
 *   3. RuleSpaceEngine  (128x128, 262,144 outer-totalistic 2D CA universes, bit-exact change-gated sparsity)
 */
(function (root) {
  "use strict";

  // ---------------------------------------------------------------------------
  // Deterministic Fast PRNG (Mulberry32) for reproducible seeds & tests
  // ---------------------------------------------------------------------------
  function createRng(seed) {
    let a = (seed >>> 0) || 0x9e3779b9;
    return function next() {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function makePeriodicNeighbors(N) {
    const prev = new Int32Array(N);
    const next = new Int32Array(N);
    for (let i = 0; i < N; i++) {
      prev[i] = i === 0 ? N - 1 : i - 1;
      next[i] = i === N - 1 ? 0 : i + 1;
    }
    return { prev, next };
  }

  // ---------------------------------------------------------------------------
  // Presets & Rule Utilities
  // ---------------------------------------------------------------------------
  const GRAY_SCOTT_PRESETS = {
    coral: {
      key: "coral",
      label: "Coral",
      F: 0.0545,
      k: 0.0620,
      D_u: 1.0,
      D_v: 0.5,
      prewarm: 140,
      seedPattern: "cluster",
      desc: "Growing coral tips + frozen interior (Paper 3)",
    },
    mitosis: {
      key: "mitosis",
      label: "Mitosis",
      F: 0.0367,
      k: 0.0649,
      D_u: 1.0,
      D_v: 0.5,
      prewarm: 160,
      seedPattern: "spots",
      desc: "Self-dividing localized cells (Paper 3)",
    },
    spirals: {
      key: "spirals",
      label: "Spirals",
      F: 0.0180,
      k: 0.0510,
      D_u: 1.0,
      D_v: 0.5,
      prewarm: 90,
      seedPattern: "spiral_bar",
      desc: "Excitable rotating spiral wave fronts",
    },
    solitons: {
      key: "solitons",
      label: "Solitons",
      F: 0.0300,
      k: 0.0620,
      D_u: 1.0,
      D_v: 0.5,
      prewarm: 220,
      seedPattern: "solitons",
      desc: "Steady equilibrium solitons (~95%+ sparse, Paper 3)",
    },
  };

  const VORTEX_PRESETS = {
    merger: {
      key: "merger",
      label: "Twin Merger",
      nu: 0.0008,
      dt: 0.035,
      desc: "Co-rotating Gaussian vortex pair merger in laminar fluid",
    },
    dipole: {
      key: "dipole",
      label: "Dipole",
      nu: 0.0008,
      dt: 0.035,
      desc: "Self-propelling counter-rotating vortex dipole",
    },
    jet: {
      key: "jet",
      label: "Shear Jet",
      nu: 0.0010,
      dt: 0.032,
      desc: "Localized Kelvin-Helmholtz shear roll-up",
    },
  };

  function bitsToMask(arr) {
    let m = 0;
    for (let i = 0; i < arr.length; i++) {
      const b = arr[i];
      if (b >= 0 && b <= 8) m |= 1 << b;
    }
    return m;
  }

  function formatRuleString(bMask, sMask) {
    let b = "";
    let s = "";
    for (let i = 0; i <= 8; i++) {
      if ((bMask >>> i) & 1) b += String(i);
      if ((sMask >>> i) & 1) s += String(i);
    }
    return `B${b}/S${s}`;
  }

  function parseRuleString(str) {
    const clean = String(str || "B3/S23").toUpperCase();
    const m = clean.match(/B([0-8]*)\/S([0-8]*)/);
    if (!m) return { bMask: 1 << 3, sMask: (1 << 2) | (1 << 3) };
    let bMask = 0;
    let sMask = 0;
    for (let i = 0; i < m[1].length; i++) bMask |= 1 << Number(m[1][i]);
    for (let i = 0; i < m[2].length; i++) sMask |= 1 << Number(m[2][i]);
    return { bMask, sMask };
  }

  const RULE_PRESETS = {
    life: {
      key: "life",
      label: "Life",
      bMask: bitsToMask([3]),
      sMask: bitsToMask([2, 3]),
      seedStyle: "life_colony",
    },
    highlife: {
      key: "highlife",
      label: "HighLife",
      bMask: bitsToMask([3, 6]),
      sMask: bitsToMask([2, 3]),
      seedStyle: "replicator",
    },
    seeds: {
      key: "seeds",
      label: "Seeds",
      bMask: bitsToMask([2]),
      sMask: bitsToMask([]),
      seedStyle: "tiny_seed",
    },
    daynight: {
      key: "daynight",
      label: "Day&Night",
      bMask: bitsToMask([3, 6, 7, 8]),
      sMask: bitsToMask([3, 4, 6, 7, 8]),
      seedStyle: "voting_disc",
    },
    morley: {
      key: "morley",
      label: "Morley",
      bMask: bitsToMask([3, 6, 8]),
      sMask: bitsToMask([2, 4, 5]),
      seedStyle: "morley_soup",
    },
    anneal: {
      key: "anneal",
      label: "Anneal",
      bMask: bitsToMask([4, 6, 7, 8]),
      sMask: bitsToMask([3, 5, 6, 7, 8]),
      seedStyle: "voting_disc",
    },
    diamoeba: {
      key: "diamoeba",
      label: "Diamoeba",
      bMask: bitsToMask([3, 5, 6, 7, 8]),
      sMask: bitsToMask([5, 6, 7, 8]),
      seedStyle: "amoeba_disc",
    },
  };

  // ===========================================================================
  // ENGINE 1: 2D Gray-Scott Reaction-Diffusion (9-pt Stencil + Sparse S1/S2)
  // ===========================================================================
  class GrayScottEngine {
    constructor(opts) {
      const cfg = opts || {};
      this.size = cfg.size || 128;
      this.gridW = this.size;
      this.gridH = this.size;
      this.totalCells = this.size * this.size;

      const nb = makePeriodicNeighbors(this.size);
      this.prev = nb.prev;
      this.next = nb.next;

      this.u = new Float32Array(this.totalCells);
      this.v = new Float32Array(this.totalCells);
      this.uTmp = new Float32Array(this.totalCells);
      this.vTmp = new Float32Array(this.totalCells);
      this.wound = new Float32Array(this.totalCells);
      this.woundVis = new Float32Array(this.totalCells);

      this.activeMask = new Uint8Array(this.totalCells);
      this.nextActive = new Uint8Array(this.totalCells);
      this.activeList = new Int32Array(this.totalCells);
      this.nextList = new Int32Array(this.totalCells);
      this.activeCount = 0;

      this.presetKey = cfg.preset || "coral";
      this.F = GRAY_SCOTT_PRESETS[this.presetKey].F;
      this.k = GRAY_SCOTT_PRESETS[this.presetKey].k;
      this.D_u = 1.0;
      this.D_v = 0.5;
      this.woundTau = cfg.woundTau !== undefined ? cfg.woundTau : 0.00088;

      this.stepCount = 0;
      this.lastActiveCells = this.totalCells;
      this.lastSparseSavedPct = 0;
      this.lastMeanWound = 0;
      this.lastMeanV = 0;
      this._seedCounter = 42;

      this.reset(this.presetKey, cfg.prewarm !== false);
    }

    _markActiveWithHalo(idx) {
      const N = this.size;
      const y = (idx / N) | 0;
      const x = idx - y * N;
      const py = this.prev[y] * N;
      const cy = y * N;
      const ny = this.next[y] * N;
      const px = this.prev[x];
      const nx = this.next[x];
      const mask = this.nextActive;
      const list = this.nextList;
      let cnt = this._nextCount;

      const idxs = [
        py + px, py + x, py + nx,
        cy + px, cy + x, cy + nx,
        ny + px, ny + x, ny + nx,
      ];
      for (let j = 0; j < 9; j++) {
        const ii = idxs[j];
        if (mask[ii] === 0) {
          mask[ii] = 1;
          list[cnt++] = ii;
        }
      }
      this._nextCount = cnt;
    }

    _wakeCircleNow(cy, cx, radius) {
      const N = this.size;
      const r = Math.max(1, Math.ceil(radius));
      const r2 = (r + 1) * (r + 1);
      for (let dy = -r - 1; dy <= r + 1; dy++) {
        const y = ((cy + dy) % N + N) % N;
        const row = y * N;
        for (let dx = -r - 1; dx <= r + 1; dx++) {
          if (dx * dx + dy * dy > r2) continue;
          const x = ((cx + dx) % N + N) % N;
          const idx = row + x;
          if (this.activeMask[idx] === 0) {
            this.activeMask[idx] = 1;
            this.activeList[this.activeCount++] = idx;
          }
        }
      }
    }

    wakeAll() {
      const total = this.totalCells;
      this.activeCount = total;
      for (let i = 0; i < total; i++) {
        this.activeMask[i] = 1;
        this.activeList[i] = i;
      }
    }

    clear() {
      this.u.fill(1.0);
      this.v.fill(0.0);
      this.wound.fill(0.0);
      this.woundVis.fill(0.0);
      this.activeMask.fill(0);
      this.activeCount = 0;
      this.stepCount = 0;
      this.lastActiveCells = 0;
      this.lastSparseSavedPct = 100.0;
      this.lastMeanWound = 0;
      this.lastMeanV = 0;
    }

    _plantPatch(cy, cx, halfW, rng, uVal, vBase) {
      const N = this.size;
      for (let dy = -halfW; dy <= halfW; dy++) {
        const y = ((cy + dy) % N + N) % N;
        const row = y * N;
        for (let dx = -halfW; dx <= halfW; dx++) {
          const x = ((cx + dx) % N + N) % N;
          const idx = row + x;
          this.u[idx] = uVal;
          this.v[idx] = Math.min(1.0, vBase + rng() * 0.18);
          this.wound[idx] = 0.04;
          this.woundVis[idx] = 0.7;
        }
      }
      this._wakeCircleNow(cy, cx, halfW + 2);
    }

    reset(presetKey, prewarm) {
      const pKey = presetKey && GRAY_SCOTT_PRESETS[presetKey] ? presetKey : this.presetKey;
      const preset = GRAY_SCOTT_PRESETS[pKey];
      this.presetKey = pKey;
      this.F = preset.F;
      this.k = preset.k;
      this.D_u = preset.D_u;
      this.D_v = preset.D_v;

      this.clear();
      const N = this.size;
      const half = (N / 2) | 0;
      const rng = createRng(this._seedCounter++);

      if (preset.seedPattern === "spiral_bar") {
        // Broken asymmetric dipole bar produces immediate rotating spiral tips
        for (let dy = -12; dy <= 12; dy++) {
          const y = half + dy;
          for (let dx = -2; dx <= 2; dx++) {
            const x = half + dx;
            const idx = y * N + x;
            this.u[idx] = 0.45;
            this.v[idx] = 0.32 + rng() * 0.08;
            this.woundVis[idx] = 0.8;
          }
          // Inhibitory refractory wake on one side breaks symmetry into spiral
          for (let dx = 3; dx <= 6; dx++) {
            const x = half + dx;
            const idx = y * N + x;
            this.u[idx] = 0.18;
            this.v[idx] = 0.02;
          }
        }
        this._wakeCircleNow(half, half, 17);
      } else if (preset.seedPattern === "solitons") {
        const pts = [
          [half, half],
          [half - 24, half - 18],
          [half + 24, half - 16],
          [half - 16, half + 24],
          [half + 20, half + 22],
        ];
        for (let i = 0; i < pts.length; i++) {
          this._plantPatch(pts[i][0], pts[i][1], 3, rng, 0.50, 0.25);
        }
      } else if (preset.seedPattern === "spots") {
        const pts = [
          [half, half],
          [half - 22, half + 10],
          [half + 20, half - 14],
        ];
        for (let i = 0; i < pts.length; i++) {
          this._plantPatch(pts[i][0], pts[i][1], 3, rng, 0.50, 0.25);
        }
      } else {
        // Coral cluster near center
        this._plantPatch(half, half, 4, rng, 0.50, 0.26);
        this._plantPatch(half - 8, half + 6, 3, rng, 0.50, 0.25);
        this._plantPatch(half + 7, half - 7, 3, rng, 0.50, 0.25);
      }

      const warmSteps = prewarm === false ? 0 : (typeof prewarm === "number" ? prewarm : preset.prewarm);
      for (let s = 0; s < warmSteps; s++) {
        this.step({ sparseMode: true, woundTau: this.woundTau });
      }
      this._recomputeSummaryStats();
    }

    interact(gx, gy, radius) {
      const N = this.size;
      const cx = ((Math.round(gx) % N) + N) % N;
      const cy = ((Math.round(gy) % N) + N) % N;
      const r = Math.max(1, Math.round(radius || 5));
      const r2 = r * r;
      const rng = createRng((this.stepCount * 2654435761 + cx * 31 + cy) >>> 0);

      for (let dy = -r; dy <= r; dy++) {
        const y = ((cy + dy) % N + N) % N;
        const row = y * N;
        for (let dx = -r; dx <= r; dx++) {
          const d2 = dx * dx + dy * dy;
          if (d2 > r2) continue;
          const x = ((cx + dx) % N + N) % N;
          const idx = row + x;
          const fall = 1.0 - Math.sqrt(d2) / (r + 0.5);
          this.u[idx] = Math.min(this.u[idx], 0.50 + (1.0 - fall) * 0.2);
          this.v[idx] = Math.max(this.v[idx], 0.26 + fall * 0.16 + rng() * 0.05);
          this.wound[idx] = 0.08;
          this.woundVis[idx] = 1.0;
        }
      }
      this._wakeCircleNow(cy, cx, r + 2);
    }

    _recomputeSummaryStats() {
      const total = this.totalCells;
      const v = this.v;
      const w = this.wound;
      let sumV = 0;
      let sumW = 0;
      for (let i = 0; i < total; i++) {
        sumV += v[i];
        sumW += w[i];
      }
      this.lastMeanV = sumV / total;
      this.lastMeanWound = sumW / total;
    }

    step(opts) {
      const cfg = opts || {};
      const sparseMode = cfg.sparseMode !== undefined ? cfg.sparseMode : true;
      const tau = cfg.woundTau !== undefined ? cfg.woundTau : this.woundTau;
      this.woundTau = tau;
      if (cfg.F !== undefined) this.F = cfg.F;
      if (cfg.k !== undefined) this.k = cfg.k;

      const N = this.size;
      const total = this.totalCells;
      const prev = this.prev;
      const next = this.next;
      const u = this.u;
      const v = this.v;
      const uTmp = this.uTmp;
      const vTmp = this.vTmp;
      const wound = this.wound;
      const woundVis = this.woundVis;
      const Du = this.D_u;
      const Dv = this.D_v;
      const F = this.F;
      const Fk = F + this.k;

      if (!sparseMode) {
        // Dense S2 full-grid reference solve (every cell updated)
        let sumW = 0;
        let sumV = 0;
        for (let y = 0; y < N; y++) {
          const py = prev[y] * N;
          const cy = y * N;
          const ny = next[y] * N;
          for (let x = 0; x < N; x++) {
            const px = prev[x];
            const nx = next[x];
            const i = cy + x;
            const uc = u[i];
            const vc = v[i];

            const lu =
              0.20 * (u[py + x] + u[ny + x] + u[cy + px] + u[cy + nx]) +
              0.05 * (u[py + px] + u[py + nx] + u[ny + px] + u[ny + nx]) -
              uc;
            const lv =
              0.20 * (v[py + x] + v[ny + x] + v[cy + px] + v[cy + nx]) +
              0.05 * (v[py + px] + v[py + nx] + v[ny + px] + v[ny + nx]) -
              vc;

            const uvv = uc * vc * vc;
            let un = uc + Du * lu - uvv + F * (1.0 - uc);
            let vn = vc + Dv * lv + uvv - Fk * vc;
            if (un < 0) un = 0; else if (un > 1) un = 1;
            if (vn < 0) vn = 0; else if (vn > 1) vn = 1;

            uTmp[i] = un;
            vTmp[i] = vn;

            const delta = Math.abs(un - uc) + Math.abs(vn - vc);
            wound[i] = delta;
            const vis = Math.min(1.0, delta / Math.max(1e-5, tau * 14.0));
            woundVis[i] = vis > woundVis[i] ? vis : woundVis[i] * 0.90;
            this.activeMask[i] = 1;
            sumW += delta;
            sumV += vn;
          }
        }
        // Swap buffers
        this.u = uTmp;
        this.v = vTmp;
        this.uTmp = u;
        this.vTmp = v;
        this.activeCount = total;
        for (let i = 0; i < total; i++) this.activeList[i] = i;

        this.stepCount++;
        this.lastActiveCells = total;
        this.lastSparseSavedPct = 0.0;
        this.lastMeanWound = sumW / total;
        this.lastMeanV = sumV / total;
        return this.getTelemetry();
      }

      // -----------------------------------------------------------------------
      // Genuine Online Wound-Triggered Sparse S1/S2 PDE Loop
      // Only cells in activeList are evaluated; quiescent background is skipped!
      // -----------------------------------------------------------------------
      const aList = this.activeList;
      const aCount = this.activeCount;
      const nextMask = this.nextActive;
      this._nextCount = 0;

      // Pass 1: evaluate 9-pt stencil strictly on activeList
      for (let kIdx = 0; kIdx < aCount; kIdx++) {
        const i = aList[kIdx];
        const y = (i / N) | 0;
        const x = i - y * N;
        const py = prev[y] * N;
        const cy = y * N;
        const ny = next[y] * N;
        const px = prev[x];
        const nx = next[x];

        const uc = u[i];
        const vc = v[i];
        const lu =
          0.20 * (u[py + x] + u[ny + x] + u[cy + px] + u[cy + nx]) +
          0.05 * (u[py + px] + u[py + nx] + u[ny + px] + u[ny + nx]) -
          uc;
        const lv =
          0.20 * (v[py + x] + v[ny + x] + v[cy + px] + v[cy + nx]) +
          0.05 * (v[py + px] + v[py + nx] + v[ny + px] + v[ny + nx]) -
          vc;

        const uvv = uc * vc * vc;
        let un = uc + Du * lu - uvv + F * (1.0 - uc);
        let vn = vc + Dv * lv + uvv - Fk * vc;
        if (un < 0) un = 0; else if (un > 1) un = 1;
        if (vn < 0) vn = 0; else if (vn > 1) vn = 1;

        uTmp[kIdx] = un;
        vTmp[kIdx] = vn;
      }

      // Pass 2: commit active updates, measure local wound, build next active frontier
      let sumW = 0;
      const oldMask = this.activeMask;
      for (let kIdx = 0; kIdx < aCount; kIdx++) {
        const i = aList[kIdx];
        const un = uTmp[kIdx];
        const vn = vTmp[kIdx];
        const delta = Math.abs(un - u[i]) + Math.abs(vn - v[i]);
        u[i] = un;
        v[i] = vn;
        wound[i] = delta;
        sumW += delta;

        const vis = Math.min(1.0, delta / Math.max(1e-5, tau * 14.0));
        const nextVis = vis > woundVis[i] ? vis : woundVis[i] * 0.88;
        woundVis[i] = nextVis > 0.015 ? nextVis : 0.0;

        if (delta > tau) {
          this._markActiveWithHalo(i);
        }
        oldMask[i] = 0;
      }

      // Swap activeMask / activeList with nextActive / nextList
      this.activeMask = nextMask;
      this.nextActive = oldMask;
      this.activeList = this.nextList;
      this.nextList = aList;
      this.activeCount = this._nextCount;

      // Clear residual X-Ray glow strictly on cells that just became dormant
      for (let kIdx = 0; kIdx < aCount; kIdx++) {
        const i = this.nextList[kIdx];
        if (this.activeMask[i] === 0) {
          woundVis[i] = 0;
          wound[i] = 0;
        }
      }

      this.stepCount++;
      this.lastActiveCells = aCount;
      this.lastSparseSavedPct = ((total - aCount) / total) * 100.0;
      this.lastMeanWound = sumW / total;

      // Update meanV cheaply every 4 steps
      if ((this.stepCount & 3) === 0 || this.stepCount < 5) {
        let sumV = 0;
        for (let i = 0; i < total; i++) sumV += v[i];
        this.lastMeanV = sumV / total;
      }

      return this.getTelemetry();
    }

    getTelemetry() {
      const activityPct = Math.min(100, this.lastMeanV * 320);
      const woundPct = Math.min(100, this.lastMeanWound * 12000);
      return {
        mode: "gray_scott",
        presetKey: this.presetKey,
        presetName: GRAY_SCOTT_PRESETS[this.presetKey].label,
        stepCount: this.stepCount,
        activeCells: this.lastActiveCells,
        totalCells: this.totalCells,
        sparseSavedPct: this.lastSparseSavedPct,
        meanWound: this.lastMeanWound,
        meanV: this.lastMeanV,
        F: this.F,
        k: this.k,
        woundTau: this.woundTau,
        activityMetric: activityPct,
        secondaryMetric: activityPct,
        woundMetric: woundPct,
      };
    }
  }

  // ===========================================================================
  // ENGINE 2: 2D Incompressible Fluid Vorticity (Navier-Stokes Vortex Merger)
  // ===========================================================================
  class VortexFluidEngine {
    constructor(opts) {
      const cfg = opts || {};
      this.size = cfg.size || 96; // divisible by 4 for 3-level multigrid (96 -> 48 -> 24)
      this.gridW = this.size;
      this.gridH = this.size;
      this.totalCells = this.size * this.size;
      this.h = (2.0 * Math.PI) / this.size;
      this.inv2h = 0.5 / this.h;
      this.invH2 = 1.0 / (this.h * this.h);

      const nb = makePeriodicNeighbors(this.size);
      this.prev = nb.prev;
      this.next = nb.next;

      this.omega = new Float32Array(this.totalCells);
      this.omega1 = new Float32Array(this.totalCells);
      this.omegaBack = new Float32Array(this.totalCells);
      this.omegaNext = new Float32Array(this.totalCells);
      this.psi = new Float32Array(this.totalCells);
      this.ux = new Float32Array(this.totalCells);
      this.uy = new Float32Array(this.totalCells);
      this.wound = new Float32Array(this.totalCells);
      this.woundVis = new Float32Array(this.totalCells);

      this.activeMask = new Uint8Array(this.totalCells);
      this.nextActive = new Uint8Array(this.totalCells);

      // Multigrid scratch buffers for N, N/2, N/4
      const n1 = this.size;
      const n2 = (n1 / 2) | 0;
      const n3 = (n2 / 2) | 0;
      this._mg = {
        n1, n2, n3,
        nb1: nb,
        nb2: makePeriodicNeighbors(n2),
        nb3: makePeriodicNeighbors(n3),
        rhs1: new Float32Array(n1 * n1),
        res1: new Float32Array(n1 * n1),
        u2: new Float32Array(n2 * n2),
        rhs2: new Float32Array(n2 * n2),
        res2: new Float32Array(n2 * n2),
        u3: new Float32Array(n3 * n3),
        rhs3: new Float32Array(n3 * n3),
      };

      this.presetKey = cfg.preset || "merger";
      this.nu = VORTEX_PRESETS[this.presetKey].nu;
      this.dt = VORTEX_PRESETS[this.presetKey].dt;
      this.woundTau = cfg.woundTau !== undefined ? cfg.woundTau : 0.18;

      this.stepCount = 0;
      this.lastActiveCells = this.totalCells;
      this.lastSparseSavedPct = 0;
      this.lastMeanWound = 0;
      this.energy = 0;
      this.enstrophy = 0;
      this.initialEnergy = 1;
      this.initialEnstrophy = 1;

      this.reset(this.presetKey);
    }

    _smoothRB(u, rhs, N, nb, h2, iters, omegaSor) {
      const prev = nb.prev;
      const next = nb.next;
      const w = omegaSor;
      const oneMinusW = 1.0 - w;
      for (let it = 0; it < iters; it++) {
        for (let color = 0; color < 2; color++) {
          for (let y = 0; y < N; y++) {
            const py = prev[y] * N;
            const cy = y * N;
            const ny = next[y] * N;
            const xStart = (y + color) & 1;
            for (let x = xStart; x < N; x += 2) {
              const i = cy + x;
              const avg = 0.25 * (u[py + x] + u[ny + x] + u[cy + prev[x]] + u[cy + next[x]] + h2 * rhs[i]);
              u[i] = oneMinusW * u[i] + w * avg;
            }
          }
        }
      }
    }

    _computeResidual(u, rhs, res, N, nb, invH2) {
      const prev = nb.prev;
      const next = nb.next;
      for (let y = 0; y < N; y++) {
        const py = prev[y] * N;
        const cy = y * N;
        const ny = next[y] * N;
        for (let x = 0; x < N; x++) {
          const i = cy + x;
          const lap = (u[py + x] + u[ny + x] + u[cy + prev[x]] + u[cy + next[x]] - 4.0 * u[i]) * invH2;
          res[i] = rhs[i] + lap; // Solving -lap(u) = rhs => residual r = rhs - (-lap(u)) = rhs + lap(u)
        }
      }
    }

    _restrict(fine, coarse, Nc) {
      const Nf = Nc * 2;
      for (let yc = 0; yc < Nc; yc++) {
        const y0 = yc * 2;
        const r0 = y0 * Nf;
        const r1 = (y0 + 1) * Nf;
        const rc = yc * Nc;
        for (let xc = 0; xc < Nc; xc++) {
          const x0 = xc * 2;
          coarse[rc + xc] = 0.25 * (fine[r0 + x0] + fine[r0 + x0 + 1] + fine[r1 + x0] + fine[r1 + x0 + 1]);
        }
      }
    }

    _prolongAdd(coarse, fine, Nc, nbC) {
      const Nf = Nc * 2;
      const nextC = nbC.next;
      for (let yc = 0; yc < Nc; yc++) {
        const yn = nextC[yc];
        const rc0 = yc * Nc;
        const rc1 = yn * Nc;
        const rf0 = (yc * 2) * Nf;
        const rf1 = (yc * 2 + 1) * Nf;
        for (let xc = 0; xc < Nc; xc++) {
          const xn = nextC[xc];
          const c00 = coarse[rc0 + xc];
          const c10 = coarse[rc0 + xn];
          const c01 = coarse[rc1 + xc];
          const c11 = coarse[rc1 + xn];
          const xf = xc * 2;
          fine[rf0 + xf] += c00;
          fine[rf0 + xf + 1] += 0.5 * (c00 + c10);
          fine[rf1 + xf] += 0.5 * (c00 + c01);
          fine[rf1 + xf + 1] += 0.25 * (c00 + c10 + c01 + c11);
        }
      }
    }

    _zeroMean(arr) {
      const n = arr.length;
      let sum = 0;
      for (let i = 0; i < n; i++) sum += arr[i];
      const mean = sum / n;
      for (let i = 0; i < n; i++) arr[i] -= mean;
    }

    _solvePoisson(vCycles) {
      // Solve -lap(psi) = omega - mean(omega) via 3-level periodic multigrid V-cycle
      const mg = this._mg;
      const n1 = mg.n1;
      const n2 = mg.n2;
      const n3 = mg.n3;
      const h1 = this.h;
      const h2 = h1 * 2.0;
      const h3 = h1 * 4.0;
      const h1sq = h1 * h1;
      const h2sq = h2 * h2;
      const h3sq = h3 * h3;

      const rhs1 = mg.rhs1;
      const om = this.omega;
      let sum = 0;
      for (let i = 0; i < this.totalCells; i++) sum += om[i];
      const meanOm = sum / this.totalCells;
      for (let i = 0; i < this.totalCells; i++) rhs1[i] = om[i] - meanOm;

      const cycles = vCycles || 2;
      for (let c = 0; c < cycles; c++) {
        this._smoothRB(this.psi, rhs1, n1, mg.nb1, h1sq, 3, 1.35);
        this._computeResidual(this.psi, rhs1, mg.res1, n1, mg.nb1, 1.0 / h1sq);
        this._restrict(mg.res1, mg.rhs2, n2);

        mg.u2.fill(0);
        this._smoothRB(mg.u2, mg.rhs2, n2, mg.nb2, h2sq, 4, 1.35);
        this._computeResidual(mg.u2, mg.rhs2, mg.res2, n2, mg.nb2, 1.0 / h2sq);
        this._restrict(mg.res2, mg.rhs3, n3);

        mg.u3.fill(0);
        this._smoothRB(mg.u3, mg.rhs3, n3, mg.nb3, h3sq, 18, 1.55);
        this._zeroMean(mg.u3);

        this._prolongAdd(mg.u3, mg.u2, n3, mg.nb3);
        this._smoothRB(mg.u2, mg.rhs2, n2, mg.nb2, h2sq, 4, 1.35);

        this._prolongAdd(mg.u2, this.psi, n2, mg.nb2);
        this._smoothRB(this.psi, rhs1, n1, mg.nb1, h1sq, 4, 1.35);
      }
      this._zeroMean(this.psi);
    }

    _computeVelocityAndInvariants() {
      const N = this.size;
      const prev = this.prev;
      const next = this.next;
      const psi = this.psi;
      const ux = this.ux;
      const uy = this.uy;
      const om = this.omega;
      const inv2h = this.inv2h;

      let sumE = 0;
      let sumZ = 0;
      for (let y = 0; y < N; y++) {
        const py = prev[y] * N;
        const cy = y * N;
        const ny = next[y] * N;
        for (let x = 0; x < N; x++) {
          const i = cy + x;
          const uVal = (psi[ny + x] - psi[py + x]) * inv2h;
          const vVal = -(psi[cy + next[x]] - psi[cy + prev[x]]) * inv2h;
          ux[i] = uVal;
          uy[i] = vVal;
          sumE += 0.5 * (uVal * uVal + vVal * vVal);
          const w = om[i];
          sumZ += 0.5 * w * w;
        }
      }
      this.energy = sumE / this.totalCells;
      this.enstrophy = sumZ / this.totalCells;
    }

    _sampleBilinear(field, fx, fy) {
      const N = this.size;
      let wx = fx % N;
      if (wx < 0) wx += N;
      let wy = fy % N;
      if (wy < 0) wy += N;

      const x0 = wx | 0;
      const y0 = wy | 0;
      const x1 = x0 === N - 1 ? 0 : x0 + 1;
      const y1 = y0 === N - 1 ? 0 : y0 + 1;
      const tx = wx - x0;
      const ty = wy - y0;

      const r0 = y0 * N;
      const r1 = y1 * N;
      const f00 = field[r0 + x0];
      const f10 = field[r0 + x1];
      const f01 = field[r1 + x0];
      const f11 = field[r1 + x1];

      const top = f00 + (f10 - f00) * tx;
      const bot = f01 + (f11 - f01) * tx;
      return top + (bot - top) * ty;
    }

    _sampleBilinearWithBounds(field, fx, fy, out) {
      const N = this.size;
      let wx = fx % N;
      if (wx < 0) wx += N;
      let wy = fy % N;
      if (wy < 0) wy += N;

      const x0 = wx | 0;
      const y0 = wy | 0;
      const x1 = x0 === N - 1 ? 0 : x0 + 1;
      const y1 = y0 === N - 1 ? 0 : y0 + 1;
      const tx = wx - x0;
      const ty = wy - y0;

      const r0 = y0 * N;
      const r1 = y1 * N;
      const f00 = field[r0 + x0];
      const f10 = field[r0 + x1];
      const f01 = field[r1 + x0];
      const f11 = field[r1 + x1];

      const top = f00 + (f10 - f00) * tx;
      const bot = f01 + (f11 - f01) * tx;
      out[0] = top + (bot - top) * ty;
      let mn = f00;
      if (f10 < mn) mn = f10;
      if (f01 < mn) mn = f01;
      if (f11 < mn) mn = f11;
      let mx = f00;
      if (f10 > mx) mx = f10;
      if (f01 > mx) mx = f01;
      if (f11 > mx) mx = f11;
      out[1] = mn;
      out[2] = mx;
    }

    _markWoundHalo(mask, y, x) {
      const N = this.size;
      const py = this.prev[y] * N;
      const cy = y * N;
      const ny = this.next[y] * N;
      const px = this.prev[x];
      const nx = this.next[x];
      mask[py + px] = 1; mask[py + x] = 1; mask[py + nx] = 1;
      mask[cy + px] = 1; mask[cy + x] = 1; mask[cy + nx] = 1;
      mask[ny + px] = 1; mask[ny + x] = 1; mask[ny + nx] = 1;
    }

    _rebuildActiveMaskFromField(tau) {
      const N = this.size;
      const prev = this.prev;
      const next = this.next;
      const om = this.omega;
      const mask = this.activeMask;
      mask.fill(0);

      for (let y = 0; y < N; y++) {
        const py = prev[y] * N;
        const cy = y * N;
        const ny = next[y] * N;
        for (let x = 0; x < N; x++) {
          const i = cy + x;
          const gx = 0.5 * (om[cy + next[x]] - om[cy + prev[x]]);
          const gy = 0.5 * (om[ny + x] - om[py + x]);
          const grad = Math.hypot(gx, gy);
          const wSig = grad * 1.4 + Math.abs(om[i]) * 0.12;
          this.wound[i] = wSig;
          this.woundVis[i] = Math.min(1.0, wSig / Math.max(0.05, tau * 6.5));
          if (wSig > tau) {
            this._markWoundHalo(mask, y, x);
          }
        }
      }
    }

    wakeAll() {
      this.activeMask.fill(1);
    }

    clear() {
      this.omega.fill(0);
      this.psi.fill(0);
      this.ux.fill(0);
      this.uy.fill(0);
      this.wound.fill(0);
      this.woundVis.fill(0);
      this.activeMask.fill(0);
      this.stepCount = 0;
      this.energy = 0;
      this.enstrophy = 0;
      this.initialEnergy = 1e-6;
      this.initialEnstrophy = 1e-6;
      this.lastActiveCells = 0;
      this.lastSparseSavedPct = 100.0;
      this.lastMeanWound = 0;
    }

    reset(presetKey) {
      const pKey = presetKey && VORTEX_PRESETS[presetKey] ? presetKey : this.presetKey;
      const preset = VORTEX_PRESETS[pKey];
      this.presetKey = pKey;
      this.nu = preset.nu;
      this.dt = preset.dt;

      const N = this.size;
      const om = this.omega;
      om.fill(0);
      this.psi.fill(0);
      this.wound.fill(0);
      this.woundVis.fill(0);
      this.stepCount = 0;

      const twoPi = 2.0 * Math.PI;
      const pi = Math.PI;

      if (pKey === "dipole") {
        // Counter-rotating dipole translating across laminar fluid
        const sig2 = 0.25 * 0.25;
        for (let y = 0; y < N; y++) {
          const Y = (y / N) * twoPi;
          const row = y * N;
          for (let x = 0; x < N; x++) {
            const X = (x / N) * twoPi;
            const r1 = (X - (pi - 1.1)) * (X - (pi - 1.1)) + (Y - (pi - 0.36)) * (Y - (pi - 0.36));
            const r2 = (X - (pi - 1.1)) * (X - (pi - 1.1)) + (Y - (pi + 0.36)) * (Y - (pi + 0.36));
            om[row + x] = 8.5 * Math.exp(-r1 / (2.0 * sig2)) - 8.5 * Math.exp(-r2 / (2.0 * sig2));
          }
        }
      } else if (pKey === "jet") {
        // Compact localized double shear jet near vertical center
        for (let y = 0; y < N; y++) {
          const Y = (y / N) * twoPi;
          const row = y * N;
          const dy1 = Y - (pi - 0.28);
          const dy2 = Y - (pi + 0.28);
          const env1 = Math.exp(-(dy1 * dy1) / (2.0 * 0.095 * 0.095));
          const env2 = Math.exp(-(dy2 * dy2) / (2.0 * 0.095 * 0.095));
          for (let x = 0; x < N; x++) {
            const X = (x / N) * twoPi;
            const mod = 1.0 + 0.22 * Math.sin(3.0 * X) + 0.10 * Math.cos(2.0 * X);
            om[row + x] = (6.8 * env1 - 6.8 * env2) * mod;
          }
        }
      } else {
        // Canonical Co-Rotating Twin Gaussian Vortex Pair Merger (Paper 3 P1.2)
        const sig2 = 0.27 * 0.27;
        for (let y = 0; y < N; y++) {
          const Y = (y / N) * twoPi;
          const row = y * N;
          for (let x = 0; x < N; x++) {
            const X = (x / N) * twoPi;
            const r1 = (X - (pi - 0.56)) * (X - (pi - 0.56)) + (Y - pi) * (Y - pi);
            const r2 = (X - (pi + 0.56)) * (X - (pi + 0.56)) + (Y - pi) * (Y - pi);
            om[row + x] = 7.2 * Math.exp(-r1 / (2.0 * sig2)) + 7.2 * Math.exp(-r2 / (2.0 * sig2));
          }
        }
      }

      // Enforce periodic zero-mean compatibility? Subtract tiny uniform offset only in Poisson solver
      // so laminar background stays cleanly near 0 visually!
      this._solvePoisson(8);
      this._computeVelocityAndInvariants();
      this.initialEnergy = Math.max(1e-6, this.energy);
      this.initialEnstrophy = Math.max(1e-6, this.enstrophy);
      this._rebuildActiveMaskFromField(this.woundTau);

      let act = 0;
      for (let i = 0; i < this.totalCells; i++) act += this.activeMask[i];
      this.lastActiveCells = act;
      this.lastSparseSavedPct = ((this.totalCells - act) / this.totalCells) * 100.0;
    }

    interact(gx, gy, radius, dx, dy, altSign) {
      const N = this.size;
      const cx = ((Math.round(gx) % N) + N) % N;
      const cy = ((Math.round(gy) % N) + N) % N;
      const r = Math.max(2, Math.round(radius || 6));
      const sig2 = Math.max(2.0, (r * 0.55) * (r * 0.55));
      const speed = Math.hypot(dx || 0, dy || 0);
      const isDrag = speed > 0.35;
      const nx = isDrag ? (dx / speed) : 1.0;
      const ny = isDrag ? (dy / speed) : 0.0;
      // Normal to drag stroke produces a self-propelling vortex dipole!
      const px = -ny;
      const py = nx;
      const sign = altSign ? -1.0 : 1.0;
      const amp = isDrag ? Math.min(8.5, 3.8 + speed * 0.85) : 6.2 * sign;

      const span = r + 3;
      for (let oy = -span; oy <= span; oy++) {
        const y = ((cy + oy) % N + N) % N;
        const row = y * N;
        for (let ox = -span; ox <= span; ox++) {
          const x = ((cx + ox) % N + N) % N;
          const idx = row + x;
          if (isDrag) {
            const off = r * 0.48;
            const d1 = (ox - px * off) * (ox - px * off) + (oy - py * off) * (oy - py * off);
            const d2 = (ox + px * off) * (ox + px * off) + (oy + py * off) * (oy + py * off);
            const add = amp * (Math.exp(-d1 / (2.0 * sig2)) - Math.exp(-d2 / (2.0 * sig2)));
            this.omega[idx] = Math.max(-18, Math.min(18, this.omega[idx] + add * 0.45));
          } else {
            const d2 = ox * ox + oy * oy;
            if (d2 > span * span) continue;
            const add = amp * Math.exp(-d2 / (2.0 * sig2));
            this.omega[idx] = Math.max(-18, Math.min(18, this.omega[idx] + add * 0.55));
          }
          this.activeMask[idx] = 1;
          this.woundVis[idx] = Math.max(this.woundVis[idx], 0.9);
        }
      }
      // Refresh streamfunction quickly after user stir
      this._solvePoisson(2);
      this._computeVelocityAndInvariants();
      if (this.energy > this.initialEnergy) this.initialEnergy = this.energy;
      if (this.enstrophy > this.initialEnstrophy) this.initialEnstrophy = this.enstrophy;
    }

    step(opts) {
      const cfg = opts || {};
      const sparseMode = cfg.sparseMode !== undefined ? cfg.sparseMode : true;
      const tau = cfg.woundTau !== undefined ? cfg.woundTau : this.woundTau;
      this.woundTau = tau;
      if (cfg.nu !== undefined) this.nu = cfg.nu;
      if (cfg.dt !== undefined) this.dt = cfg.dt;

      const N = this.size;
      const total = this.totalCells;
      const prev = this.prev;
      const next = this.next;
      const om = this.omega;
      const om1 = this.omega1;
      const omNext = this.omegaNext;
      const ux = this.ux;
      const uy = this.uy;
      const actMask = this.activeMask;
      const nextMask = this.nextActive;
      const dt = this.dt;
      const scale = dt / this.h;
      const diffCoeff = Math.min(0.20, dt * this.nu * this.invH2);

      // Step 1: Semi-Lagrangian forward advection (sparse-gated when sparseMode=true)
      let activeEvaluated = 0;
      const bounds = [0, 0, 0];

      if (!sparseMode) {
        activeEvaluated = total;
        for (let y = 0; y < N; y++) {
          const row = y * N;
          for (let x = 0; x < N; x++) {
            const i = row + x;
            // RK2 midpoint backtrace for 2nd-order area-preserving advection
            const mx = x - 0.5 * ux[i] * scale;
            const my = y - 0.5 * uy[i] * scale;
            const um = this._sampleBilinear(ux, mx, my);
            const vm = this._sampleBilinear(uy, mx, my);
            om1[i] = this._sampleBilinear(om, x - um * scale, y - vm * scale);
          }
        }
        // Step 2: Matched RK2 BFECC backward correction + monotonicity clamp + viscosity
        let sumW = 0;
        for (let y = 0; y < N; y++) {
          const py = prev[y] * N;
          const cy = y * N;
          const ny = next[y] * N;
          for (let x = 0; x < N; x++) {
            const i = cy + x;
            const mx = x - 0.5 * ux[i] * scale;
            const my = y - 0.5 * uy[i] * scale;
            const um = this._sampleBilinear(ux, mx, my);
            const vm = this._sampleBilinear(uy, mx, my);
            const bx = x - um * scale;
            const by = y - vm * scale;
            this._sampleBilinearWithBounds(om, bx, by, bounds);

            const fx = x + 0.5 * ux[i] * scale;
            const fy = y + 0.5 * uy[i] * scale;
            const uf = this._sampleBilinear(ux, fx, fy);
            const vf = this._sampleBilinear(uy, fx, fy);
            const backVal = this._sampleBilinear(om1, x + uf * scale, y + vf * scale);
            let adv = om1[i] + 0.5 * (om[i] - backVal);
            if (adv < bounds[1]) adv = bounds[1];
            else if (adv > bounds[2]) adv = bounds[2];

            const lap = om1[py + x] + om1[ny + x] + om1[cy + prev[x]] + om1[cy + next[x]] - 4.0 * om1[i];
            let wn = adv + diffCoeff * lap;
            if (!Number.isFinite(wn)) wn = 0;
            if (wn > 25) wn = 25; else if (wn < -25) wn = -25;
            omNext[i] = wn;

            const dwDt = Math.abs(wn - om[i]) / Math.max(1e-4, dt);
            const gx = 0.5 * (om[cy + next[x]] - om[cy + prev[x]]);
            const gy = 0.5 * (om[ny + x] - om[py + x]);
            const wSig = 0.65 * dwDt + 1.35 * Math.hypot(gx, gy);
            this.wound[i] = wSig;
            const vis = Math.min(1.0, wSig / Math.max(0.05, tau * 6.5));
            this.woundVis[i] = vis > this.woundVis[i] ? vis : this.woundVis[i] * 0.88;
            actMask[i] = 1;
            sumW += wSig;
          }
        }
        for (let i = 0; i < total; i++) om[i] = omNext[i];
        this.lastMeanWound = sumW / total;
      } else {
        // Genuine Wound-Triggered Sparse S1/S2 Advection + Viscosity:
        // Calm laminar cells (actMask[i] === 0) stay frozen at S1 (skipped completely!)
        // Active vortex cores & merger filaments execute exact RK2 BFECC + viscous S2!
        om1.set(om);
        for (let y = 0; y < N; y++) {
          const row = y * N;
          for (let x = 0; x < N; x++) {
            const i = row + x;
            if (actMask[i] === 0) continue;
            const mx = x - 0.5 * ux[i] * scale;
            const my = y - 0.5 * uy[i] * scale;
            const um = this._sampleBilinear(ux, mx, my);
            const vm = this._sampleBilinear(uy, mx, my);
            om1[i] = this._sampleBilinear(om, x - um * scale, y - vm * scale);
          }
        }

        nextMask.fill(0);
        let sumW = 0;
        for (let y = 0; y < N; y++) {
          const py = prev[y] * N;
          const cy = y * N;
          const ny = next[y] * N;
          for (let x = 0; x < N; x++) {
            const i = cy + x;
            if (actMask[i] === 0) {
              omNext[i] = om[i];
              this.wound[i] = 0;
              this.woundVis[i] = this.woundVis[i] > 0.015 ? this.woundVis[i] * 0.84 : 0;
              continue;
            }
            activeEvaluated++;
            const mx = x - 0.5 * ux[i] * scale;
            const my = y - 0.5 * uy[i] * scale;
            const um = this._sampleBilinear(ux, mx, my);
            const vm = this._sampleBilinear(uy, mx, my);
            const bx = x - um * scale;
            const by = y - vm * scale;
            this._sampleBilinearWithBounds(om, bx, by, bounds);

            const fx = x + 0.5 * ux[i] * scale;
            const fy = y + 0.5 * uy[i] * scale;
            const uf = this._sampleBilinear(ux, fx, fy);
            const vf = this._sampleBilinear(uy, fx, fy);
            const backVal = this._sampleBilinear(om1, x + uf * scale, y + vf * scale);
            let adv = om1[i] + 0.5 * (om[i] - backVal);
            if (adv < bounds[1]) adv = bounds[1];
            else if (adv > bounds[2]) adv = bounds[2];

            const lap = om1[py + x] + om1[ny + x] + om1[cy + prev[x]] + om1[cy + next[x]] - 4.0 * om1[i];
            let wn = adv + diffCoeff * lap;
            if (!Number.isFinite(wn)) wn = 0;
            if (wn > 25) wn = 25; else if (wn < -25) wn = -25;
            omNext[i] = wn;

            // Vorticity-strain wound: |d(omega)/dt| + |grad(omega)|
            const dwDt = Math.abs(wn - om[i]) / Math.max(1e-4, dt);
            const gx = 0.5 * (om1[cy + next[x]] - om1[cy + prev[x]]);
            const gy = 0.5 * (om1[ny + x] - om1[py + x]);
            const wSig = 0.65 * dwDt + 1.35 * Math.hypot(gx, gy);
            this.wound[i] = wSig;
            const vis = Math.min(1.0, wSig / Math.max(0.05, tau * 6.5));
            this.woundVis[i] = vis > this.woundVis[i] ? vis : this.woundVis[i] * 0.88;
            sumW += wSig;

            if (wSig > tau) {
              this._markWoundHalo(nextMask, y, x);
            }
          }
        }

        for (let i = 0; i < total; i++) om[i] = omNext[i];
        this.activeMask = nextMask;
        this.nextActive = actMask;
        this.lastMeanWound = sumW / total;
      }

      // Step 3: Solve incompressible streamfunction Poisson equation + velocity + invariants
      this._solvePoisson(2);
      this._computeVelocityAndInvariants();

      this.stepCount++;
      this.lastActiveCells = activeEvaluated;
      this.lastSparseSavedPct = ((total - activeEvaluated) / total) * 100.0;
      return this.getTelemetry();
    }

    getTelemetry() {
      const eRet = Math.min(100, (this.energy / Math.max(1e-6, this.initialEnergy)) * 100);
      const zRet = Math.min(100, (this.enstrophy / Math.max(1e-6, this.initialEnstrophy)) * 100);
      const woundPct = Math.min(100, this.lastMeanWound * 90);
      return {
        mode: "vortex",
        presetKey: this.presetKey,
        presetName: VORTEX_PRESETS[this.presetKey].label,
        stepCount: this.stepCount,
        activeCells: this.lastActiveCells,
        totalCells: this.totalCells,
        sparseSavedPct: this.lastSparseSavedPct,
        meanWound: this.lastMeanWound,
        energy: this.energy,
        enstrophy: this.enstrophy,
        energyRetentionPct: eRet,
        enstrophyRetentionPct: zRet,
        nu: this.nu,
        woundTau: this.woundTau,
        activityMetric: eRet,
        secondaryMetric: zRet,
        woundMetric: woundPct,
      };
    }
  }

  // ===========================================================================
  // ENGINE 3: 262,144-Universe 2D Rule-Space Explorer (Paper 4 Ruliology)
  // ===========================================================================
  class RuleSpaceEngine {
    constructor(opts) {
      const cfg = opts || {};
      this.size = cfg.size || 128;
      this.gridW = this.size;
      this.gridH = this.size;
      this.totalCells = this.size * this.size;

      const nb = makePeriodicNeighbors(this.size);
      this.prev = nb.prev;
      this.next = nb.next;

      this.cells = new Uint8Array(this.totalCells);
      this.nextState = new Uint8Array(this.totalCells);
      this.age = new Uint8Array(this.totalCells);
      this.woundVis = new Float32Array(this.totalCells);

      this.activeMask = new Uint8Array(this.totalCells);
      this.nextActive = new Uint8Array(this.totalCells);
      this.activeList = new Int32Array(this.totalCells);
      this.nextList = new Int32Array(this.totalCells);
      this.activeCount = 0;

      this.presetKey = cfg.preset || "life";
      const p = RULE_PRESETS[this.presetKey] || RULE_PRESETS.life;
      this.bMask = p.bMask;
      this.sMask = p.sMask;

      this.stepCount = 0;
      this.aliveCells = 0;
      this.changedCells = 0;
      this.lastActiveCells = 0;
      this.lastSparseSavedPct = 0;
      this._seedCounter = 1337;

      this.reset(this.presetKey);
    }

    _markActiveWithHalo(idx) {
      const N = this.size;
      const y = (idx / N) | 0;
      const x = idx - y * N;
      const py = this.prev[y] * N;
      const cy = y * N;
      const ny = this.next[y] * N;
      const px = this.prev[x];
      const nx = this.next[x];
      const mask = this.nextActive;
      const list = this.nextList;
      let cnt = this._nextCount;

      const idxs = [
        py + px, py + x, py + nx,
        cy + px, cy + x, cy + nx,
        ny + px, ny + x, ny + nx,
      ];
      for (let j = 0; j < 9; j++) {
        const ii = idxs[j];
        if (mask[ii] === 0) {
          mask[ii] = 1;
          list[cnt++] = ii;
        }
      }
      this._nextCount = cnt;
    }

    _wakeCellNow(idx) {
      const N = this.size;
      const y = (idx / N) | 0;
      const x = idx - y * N;
      const py = this.prev[y] * N;
      const cy = y * N;
      const ny = this.next[y] * N;
      const px = this.prev[x];
      const nx = this.next[x];
      const idxs = [
        py + px, py + x, py + nx,
        cy + px, cy + x, cy + nx,
        ny + px, ny + x, ny + nx,
      ];
      for (let j = 0; j < 9; j++) {
        const ii = idxs[j];
        if (this.activeMask[ii] === 0) {
          this.activeMask[ii] = 1;
          this.activeList[this.activeCount++] = ii;
        }
      }
    }

    wakeAll() {
      const total = this.totalCells;
      this.activeCount = total;
      for (let i = 0; i < total; i++) {
        this.activeMask[i] = 1;
        this.activeList[i] = i;
      }
    }

    setRule(bMask, sMask, customPresetKey) {
      this.bMask = bMask & 511;
      this.sMask = sMask & 511;
      this.presetKey = customPresetKey || this._matchPresetKey(this.bMask, this.sMask);
      // Rule changed: wake all cells for 1 step so new transitions fire everywhere!
      this.wakeAll();
    }

    toggleBit(kind, n) {
      if (n < 0 || n > 8) return;
      if (kind === "B") this.bMask ^= 1 << n;
      else this.sMask ^= 1 << n;
      this.presetKey = this._matchPresetKey(this.bMask, this.sMask);
      this.wakeAll();
    }

    randomRule(seed) {
      const rng = createRng(seed !== undefined ? seed : ((Date.now() ^ (this._seedCounter++ * 2654435761)) >>> 0));
      // Full 262,144-rule space (avoiding trivial all-zero B=0 death rule and minimizing harsh B0 full-grid strobe)
      let bMask = 0;
      let sMask = (rng() * 512) | 0;
      const allowB0 = rng() < 0.08;
      while (bMask === 0) {
        bMask = (rng() * 512) | 0;
        if (!allowB0) bMask &= ~1;
      }
      this.bMask = bMask;
      this.sMask = sMask;
      this.presetKey = this._matchPresetKey(this.bMask, this.sMask);
      this.reseed("custom");
      return { bMask: this.bMask, sMask: this.sMask, ruleStr: formatRuleString(this.bMask, this.sMask) };
    }

    _matchPresetKey(bMask, sMask) {
      const keys = Object.keys(RULE_PRESETS);
      for (let i = 0; i < keys.length; i++) {
        const p = RULE_PRESETS[keys[i]];
        if (p.bMask === bMask && p.sMask === sMask) return p.key;
      }
      return "custom";
    }

    clear() {
      this.cells.fill(0);
      this.age.fill(0);
      this.woundVis.fill(0);
      this.activeMask.fill(0);
      this.activeCount = 0;
      this.stepCount = 0;
      this.aliveCells = 0;
      this.changedCells = 0;
      this.lastActiveCells = 0;
      this.lastSparseSavedPct = 100.0;
    }

    _setLive(y, x) {
      const N = this.size;
      const wy = ((y % N) + N) % N;
      const wx = ((x % N) + N) % N;
      const idx = wy * N + wx;
      if (this.cells[idx] === 0) {
        this.cells[idx] = 1;
        this.age[idx] = 1;
        this.woundVis[idx] = 1.0;
        this.aliveCells++;
        this._wakeCellNow(idx);
      }
    }

    _stampGlider(cy, cx, dir) {
      const pts = [
        [0, 1], [1, 2], [2, 0], [2, 1], [2, 2],
      ];
      const sx = (dir & 1) ? -1 : 1;
      const sy = (dir & 2) ? -1 : 1;
      for (let i = 0; i < pts.length; i++) {
        this._setLive(cy + pts[i][0] * sy, cx + pts[i][1] * sx);
      }
    }

    reseed(styleOverride) {
      this.clear();
      const N = this.size;
      const half = (N / 2) | 0;
      const rng = createRng(this._seedCounter++);
      const preset = RULE_PRESETS[this.presetKey];
      const style = styleOverride || (preset ? preset.seedStyle : "life_colony");

      if (style === "tiny_seed") {
        // Compact 4x4 seed for explosive rules like Seeds (B2/S)
        const pts = [[0, 0], [0, 1], [1, 0], [1, 2], [2, 1], [-1, 1]];
        for (let i = 0; i < pts.length; i++) this._setLive(half + pts[i][0], half + pts[i][1]);
      } else if (style === "replicator") {
        // HighLife iconic 12-cell Replicator + 2 orbiting gliders!
        const rep = [
          [0, 2], [0, 3], [0, 4],
          [1, 1], [1, 4],
          [2, 0], [2, 4],
          [3, 0], [3, 3],
          [4, 0], [4, 1], [4, 2],
        ];
        for (let i = 0; i < rep.length; i++) this._setLive(half - 2 + rep[i][0], half - 2 + rep[i][1]);
        this._stampGlider(half - 24, half - 24, 0);
        this._stampGlider(half + 20, half + 20, 3);
      } else if (style === "voting_disc") {
        // Majority/symmetric rules (Day&Night, Anneal): dense core + textured rim coalesces into rich living islands
        const r = 22;
        for (let dy = -r; dy <= r; dy++) {
          for (let dx = -r; dx <= r; dx++) {
            const d2 = dx * dx + dy * dy;
            if (d2 <= r * r && rng() < (d2 < 160 ? 0.64 : 0.56)) {
              this._setLive(half + dy, half + dx);
            }
          }
        }
      } else if (style === "amoeba_disc") {
        // Diamoeba (B35678/S5678): 0.63 central density forms expanding faceted diamond amoebas!
        const r = 18;
        for (let dy = -r; dy <= r; dy++) {
          for (let dx = -r; dx <= r; dx++) {
            if (dx * dx + dy * dy <= r * r && rng() < 0.63) {
              this._setLive(half + dy, half + dx);
            }
          }
        }
      } else if (style === "morley_soup") {
        // Morley (B368/S245): classic Morley puffer/breeder clusters + localized soup
        const r = 18;
        for (let dy = -r; dy <= r; dy++) {
          for (let dx = -r; dx <= r; dx++) {
            if (dx * dx + dy * dy <= r * r && rng() < 0.34) {
              this._setLive(half + dy, half + dx);
            }
          }
        }
        // Plus Morley's famous slow-puffer seed motif
        const puf = [[0, 1], [0, 2], [1, 0], [1, 3], [2, 0], [2, 3], [3, 1], [3, 2], [3, 4], [4, 2]];
        for (let i = 0; i < puf.length; i++) this._setLive(half - 24 + puf[i][0], half + puf[i][1]);
      } else {
        // Life / Custom: R-pentomino + Acorn + 4 gliders (localized high-complexity colony!)
        const rPent = [[0, 1], [0, 2], [1, 0], [1, 1], [2, 1]];
        for (let i = 0; i < rPent.length; i++) this._setLive(half - 1 + rPent[i][0], half - 1 + rPent[i][1]);
        const acorn = [[0, 1], [1, 3], [2, 0], [2, 1], [2, 4], [2, 5], [2, 6]];
        for (let i = 0; i < acorn.length; i++) this._setLive(half - 16 + acorn[i][0], half + 12 + acorn[i][1]);
        this._stampGlider(half - 28, half - 28, 0);
        this._stampGlider(half + 26, half - 26, 2);
        this._stampGlider(half - 26, half + 26, 1);
        this._stampGlider(half + 24, half + 24, 3);
      }

      // If B0 is set, empty space activates
      if ((this.bMask & 1) !== 0) this.wakeAll();
      this.lastActiveCells = this.activeCount;
      this.lastSparseSavedPct = ((this.totalCells - this.activeCount) / this.totalCells) * 100.0;
    }

    reset(presetKey) {
      if (presetKey && RULE_PRESETS[presetKey]) {
        const p = RULE_PRESETS[presetKey];
        this.presetKey = p.key;
        this.bMask = p.bMask;
        this.sMask = p.sMask;
      }
      this.reseed();
    }

    interact(gx, gy, radius) {
      const N = this.size;
      const cx = ((Math.round(gx) % N) + N) % N;
      const cy = ((Math.round(gy) % N) + N) % N;
      const r = Math.max(1, Math.round(radius || 5));

      if (r <= 4) {
        // Drop a crisp glider!
        this._stampGlider(cy - 1, cx - 1, (this.stepCount + cx + cy) & 3);
        return;
      }

      const r2 = r * r;
      const rng = createRng((this.stepCount * 2654435761 + cx * 131 + cy * 17) >>> 0);
      for (let dy = -r; dy <= r; dy++) {
        for (let dx = -r; dx <= r; dx++) {
          if (dx * dx + dy * dy <= r2 && rng() < 0.36) {
            this._setLive(cy + dy, cx + dx);
          }
        }
      }
    }

    step(opts) {
      const cfg = opts || {};
      const sparseMode = cfg.sparseMode !== undefined ? cfg.sparseMode : true;
      const N = this.size;
      const total = this.totalCells;
      const prev = this.prev;
      const next = this.next;
      const cells = this.cells;
      const nextState = this.nextState;
      const age = this.age;
      const woundVis = this.woundVis;
      const bMask = this.bMask;
      const sMask = this.sMask;
      const strobeB0 = (bMask & 1) !== 0;

      if (!sparseMode || strobeB0) {
        let alive = 0;
        let changed = 0;
        for (let y = 0; y < N; y++) {
          const py = prev[y] * N;
          const cy = y * N;
          const ny = next[y] * N;
          for (let x = 0; x < N; x++) {
            const px = prev[x];
            const nx = next[x];
            const i = cy + x;
            const c = cells[i];
            const nSum =
              cells[py + px] + cells[py + x] + cells[py + nx] +
              cells[cy + px] +                 cells[cy + nx] +
              cells[ny + px] + cells[ny + x] + cells[ny + nx];
            const nxt = c ? ((sMask >>> nSum) & 1) : ((bMask >>> nSum) & 1);
            nextState[i] = nxt;
            alive += nxt;
            if (nxt !== c) {
              changed++;
              woundVis[i] = 1.0;
              age[i] = nxt ? 1 : 0;
            } else {
              woundVis[i] = woundVis[i] > 0.02 ? woundVis[i] * 0.80 : 0;
              if (nxt && age[i] < 255) age[i]++;
            }
            this.activeMask[i] = 1;
          }
        }
        for (let i = 0; i < total; i++) cells[i] = nextState[i];
        this.activeCount = total;
        for (let i = 0; i < total; i++) this.activeList[i] = i;

        this.stepCount++;
        this.aliveCells = alive;
        this.changedCells = changed;
        this.lastActiveCells = total;
        this.lastSparseSavedPct = 0.0;
        return this.getTelemetry();
      }

      // -----------------------------------------------------------------------
      // Genuine Bit-Exact Change-Gated Sparse CA Loop
      // Only cells in activeList (changed cells + 3x3 Moore halo) are evaluated!
      // -----------------------------------------------------------------------
      const aList = this.activeList;
      const aCount = this.activeCount;
      const oldMask = this.activeMask;
      const nextMask = this.nextActive;
      this._nextCount = 0;

      // Pass 1: evaluate outer-totalistic rule strictly on activeList
      for (let kIdx = 0; kIdx < aCount; kIdx++) {
        const i = aList[kIdx];
        const y = (i / N) | 0;
        const x = i - y * N;
        const py = prev[y] * N;
        const cy = y * N;
        const ny = next[y] * N;
        const px = prev[x];
        const nx = next[x];

        const c = cells[i];
        const nSum =
          cells[py + px] + cells[py + x] + cells[py + nx] +
          cells[cy + px] +                 cells[cy + nx] +
          cells[ny + px] + cells[ny + x] + cells[ny + nx];
        nextState[kIdx] = c ? ((sMask >>> nSum) & 1) : ((bMask >>> nSum) & 1);
      }

      // Pass 2: commit active changes, maintain exact aliveCells & active frontier
      let changed = 0;
      let aliveDelta = 0;
      for (let kIdx = 0; kIdx < aCount; kIdx++) {
        const i = aList[kIdx];
        const prevVal = cells[i];
        const newVal = nextState[kIdx];
        if (newVal !== prevVal) {
          cells[i] = newVal;
          aliveDelta += newVal ? 1 : -1;
          changed++;
          age[i] = newVal ? 1 : 0;
          woundVis[i] = 1.0;
          this._markActiveWithHalo(i);
        } else {
          if (newVal && age[i] < 255) age[i]++;
          const dec = woundVis[i] * 0.78;
          woundVis[i] = dec > 0.02 ? dec : 0;
        }
        oldMask[i] = 0;
      }

      this.aliveCells = Math.max(0, this.aliveCells + aliveDelta);
      this.activeMask = nextMask;
      this.nextActive = oldMask;
      this.activeList = this.nextList;
      this.nextList = aList;
      this.activeCount = this._nextCount;

      // Clear residual X-Ray glow on cells leaving the active set so quiescent regions return to crisp paper
      for (let kIdx = 0; kIdx < aCount; kIdx++) {
        const i = this.nextList[kIdx];
        if (this.activeMask[i] === 0) woundVis[i] = 0;
      }

      this.stepCount++;
      this.changedCells = changed;
      this.lastActiveCells = aCount;
      this.lastSparseSavedPct = ((total - aCount) / total) * 100.0;
      return this.getTelemetry();
    }

    getTelemetry() {
      const alivePct = (this.aliveCells / this.totalCells) * 100.0;
      const changePct = Math.min(100, (this.changedCells / this.totalCells) * 500.0);
      const ruleId = ((this.bMask & 511) << 9) | (this.sMask & 511);
      return {
        mode: "rules",
        presetKey: this.presetKey,
        presetName: RULE_PRESETS[this.presetKey] ? RULE_PRESETS[this.presetKey].label : "Custom",
        stepCount: this.stepCount,
        activeCells: this.lastActiveCells,
        totalCells: this.totalCells,
        sparseSavedPct: this.lastSparseSavedPct,
        meanWound: this.changedCells / this.totalCells,
        bMask: this.bMask,
        sMask: this.sMask,
        ruleId,
        ruleStr: formatRuleString(this.bMask, this.sMask),
        aliveCells: this.aliveCells,
        alivePct,
        changedCells: this.changedCells,
        activityMetric: Math.min(100, alivePct * 2.5),
        secondaryMetric: alivePct,
        woundMetric: changePct,
      };
    }
  }

  const VitaPhysicsEngine = {
    GRAY_SCOTT_PRESETS,
    VORTEX_PRESETS,
    RULE_PRESETS,
    formatRuleString,
    parseRuleString,
    GrayScottEngine,
    VortexFluidEngine,
    RuleSpaceEngine,
  };

  root.VitaPhysicsEngine = VitaPhysicsEngine;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = VitaPhysicsEngine;
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
