/**
 * VITA GPS-Free Self-Assembling Swarm (Wolfram W1 + W5)
 *
 * 240 decentralized agents in continuous 2D space [-1, 1]^2 with ZERO global GPS
 * and ZERO central controller:
 *   1. Strict Local Relative-Neighbor Consensus (continuous generalization of Sobel/Banach):
 *        u_hat_i = sum_{j in N(i)} w_ij * (u_j - dp_ij) / sum_{j in N(i)} w_ij
 *      where dp_ij = p_j - p_i is measured ONLY within local sensing radius R_sense
 *      (accelerated via O(N) uniform spatial hash grid).
 *   2. Broadcast Compact Formation DNA D(u, v):
 *      6 analytic/SDF formations (`vita`, `ring`, `star`, `chevron`, `butterfly`, `hex`).
 *      Agents evaluate D(u_i, v_i) locally, migrate along local DNA/frontier gradients
 *      with SPH-like soft collision repulsion, diffuse local vacancy demand across N(i),
 *      and settle into calm low-energy equilibrium.
 *   3. Autonomous 50%–80% Loss Recovery & Uncalibrated Recruit Integration:
 *      Surviving agents maintain holographic coordinate consensus (auto-promoting a
 *      surviving anchor if the seed is lost), close ranks to cover the full shape,
 *      and calibrate newly spawned edge recruits via local neighbor consensus.
 */
(function (root) {
  "use strict";

  const GRID_RES = 64;
  const ARENA_HALF_SIZE = 0.94;
  const DNA_EXTENT = 0.88; // DNA grid spans [-0.88, +0.88]^2
  const DNA_SPAN = DNA_EXTENT * 2.0;

  const FORMATIONS = [
    { id: "vita", label: "VITA", name: "VITA Glyph" },
    { id: "ring", label: "Ring", name: "Annulus Ring" },
    { id: "star", label: "Star", name: "5-Point Star" },
    { id: "chevron", label: "Chevron", name: "V-Wing Chevron" },
    { id: "butterfly", label: "Butterfly", name: "Twin-Wing Butterfly" },
    { id: "hex", label: "Hex", name: "Crystalline Hexagon" },
  ];

  function createRng(seed) {
    if (seed === undefined || seed === null) return Math.random;
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // ---------------------------------------------------------------------------
  // Analytic Distance Primitives for the 6 Broadcast Formation DNAs
  // ---------------------------------------------------------------------------
  function distToSegment(px, py, ax, ay, bx, by) {
    const abx = bx - ax;
    const aby = by - ay;
    const apx = px - ax;
    const apy = py - ay;
    const len2 = abx * abx + aby * aby;
    let t = len2 > 1e-12 ? (apx * abx + apy * aby) / len2 : 0;
    if (t < 0) t = 0;
    else if (t > 1) t = 1;
    const dx = px - (ax + abx * t);
    const dy = py - (ay + aby * t);
    return Math.hypot(dx, dy);
  }

  function sdBox(px, py, cx, cy, hx, hy) {
    const dx = Math.abs(px - cx) - hx;
    const dy = Math.abs(py - cy) - hy;
    const outD = Math.hypot(Math.max(dx, 0), Math.max(dy, 0));
    const inD = Math.min(Math.max(dx, dy), 0);
    return outD + inD;
  }

  function sdCapsule(px, py, ax, ay, bx, by, r) {
    return distToSegment(px, py, ax, ay, bx, by) - r;
  }

  function evalShapeSDF(id, u, v) {
    if (id === "vita") {
      // Crisp bold modernist architectural "V I T A" letters in [-0.74, 0.74] x [-0.30, 0.30]
      const r = 0.058;
      // V
      let d = Math.min(
        sdCapsule(u, v, -0.71, -0.25, -0.57, 0.25, r),
        sdCapsule(u, v, -0.43, -0.25, -0.57, 0.25, r)
      );
      // I (stem + clean top/bottom bars)
      d = Math.min(
        d,
        sdCapsule(u, v, -0.24, -0.25, -0.24, 0.25, r),
        sdCapsule(u, v, -0.31, -0.25, -0.17, -0.25, r * 0.82),
        sdCapsule(u, v, -0.31, 0.25, -0.17, 0.25, r * 0.82)
      );
      // T
      d = Math.min(
        d,
        sdCapsule(u, v, -0.05, -0.25, 0.25, -0.25, r),
        sdCapsule(u, v, 0.10, -0.25, 0.10, 0.25, r)
      );
      // A
      d = Math.min(
        d,
        sdCapsule(u, v, 0.37, 0.25, 0.54, -0.25, r),
        sdCapsule(u, v, 0.71, 0.25, 0.54, -0.25, r),
        sdCapsule(u, v, 0.44, 0.06, 0.64, 0.06, r * 0.84)
      );
      return d;
    }

    if (id === "ring") {
      const r = Math.hypot(u, v);
      return Math.abs(r - 0.50) - 0.155;
    }

    if (id === "star") {
      // Exact 5-point star signed distance via polar fold
      const r = Math.hypot(u, v);
      const ang = Math.atan2(v, u) + Math.PI * 0.5;
      const sector = (2 * Math.PI) / 5;
      let a = ((ang % sector) + sector) % sector;
      if (a > sector * 0.5) a = sector - a;
      const px = r * Math.cos(a);
      const py = r * Math.sin(a);
      // Outer vertex (0.72, 0), inner valley at angle sector/2 with radius 0.31
      const ax = 0.72;
      const ay = 0.0;
      const bx = 0.31 * Math.cos(sector * 0.5);
      const by = 0.31 * Math.sin(sector * 0.5);
      const ex = bx - ax;
      const ey = by - ay;
      const segD = distToSegment(px, py, ax, ay, bx, by);
      // Cross product determines inside vs outside
      const cross = ex * (py - ay) - ey * (px - ax);
      return cross >= 0 ? -segD : segD;
    }

    if (id === "chevron") {
      // Swept autonomous drone V-wing chevron
      const r = 0.125;
      const leftWing = sdCapsule(u, v, 0.0, -0.44, -0.62, 0.30, r);
      const rightWing = sdCapsule(u, v, 0.0, -0.44, 0.62, 0.30, r);
      const nose = sdBox(u, v, 0.0, -0.32, 0.09, 0.14);
      return Math.min(leftWing, rightWing, nose);
    }

    if (id === "butterfly") {
      // Organic symmetric twin-wing butterfly
      const au = Math.abs(u);
      // Upper wing ellipse centered at (0.37, -0.18), tilted slightly
      const ux = (au - 0.36) * 0.92 + (v + 0.18) * 0.38;
      const uy = -(au - 0.36) * 0.38 + (v + 0.18) * 0.92;
      const upper = Math.hypot(ux / 0.38, uy / 0.27) * 0.31 - 0.31;
      // Lower wing ellipse centered at (0.31, 0.25)
      const lx = (au - 0.30) * 0.94 - (v - 0.24) * 0.34;
      const ly = (au - 0.30) * 0.34 + (v - 0.24) * 0.94;
      const lower = Math.hypot(lx / 0.29, ly / 0.23) * 0.25 - 0.25;
      // Thorax body
      const body = sdCapsule(u, v, 0, -0.34, 0, 0.34, 0.078);
      return Math.min(upper, lower, body);
    }

    // "hex": Crystalline regular hexagon (R = 0.64)
    const kx = -0.866025404;
    const ky = 0.5;
    const kz = 0.577350269;
    let px = Math.abs(u);
    let py = Math.abs(v);
    const dot = 2.0 * Math.min(kx * px + ky * py, 0.0);
    px -= dot * kx;
    py -= dot * ky;
    px -= Math.max(-kz * 0.58, Math.min(kz * 0.58, px));
    py -= 0.58;
    return Math.hypot(px, py) * Math.sign(py);
  }

  // ---------------------------------------------------------------------------
  // Compact Broadcast Formation DNA Compiler (64x64 SDF + Gradients + Sample Sites)
  // ---------------------------------------------------------------------------
  const DNA_CACHE = Object.create(null);

  function compileFormationDNA(formationId) {
    if (DNA_CACHE[formationId]) return DNA_CACHE[formationId];

    const N = GRID_RES;
    const sdf = new Float32Array(N * N);
    const gradX = new Float32Array(N * N);
    const gradY = new Float32Array(N * N);
    const step = DNA_SPAN / (N - 1);
    const eps = 0.006;

    let insideCells = 0;
    for (let j = 0; j < N; j++) {
      const v = -DNA_EXTENT + j * step;
      for (let i = 0; i < N; i++) {
        const u = -DNA_EXTENT + i * step;
        const d = evalShapeSDF(formationId, u, v);
        sdf[j * N + i] = d;
        if (d <= 0) insideCells++;

        // Analytic-smooth central difference gradient of SDF
        const gx = (evalShapeSDF(formationId, u + eps, v) - evalShapeSDF(formationId, u - eps, v)) / (2 * eps);
        const gy = (evalShapeSDF(formationId, u, v + eps) - evalShapeSDF(formationId, u, v - eps)) / (2 * eps);
        const gn = Math.hypot(gx, gy);
        if (gn > 1e-6) {
          gradX[j * N + i] = gx / gn;
          gradY[j * N + i] = gy / gn;
        }
      }
    }

    // Subsampled interior coverage probe sites (every 3rd cell inside the shape)
    const sampleSites = [];
    for (let j = 1; j < N - 1; j += 3) {
      const v = -DNA_EXTENT + j * step;
      for (let i = 1; i < N - 1; i += 3) {
        const u = -DNA_EXTENT + i * step;
        if (sdf[j * N + i] <= 0.005) {
          sampleSites.push(u, v);
        }
      }
    }

    const shapeArea = insideCells * step * step;
    const meta = FORMATIONS.find((f) => f.id === formationId) || FORMATIONS[0];
    const dna = {
      id: formationId,
      name: meta.name,
      label: meta.label,
      res: N,
      extent: DNA_EXTENT,
      step,
      sdf,
      gradX,
      gradY,
      shapeArea: Math.max(0.15, shapeArea),
      sampleSites: new Float32Array(sampleSites),
      nSites: sampleSites.length >> 1,
      payloadBytes: N * N * 2, // compact int16 SDF broadcast payload (~8 KB)
    };

    DNA_CACHE[formationId] = dna;
    return dna;
  }

  /**
   * Bilinear local DNA lookup at agent's own internal morphogen coordinate (u, v).
   */
  function sampleDNA(dna, u, v, out) {
    const N = dna.res;
    const fx = ((u + dna.extent) / DNA_SPAN) * (N - 1);
    const fy = ((v + dna.extent) / DNA_SPAN) * (N - 1);

    if (fx < 0 || fx > N - 1 || fy < 0 || fy > N - 1) {
      // Smoothly pull back toward origin when outside [-extent, extent]
      const r = Math.hypot(u, v);
      const cu = Math.max(-dna.extent, Math.min(dna.extent, u));
      const cv = Math.max(-dna.extent, Math.min(dna.extent, v));
      const cfx = ((cu + dna.extent) / DNA_SPAN) * (N - 1);
      const cfy = ((cv + dna.extent) / DNA_SPAN) * (N - 1);
      const ix = Math.max(0, Math.min(N - 1, Math.round(cfx)));
      const iy = Math.max(0, Math.min(N - 1, Math.round(cfy)));
      const edgeD = dna.sdf[iy * N + ix];
      const extD = Math.hypot(u - cu, v - cv);
      out.sdf = Math.max(0, edgeD) + extD;
      out.gx = r > 1e-6 ? u / r : 1;
      out.gy = r > 1e-6 ? v / r : 0;
      return out;
    }

    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const x1 = x0 + 1 < N ? x0 + 1 : N - 1;
    const y1 = y0 + 1 < N ? y0 + 1 : N - 1;
    const tx = fx - x0;
    const ty = fy - y0;
    const w00 = (1 - tx) * (1 - ty);
    const w10 = tx * (1 - ty);
    const w01 = (1 - tx) * ty;
    const w11 = tx * ty;

    const i00 = y0 * N + x0;
    const i10 = y0 * N + x1;
    const i01 = y1 * N + x0;
    const i11 = y1 * N + x1;

    out.sdf = w00 * dna.sdf[i00] + w10 * dna.sdf[i10] + w01 * dna.sdf[i01] + w11 * dna.sdf[i11];
    let gx = w00 * dna.gradX[i00] + w10 * dna.gradX[i10] + w01 * dna.gradX[i01] + w11 * dna.gradX[i11];
    let gy = w00 * dna.gradY[i00] + w10 * dna.gradY[i10] + w01 * dna.gradY[i01] + w11 * dna.gradY[i11];
    const gn = Math.hypot(gx, gy);
    if (gn > 1e-6) {
      gx /= gn;
      gy /= gn;
    }
    out.gx = gx;
    out.gy = gy;
    return out;
  }

  // 8 compass probe unit vectors for strictly local unfilled-DNA frontier detection
  const PROBE_DIRS = new Float32Array([
    1, 0,
    0.70710678, 0.70710678,
    0, 1,
    -0.70710678, 0.70710678,
    -1, 0,
    -0.70710678, -0.70710678,
    0, -1,
    0.70710678, -0.70710678,
  ]);

  // ---------------------------------------------------------------------------
  // Decentralized GPS-Free Swarm Engine (O(N) Spatial Hash + Local Consensus)
  // ---------------------------------------------------------------------------
  class GPSFreeSwarmEngine {
    constructor(options = {}) {
      this.totalAgents = options.nAgents ?? 240;
      this.senseRadius = options.senseRadius ?? 0.28;
      this.sensorNoise = options.sensorNoise ?? 0.002;
      this.rng = createRng(options.seed ?? null);

      const N = this.totalAgents;

      // Physical state (NEVER read by agents as global GPS!)
      this.px = new Float64Array(N);
      this.py = new Float64Array(N);
      this.vx = new Float64Array(N);
      this.vy = new Float64Array(N);
      this.alive = new Uint8Array(N);

      // Strictly local agent internal state (body-frame morphogen chart)
      this.u = new Float64Array(N);
      this.v = new Float64Array(N);
      this.conf = new Float32Array(N);
      this.wound = new Float32Array(N);
      this.shock = new Float32Array(N);
      this.vac = new Float32Array(N);
      this.inShape = new Uint8Array(N);
      this.settled = new Uint8Array(N);
      this.deg = new Uint16Array(N);

      // Scratch next-step buffers
      this._u = new Float64Array(N);
      this._v = new Float64Array(N);
      this._conf = new Float32Array(N);
      this._vac = new Float32Array(N);
      this._fx = new Float64Array(N);
      this._fy = new Float64Array(N);
      this._consErr = new Float32Array(N);
      this._occMask = new Uint8Array(8);
      this._dnaTmp = { sdf: 0, gx: 0, gy: 0 };

      // Fast O(N) spatial hash grid (16x16 bins covering [-1.2, 1.2]^2)
      this._hashRes = 16;
      this._hashHead = new Int32Array(this._hashRes * this._hashRes);
      this._hashNext = new Int32Array(N);

      // Cached sparse neighbor edges for rendering (pairs [i0, j0, i1, j1, ...])
      this.edges = new Int32Array(N * 12);
      this.edgeCount = 0;

      // Visual shockwave rings from cursor blasts (purely visual)
      this.blastRings = [];

      // Self-elected surviving anchor index (holds local frame reference)
      this.anchorIdx = 0;
      this.stepCount = 0;

      // Telemetry cache
      this._lastTelemetry = {
        aliveAgents: N,
        totalAgents: N,
        formationCoveragePct: 0,
        inFormationPct: 0,
        spatialCoveragePct: 0,
        meanWound: 1,
        consensusError: 0,
        quiescentPct: 0,
        stepCount: 0,
      };

      this.dna = compileFormationDNA(options.formation || "vita");
      this.reseed();
    }

    // The arena and its guide share the current anchor's coordinate frame.
    // This is stage geometry; the agents still use their own local estimates.
    getFormationOrigin() {
      const a = this.anchorIdx;
      if (a < 0 || !this.alive[a]) return { x: 0, y: 0 };
      return { x: this.px[a] - this.u[a], y: this.py[a] - this.v[a] };
    }

    setFormation(formationId) {
      this.dna = compileFormationDNA(formationId);
      // Wake all living agents with a gentle morphogenetic transition pulse
      for (let i = 0; i < this.totalAgents; i++) {
        if (this.alive[i]) {
          this.shock[i] = Math.max(this.shock[i], 0.45);
          this.settled[i] = 0;
        }
      }
      this._computeTelemetry();
    }

    setSenseRadius(r) {
      this.senseRadius = Math.max(0.14, Math.min(0.48, Number(r) || 0.28));
    }

    setSensorNoise(noise) {
      this.sensorNoise = Math.max(0.0, Math.min(0.04, Number(noise) || 0));
    }

    /**
     * Spawn all N agents freshly scattered in [-0.84, 0.84]^2 around 1 central seed organizer
     * with scrambled uncalibrated internal coordinates (zero GPS!).
     */
    reseed() {
      const N = this.totalAgents;
      const rng = this.rng;
      this.stepCount = 0;
      this.blastRings.length = 0;

      for (let i = 0; i < N; i++) {
        this.alive[i] = 1;
        // Uniform disk/box scatter in [-0.80, 0.80]^2
        this.px[i] = (rng() * 2 - 1) * 0.78;
        this.py[i] = (rng() * 2 - 1) * 0.78;
        this.vx[i] = 0;
        this.vy[i] = 0;
        // Scrambled uncalibrated internal coordinates
        this.u[i] = (rng() * 2 - 1) * 0.6;
        this.v[i] = (rng() * 2 - 1) * 0.6;
        this.conf[i] = 0.0;
        this.wound[i] = 1.4;
        this.shock[i] = 0.8;
        this.vac[i] = 0.2;
        this.inShape[i] = 0;
        this.settled[i] = 0;
        this.deg[i] = 0;
      }

      // Plant 1 single seed organizer near center carrying local origin (u=0, v=0)
      this.anchorIdx = 0;
      this.px[0] = (rng() * 2 - 1) * 0.06;
      this.py[0] = (rng() * 2 - 1) * 0.06;
      this.u[0] = 0.0;
      this.v[0] = 0.0;
      this.conf[0] = 1.0;

      this._buildSpatialHash();
      this._computeTelemetry();
    }

    /**
     * Scramble all currently living agents into random scatter & wipe their local (u, v) calibration
     * (except 1 self-elected seed organizer near center).
     */
    scatter() {
      const N = this.totalAgents;
      const rng = this.rng;
      let bestAnchor = -1;
      let bestR = Infinity;

      for (let i = 0; i < N; i++) {
        if (!this.alive[i]) continue;
        this.px[i] = (rng() * 2 - 1) * 0.78;
        this.py[i] = (rng() * 2 - 1) * 0.78;
        this.vx[i] = (rng() * 2 - 1) * 0.15;
        this.vy[i] = (rng() * 2 - 1) * 0.15;
        this.u[i] = (rng() * 2 - 1) * 0.6;
        this.v[i] = (rng() * 2 - 1) * 0.6;
        this.conf[i] = 0.0;
        this.wound[i] = 1.6;
        this.shock[i] = 0.9;
        this.settled[i] = 0;

        const r = Math.hypot(this.px[i], this.py[i]);
        if (r < bestR) {
          bestR = r;
          bestAnchor = i;
        }
      }

      if (bestAnchor !== -1) {
        this.anchorIdx = bestAnchor;
        this.px[bestAnchor] *= 0.2;
        this.py[bestAnchor] *= 0.2;
        this.u[bestAnchor] = 0.0;
        this.v[bestAnchor] = 0.0;
        this.conf[bestAnchor] = 1.0;
      }

      this._buildSpatialHash();
      this._computeTelemetry();
    }

    /**
     * Interactive cursor shockwave blast at arena position (nx, ny) in [-1, 1]^2.
     * Flings agents outward, injects high local wound, and scrambles their local (u, v) calibration
     * so they must re-sync from surviving neighbors via local consensus!
     * (Optional `destroy = true` removes agents inside core radius.)
     */
    blastCircle(nx, ny, radius = 0.24, destroy = false) {
      const N = this.totalAgents;
      const rng = this.rng;
      const origin = this.getFormationOrigin();
      const rOuter = radius * 1.45;
      let aliveCount = 0;
      for (let i = 0; i < N; i++) if (this.alive[i]) aliveCount++;

      let hit = 0;
      for (let i = 0; i < N; i++) {
        if (!this.alive[i]) continue;
        const dx = this.px[i] - nx;
        const dy = this.py[i] - ny;
        const d = Math.hypot(dx, dy);
        if (d > rOuter) continue;

        if (destroy && d < radius * 0.8 && aliveCount > 16) {
          this.alive[i] = 0;
          this.wound[i] = 0;
          aliveCount--;
          hit++;
          continue;
        }

        const dirX = d > 1e-4 ? dx / d : Math.cos(rng() * Math.PI * 2);
        const dirY = d > 1e-4 ? dy / d : Math.sin(rng() * Math.PI * 2);
        const strength = 1.0 - d / rOuter;

        // Fling outward outside blast zone & corrupt local estimate
        const push = (radius * 1.15 - d) * 0.65;
        if (push > 0) {
          const x = Math.max(origin.x - ARENA_HALF_SIZE, Math.min(origin.x + ARENA_HALF_SIZE, this.px[i] + dirX * push));
          const y = Math.max(origin.y - ARENA_HALF_SIZE, Math.min(origin.y + ARENA_HALF_SIZE, this.py[i] + dirY * push));
          // Account for the brush displacement just as the integration step does.
          this.u[i] += x - this.px[i];
          this.v[i] += y - this.py[i];
          this.px[i] = x;
          this.py[i] = y;
        }
        this.vx[i] += dirX * (0.45 + 0.85 * strength);
        this.vy[i] += dirY * (0.45 + 0.85 * strength);
        this.shock[i] = Math.max(this.shock[i], 1.2 + 0.8 * strength);
        this.wound[i] = Math.min(2.0, Math.max(this.wound[i], 1.3 + 0.7 * strength));
        this.settled[i] = 0;

        if (i !== this.anchorIdx && d < radius) {
          this.u[i] += (rng() * 2 - 1) * 0.35;
          this.v[i] += (rng() * 2 - 1) * 0.35;
          this.conf[i] *= 0.2;
        }
        hit++;
      }

      this._ensureAnchorAlive();
      this.blastRings.push({ x: nx, y: ny, r: radius * 0.35, maxR: radius * 1.35, alpha: 0.9 });
      if (this.blastRings.length > 8) this.blastRings.shift();
      this._computeTelemetry();
      return hit;
    }

    /**
     * Catastrophic agent loss: destroys `frac` (e.g. 0.50 or 0.80) of living agents
     * along a sweeping spatial directional front so surviving agents must close ranks
     * and autonomously reform the entire missing shape!
     */
    wipeFraction(frac = 0.5) {
      const N = this.totalAgents;
      const rng = this.rng;
      const aliveList = [];
      for (let i = 0; i < N; i++) {
        if (this.alive[i]) aliveList.push(i);
      }
      if (aliveList.length <= 16) return { wiped: 0, remaining: aliveList.length };

      // Pick a random sweep axis so destruction visibly removes a massive contiguous side
      const ang = rng() * Math.PI * 2;
      const ax = Math.cos(ang);
      const ay = Math.sin(ang);

      const scored = aliveList.map((idx) => ({
        idx,
        proj: this.px[idx] * ax + this.py[idx] * ay + (rng() * 2 - 1) * 0.08,
      }));
      scored.sort((a, b) => b.proj - a.proj);

      const minKeep = Math.min(aliveList.length, Math.max(24, Math.round(this.totalAgents * 0.16)));
      const targetKill = Math.min(
        aliveList.length - minKeep,
        Math.max(1, Math.round(aliveList.length * frac))
      );

      for (let k = 0; k < targetKill; k++) {
        const idx = scored[k].idx;
        this.alive[idx] = 0;
        this.wound[idx] = 0;
        this.settled[idx] = 0;
      }

      // Spike local frontier wound on surviving agents
      for (let k = targetKill; k < scored.length; k++) {
        const idx = scored[k].idx;
        const frontierProx = Math.max(0, 1.0 - (k - targetKill) / Math.max(12, scored.length * 0.35));
        this.shock[idx] = Math.max(this.shock[idx], 0.55 + 1.25 * frontierProx);
        this.wound[idx] = Math.min(2.0, Math.max(this.wound[idx], 0.7 + 1.1 * frontierProx));
        this.settled[idx] = 0;
      }

      this._ensureAnchorAlive();
      this._buildSpatialHash();
      this._computeTelemetry();
      return { wiped: targetKill, remaining: aliveList.length - targetKill };
    }

    /**
     * Spawn fresh UNCALIBRATED recruit drones along the outer rim to replace lost units.
     * Recruits start with zero GPS and scrambled (u, v), then sync via local neighbor consensus!
     */
    replenishSwarm() {
      const N = this.totalAgents;
      const rng = this.rng;
      const origin = this.getFormationOrigin();
      let recruited = 0;

      for (let i = 0; i < N; i++) {
        if (this.alive[i]) continue;
        const ang = rng() * Math.PI * 2;
        const rad = 0.72 + rng() * 0.17;
        this.alive[i] = 1;
        this.px[i] = origin.x + Math.cos(ang) * rad;
        this.py[i] = origin.y + Math.sin(ang) * rad;
        this.vx[i] = -Math.cos(ang) * 0.2;
        this.vy[i] = -Math.sin(ang) * 0.2;
        // Completely uncalibrated local coordinates!
        this.u[i] = (rng() * 2 - 1) * 0.7;
        this.v[i] = (rng() * 2 - 1) * 0.7;
        this.conf[i] = 0.0;
        this.wound[i] = 1.7;
        this.shock[i] = 1.0;
        this.vac[i] = 0.0;
        this.inShape[i] = 0;
        this.settled[i] = 0;
        recruited++;
      }

      this._ensureAnchorAlive();
      this._buildSpatialHash();
      this._computeTelemetry();
      return recruited;
    }

    /**
     * Decentralized leader handover: if the current seed organizer was killed,
     * promote the highest-confidence surviving calibrated agent while preserving
     * its ALREADY-CONSENSUS (u, v) frame (zero holographic coordinate jump!).
     */
    _ensureAnchorAlive() {
      if (this.anchorIdx >= 0 && this.anchorIdx < this.totalAgents && this.alive[this.anchorIdx]) {
        this.conf[this.anchorIdx] = 1.0;
        return;
      }
      let best = -1;
      let bestScore = -Infinity;
      for (let i = 0; i < this.totalAgents; i++) {
        if (!this.alive[i]) continue;
        const score = this.conf[i] * 2.0 - Math.hypot(this.u[i], this.v[i]) * 0.3;
        if (score > bestScore) {
          bestScore = score;
          best = i;
        }
      }
      if (best !== -1) {
        this.anchorIdx = best;
        // If no calibrated agent survived, establish fresh origin at this survivor
        if (this.conf[best] < 0.15) {
          this.u[best] = 0.0;
          this.v[best] = 0.0;
        }
        this.conf[best] = 1.0;
      }
    }

    // -------------------------------------------------------------------------
    // O(N) Uniform Spatial Hash Grid ([-1.2, 1.2]^2)
    // -------------------------------------------------------------------------
    _buildSpatialHash(origin = this.getFormationOrigin()) {
      const H = this._hashRes;
      const head = this._hashHead;
      const next = this._hashNext;
      head.fill(-1);

      const invSpan = H / 2.4;
      for (let i = 0; i < this.totalAgents; i++) {
        if (!this.alive[i]) continue;
        let bx = Math.floor((this.px[i] - origin.x + 1.2) * invSpan);
        let by = Math.floor((this.py[i] - origin.y + 1.2) * invSpan);
        if (bx < 0) bx = 0; else if (bx >= H) bx = H - 1;
        if (by < 0) by = 0; else if (by >= H) by = H - 1;
        const cell = by * H + bx;
        next[i] = head[cell];
        head[cell] = i;
      }
    }

    // -------------------------------------------------------------------------
    // Core Strictly Local Swarm Consensus + Self-Assembly Step
    // -------------------------------------------------------------------------
    step(options = {}) {
      const dt = options.dt ?? 0.042;
      const noise = options.sensorNoise ?? this.sensorNoise;
      const R = options.senseRadius ?? this.senseRadius;
      const R2 = R * R;
      const rng = this.rng;
      const N = this.totalAgents;

      this._ensureAnchorAlive();
      const origin = this.getFormationOrigin();
      this._buildSpatialHash(origin);
      const minX = origin.x - ARENA_HALF_SIZE, maxX = origin.x + ARENA_HALF_SIZE;
      const minY = origin.y - ARENA_HALF_SIZE, maxY = origin.y + ARENA_HALF_SIZE;

      const H = this._hashRes;
      const cellSize = 2.4 / H;
      const binRad = Math.ceil(R / cellSize);
      const head = this._hashHead;
      const next = this._hashNext;
      const invSpan = H / 2.4;

      const px = this.px;
      const py = this.py;
      const vx = this.vx;
      const vy = this.vy;
      const uArr = this.u;
      const vArr = this.v;
      const confArr = this.conf;
      const vacArr = this.vac;
      const aliveArr = this.alive;

      const nextU = this._u;
      const nextV = this._v;
      const nextConf = this._conf;
      const nextVac = this._vac;
      const fxArr = this._fx;
      const fyArr = this._fy;
      const errArr = this._consErr;
      const occMask = this._occMask;
      const dnaTmp = this._dnaTmp;

      // Count alive for adaptive SPH pressure range? NO — use purely local neighbor degree!
      // Local adaptive repulsion radius expands gently when an agent sees sparse neighbors (< 9)
      // so surviving 20% agents after an 80% wipe automatically close ranks and cover the full shape!
      let edgePtr = 0;
      const maxEdges = this.edges.length;

      for (let i = 0; i < N; i++) {
        fxArr[i] = 0;
        fyArr[i] = 0;
        errArr[i] = 0;
        if (!aliveArr[i]) {
          nextU[i] = 0;
          nextV[i] = 0;
          nextConf[i] = 0;
          nextVac[i] = 0;
          this.deg[i] = 0;
          continue;
        }

        const xi = px[i];
        const yi = py[i];
        let bx0 = Math.floor((xi - origin.x + 1.2) * invSpan);
        let by0 = Math.floor((yi - origin.y + 1.2) * invSpan);
        if (bx0 < 0) bx0 = 0; else if (bx0 >= H) bx0 = H - 1;
        if (by0 < 0) by0 = 0; else if (by0 >= H) by0 = H - 1;

        const minBx = Math.max(0, bx0 - binRad);
        const maxBx = Math.min(H - 1, bx0 + binRad);
        const minBy = Math.max(0, by0 - binRad);
        const maxBy = Math.min(H - 1, by0 + binRad);

        // Pass 1 over local neighborhood N(i):
        //   - Relative-displacement coordinate consensus (W1 + W5)
        //   - Local neighbor count & sector occupancy for frontier probing
        //   - Soft SPH pairwise collision avoidance & pressure equalization
        let wSum = 0.0;
        let sumU = 0.0;
        let sumV = 0.0;
        let maxNbrConf = 0.0;
        let degCount = 0;
        let closeCount = 0;
        let repX = 0.0;
        let repY = 0.0;
        let vacGradX = 0.0;
        let vacGradY = 0.0;
        let vacSum = 0.0;
        let maxNbrVac = 0.0;
        let edgesAdded = 0;

        occMask.fill(0);

        // Adaptive local repulsion range based strictly on agent i's OWN previous neighbor count!
        const prevDeg = this.deg[i];
        const sparseBoost = prevDeg < 10 ? 1.0 + (10 - prevDeg) * 0.085 : 1.0;
        const rPress = Math.min(R * 0.96, 0.145 * sparseBoost);
        const rCore = 0.068;

        for (let by = minBy; by <= maxBy; by++) {
          const row = by * H;
          for (let bx = minBx; bx <= maxBx; bx++) {
            for (let j = head[row + bx]; j !== -1; j = next[j]) {
              if (j === i) continue;
              const dx = px[j] - xi;
              const dy = py[j] - yi;
              const d2 = dx * dx + dy * dy;
              if (d2 >= R2 || d2 < 1e-12) continue;

              const d = Math.sqrt(d2);
              degCount++;

              // Record subtle neighbor-graph edge (i < j, up to 5 edges per node for crisp rendering)
              if (j > i && edgesAdded < 5 && edgePtr + 2 <= maxEdges && d < R * 0.85) {
                this.edges[edgePtr++] = i;
                this.edges[edgePtr++] = j;
                edgesAdded++;
              }

              // Strictly local relative displacement measurement (+ optional sensor noise)
              const mDx = noise > 0 ? dx + (rng() * 2 - 1) * noise : dx;
              const mDy = noise > 0 ? dy + (rng() * 2 - 1) * noise : dy;

              // Confidence-weighted Banach local consensus: u_hat = mean(u_j - dp_ij)
              const cj = confArr[j];
              if (cj > maxNbrConf) maxNbrConf = cj;
              const wij = (1.0 - d / R + 0.15) * (0.04 + cj * cj);
              wSum += wij;
              sumU += wij * (uArr[j] - mDx);
              sumV += wij * (vArr[j] - mDy);

              // Track local sector occupancy for frontier vacancy detection
              if (d < 0.26) {
                if (d < 0.13) closeCount++;
                const ang = Math.atan2(dy, dx);
                const oct = ((Math.round((ang / (Math.PI * 2)) * 8) % 8) + 8) & 7;
                occMask[oct] = 1;
              }

              // Soft collision avoidance + SPH density equalization
              const invD = 1.0 / d;
              if (d < rPress) {
                const q = 1.0 - d / rPress;
                let mag = 1.15 * q * q;
                if (d < rCore) {
                  const qc = 1.0 - d / rCore;
                  mag += 3.8 * qc;
                }
                repX -= dx * invD * mag;
                repY -= dy * invD * mag;
              }

              // Local harmonic vacancy diffusion (W5)
              const vj = vacArr[j];
              vacSum += vj;
              if (vj > maxNbrVac) maxNbrVac = vj;
              if (vj > vacArr[i] + 0.025) {
                const dv = vj - vacArr[i];
                vacGradX += dx * invD * dv;
                vacGradY += dy * invD * dv;
              }
            }
          }
        }

        this.deg[i] = degCount;

        // --- 1. Update Local Body-Frame Coordinate (u, v) via Contractive Consensus ---
        let ui = uArr[i];
        let vi = vArr[i];
        let ci = confArr[i];
        let err = 0.0;

        if (i === this.anchorIdx) {
          // Anchor holds its body-frame reference (ZERO global GPS!)
          // If the anchor itself is pushed by neighbors/DNA motion, it updates its own (u,v)
          // by its exact local odometry delta (dp_self) so the formation stays stationary!
          ci = 1.0;
        } else if (degCount > 0 && wSum > 1e-9) {
          const uHat = sumU / wSum;
          const vHat = sumV / wSum;
          err = Math.hypot(uHat - ui, vHat - vi);
          const alphaC = ci < 0.4 ? 0.72 : 0.52;
          ui = ui + alphaC * (uHat - ui);
          vi = vi + alphaC * (vHat - vi);
          ci = Math.min(1.0, Math.max(ci * 0.92, maxNbrConf * 0.965));
        } else {
          // Isolated straggler (0 neighbors within R_sense): lose confidence & seek nearest beacon
          ci *= 0.94;
          err = 0.45;
          let nearJ = -1;
          let nearD2 = Infinity;
          for (let j = 0; j < N; j++) {
            if (j === i || !aliveArr[j]) continue;
            const ddx = px[j] - xi;
            const ddy = py[j] - yi;
            const dd2 = ddx * ddx + ddy * ddy;
            if (dd2 < nearD2) {
              nearD2 = dd2;
              nearJ = j;
            }
          }
          if (nearJ !== -1 && nearD2 > 1e-8) {
            const nd = Math.sqrt(nearD2);
            fxArr[i] += ((px[nearJ] - xi) / nd) * 2.1;
            fyArr[i] += ((py[nearJ] - yi) / nd) * 2.1;
          }
        }

        nextU[i] = ui;
        nextV[i] = vi;
        nextConf[i] = ci;
        errArr[i] = err;

        // --- 2. Local Broadcast Formation DNA Evaluation at (ui, vi) ---
        sampleDNA(this.dna, ui, vi, dnaTmp);
        const dSdf = dnaTmp.sdf;
        const gx = dnaTmp.gx;
        const gy = dnaTmp.gy;

        let fx = fxArr[i] + repX;
        let fy = fyArr[i] + repY;

        // Outside target DNA -> strong contractive migration inward along -grad(SDF)
        if (ci > 0.08) {
          if (dSdf > 0.0) {
            const pull = Math.min(4.2, 1.55 + 4.8 * dSdf);
            fx -= gx * pull;
            fy -= gy * pull;
          } else {
            // Soft boundary adhesion keeps outer edge razor crisp without squashing interior
            if (dSdf > -0.025) {
              fx -= gx * 0.35;
              fy -= gy * 0.35;
            }
          }

          // Local Frontier Vacancy Probing (8 compass sectors around own (ui, vi)!)
          // Detects nearby unfilled DNA pockets (including across V-I-T-A letter gaps!)
          let frontX = 0.0;
          let frontY = 0.0;
          let emptyInDnaCount = 0;
          const probeR1 = 0.145;
          const probeR2 = 0.26;
          const pTmp = { sdf: 0, gx: 0, gy: 0 };

          for (let k = 0; k < 8; k++) {
            if (occMask[k]) continue;
            const dxk = PROBE_DIRS[k * 2];
            const dyk = PROBE_DIRS[k * 2 + 1];
            sampleDNA(this.dna, ui + dxk * probeR1, vi + dyk * probeR1, pTmp);
            if (pTmp.sdf <= -0.004) {
              frontX += dxk;
              frontY += dyk;
              emptyInDnaCount++;
            } else {
              // Second-ring lookahead lets sparse clusters bridge narrow gaps (e.g. V-I-T-A)
              sampleDNA(this.dna, ui + dxk * probeR2, vi + dyk * probeR2, pTmp);
              if (pTmp.sdf <= -0.008) {
                frontX += dxk * 0.95;
                frontY += dyk * 0.95;
                emptyInDnaCount++;
              }
            }
          }

          if (emptyInDnaCount > 0) {
            const fn = Math.hypot(frontX, frontY);
            if (fn > 1e-5) {
              const fScale = dSdf <= 0.08 ? 1.85 : 0.45;
              fx += (frontX / fn) * fScale;
              fy += (frontY / fn) * fScale;
            }
          }

          // Diffuse vacancy demand locally across neighbor graph N(i)
          const localDemand = emptyInDnaCount > 0 ? Math.min(1.0, 0.45 + emptyInDnaCount * 0.16) : 0.0;
          const nbrVac = degCount > 0 ? Math.max(maxNbrVac * 0.88, (vacSum / degCount) * 0.94) : 0.0;
          nextVac[i] = Math.max(localDemand, nbrVac * 0.92);

          // Interior agents drift gently up local vacancy gradient toward empty wings/letters
          if (closeCount >= 1 && (vacGradX !== 0 || vacGradY !== 0)) {
            const vgNorm = Math.hypot(vacGradX, vacGradY);
            const vMag = Math.min(1.55, vgNorm * 1.8);
            fx += (vacGradX / (vgNorm + 1e-6)) * vMag;
            fy += (vacGradY / (vgNorm + 1e-6)) * vMag;
          }
        } else {
          nextVac[i] = 0;
        }

        // Tiny local thermal jitter only when uncalibrated or wounded (breaks perfect deadlocks)
        if (this.wound[i] > 0.35 || dSdf > 0.02) {
          fx += (rng() * 2 - 1) * 0.12;
          fy += (rng() * 2 - 1) * 0.12;
        }

        fxArr[i] = fx;
        fyArr[i] = fy;
      }

      this.edgeCount = edgePtr >> 1;

      // Pass 2: Overdamped contractive physics integration + local odometry for anchor
      const maxSpeed = 1.65;
      const damp = Math.exp(-4.6 * dt);

      for (let i = 0; i < N; i++) {
        if (!aliveArr[i]) continue;

        let nvx = vx[i] * damp + fxArr[i] * dt;
        let nvy = vy[i] * damp + fyArr[i] * dt;
        const spd = Math.hypot(nvx, nvy);
        if (spd > maxSpeed) {
          const s = maxSpeed / spd;
          nvx *= s;
          nvy *= s;
        }

        const oldX = px[i];
        const oldY = py[i];
        let nx = oldX + nvx * dt;
        let ny = oldY + nvy * dt;

        // Keep the whole target inside the arena even after an anchor handover.
        if (nx < minX) { nx = minX; nvx *= -0.3; }
        else if (nx > maxX) { nx = maxX; nvx *= -0.3; }
        if (ny < minY) { ny = minY; nvy *= -0.3; }
        else if (ny > maxY) { ny = maxY; nvy *= -0.3; }

        const dpx = nx - oldX;
        const dpy = ny - oldY;

        px[i] = nx;
        py[i] = ny;
        vx[i] = nvx;
        vy[i] = nvy;

        // Every agent advances its local coordinate by its OWN wheel/inertial odometry step (dpx, dpy)!
        // Zero global GPS: only integrates its own incremental velocity vector!
        uArr[i] = nextU[i] + dpx;
        vArr[i] = nextV[i] + dpy;
        confArr[i] = nextConf[i];
        vacArr[i] = nextVac[i];

        // Evaluate local wound sensor
        sampleDNA(this.dna, uArr[i], vArr[i], dnaTmp);
        const outDist = Math.max(0, dnaTmp.sdf);
        this.inShape[i] = dnaTmp.sdf <= 0.04 ? 1 : 0;

        this.shock[i] *= 0.90;
        if (this.shock[i] < 0.01) this.shock[i] = 0;

        const wVal = Math.min(
          2.0,
          outDist * 3.2 + errArr[i] * 3.0 + spd * 0.35 + this.shock[i] + (1.0 - confArr[i]) * 0.9
        );
        this.wound[i] = this.wound[i] * 0.65 + wVal * 0.35;
        this.settled[i] = this.inShape[i] && this.wound[i] < 0.24 && spd < 0.14 ? 1 : 0;
      }

      // Decay visual blast shockwave rings
      for (let k = this.blastRings.length - 1; k >= 0; k--) {
        const br = this.blastRings[k];
        br.r += (br.maxR - br.r) * 0.22;
        br.alpha *= 0.86;
        if (br.alpha < 0.03) this.blastRings.splice(k, 1);
      }

      this.stepCount++;
      this._computeTelemetry();
    }

    // -------------------------------------------------------------------------
    // External Observer Telemetry (Reads True Intrinsic Frame — NEVER fed to agents!)
    // -------------------------------------------------------------------------
    _computeTelemetry() {
      const N = this.totalAgents;
      const aliveArr = this.alive;
      let aliveCount = 0;
      let inFormCount = 0;
      let woundSum = 0;
      let consErrSum = 0;
      let quiescentCount = 0;

      // Intrinsic body-frame origin anchored by current anchor agent
      const { x: originX, y: originY } = this.getFormationOrigin();

      const tmp = this._dnaTmp;
      for (let i = 0; i < N; i++) {
        if (!aliveArr[i]) continue;
        aliveCount++;
        const trueU = this.px[i] - originX;
        const trueV = this.py[i] - originY;
        sampleDNA(this.dna, trueU, trueV, tmp);
        if (tmp.sdf <= 0.055) inFormCount++;
        woundSum += this.wound[i];
        consErrSum += Math.hypot(this.u[i] - trueU, this.v[i] - trueV);
        if (this.settled[i]) quiescentCount++;
      }

      // Spatial area coverage across canonical formation sample sites
      const sites = this.dna.sampleSites;
      const nSites = this.dna.nSites;
      const coverR = Math.min(0.24, Math.max(0.115, 1.38 * Math.sqrt(this.dna.shapeArea / Math.max(18, aliveCount))));
      const coverR2 = coverR * coverR;
      let coveredSites = 0;

      for (let s = 0; s < nSites; s++) {
        const su = sites[s * 2];
        const sv = sites[s * 2 + 1];
        const targetX = originX + su;
        const targetY = originY + sv;
        let hit = false;
        for (let i = 0; i < N; i++) {
          if (!aliveArr[i]) continue;
          const dx = this.px[i] - targetX;
          const dy = this.py[i] - targetY;
          if (dx * dx + dy * dy <= coverR2) {
            hit = true;
            break;
          }
        }
        if (hit) coveredSites++;
      }

      const inFormationPct = aliveCount > 0 ? (100 * inFormCount) / aliveCount : 0;
      const spatialCoveragePct = nSites > 0 ? (100 * coveredSites) / nSites : 0;
      const formationCoveragePct = 0.5 * inFormationPct + 0.5 * spatialCoveragePct;

      this._lastTelemetry = {
        aliveAgents: aliveCount,
        totalAgents: N,
        formationCoveragePct,
        inFormationPct,
        spatialCoveragePct,
        meanWound: aliveCount > 0 ? woundSum / aliveCount : 0,
        consensusError: aliveCount > 0 ? consErrSum / aliveCount : 0,
        quiescentPct: aliveCount > 0 ? (100 * quiescentCount) / aliveCount : 0,
        stepCount: this.stepCount,
      };
      return this._lastTelemetry;
    }

    getTelemetry() {
      return this._lastTelemetry;
    }
  }

  const VitaSwarmEngine = {
    FORMATIONS,
    GPSFreeSwarmEngine,
    compileFormationDNA,
    sampleDNA,
    createRng,
  };

  root.VitaSwarmEngine = VitaSwarmEngine;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = VitaSwarmEngine;
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
