/**
 * VITA Wound-Triggered Maze Re-Planner — Paper 1 System-1 / System-2 Surprise Gate
 *
 * Strictly local 4-neighbor Bellman consistency & minimal parent-dependency
 * wound invalidation + incremental relaxation (exact dynamic shortest-path).
 *
 *   - System 1 (Frozen): Once converged, active set is empty (0 compute, 100% sparse).
 *   - System 2 (Wound-Triggered Local Repair): Dropping a wall or punching a tunnel
 *     wakes ONLY cells whose Bellman parent or distance changed, propagating a local
 *     invalidation + relaxation wavefront strictly inside the wounded basin while
 *     intact corridors stay frozen.
 *
 * Dual Browser/Node UMD wrapper (`window.VitaMazeEngine` & `module.exports`).
 */
(function (root) {
  "use strict";

  const V_INF = 1e6;
  const DIRS = [
    [-1, 0], // 0: N
    [1, 0],  // 1: S
    [0, -1], // 2: W
    [0, 1],  // 3: E
  ];

  // Deterministic PRNG (Mulberry32)
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  class WoundMazeEngine {
    constructor(options = {}) {
      this.size = this._normalizeSize(options.size ?? 31);
      this.braiding = options.braiding ?? 0.30;
      this.sparseMode = options.sparseMode ?? true;
      this.seed = options.seed ?? 1337;

      this._allocate(this.size);
      this.generateMaze(this.seed);
    }

    _normalizeSize(s) {
      const n = Math.max(15, Math.min(61, Math.round(s)));
      return n % 2 === 0 ? n + 1 : n;
    }

    _allocate(size) {
      this.size = size;
      this.H = size;
      this.W = size;
      this.N = size * size;

      // Wall states: 0 = passable, 1 = maze wall, 2 = user-dropped shock wall
      this.wall = new Uint8Array(this.N);
      this.baseWall = new Uint8Array(this.N);

      // Exact Bellman value field V[i] (distance to goal) & parent index (-1 if none/goal/wall)
      this.V = new Float32Array(this.N);
      this.parent = new Int32Array(this.N);

      // Wound energy (visual + telemetry) & active S2 state:
      // active[i]: 0 = System-1 frozen, 1 = S2 invalidating, 2 = S2 relaxing
      this.wound = new Float32Array(this.N);
      this.active = new Uint8Array(this.N);

      // Tracks unique passable cells touched during the current/most-recent shock
      this.shockTouched = new Uint8Array(this.N);
      this.shockFade = new Float32Array(this.N);

      // Internal incremental queues
      this._invalBuckets = new Map(); // oldV (int) -> Array<cellIdx>
      this._invalMinV = Infinity;
      this._relaxFrontier = [];
      this._inRelaxFrontier = new Uint8Array(this.N);
      this._relaxSeeds = [];
      this._inRelaxSeeds = new Uint8Array(this.N);

      // Endpoints & agent state
      this.startY = 1;
      this.startX = 1;
      this.goalY = size - 2;
      this.goalX = size - 2;
      this.startIdx = this.startY * size + this.startX;
      this.goalIdx = this.goalY * size + this.goalX;

      this.agentY = this.startY;
      this.agentX = this.startX;
      this.prevAgentY = this.startY;
      this.prevAgentX = this.startX;
      this.agentProgress = 1.0;
      this.agentPauseTicks = 0;

      // Path & telemetry
      this.path = [];
      this.pathMask = new Uint8Array(this.N);
      this.pathLength = 0;
      this.pathValid = false;
      this.totalPassableCells = 0;
      this.lastShockCellsUpdated = 0;
      this.lastStepEvaluatedCells = 0;
      this.sparseSavedPct = 100.0;
      this.shockSparseSavedPct = 100.0;
      this.stepSparseSavedPct = 100.0;
      this.maxFiniteV = 1.0;
      this.stepCount = 0;
      this.shockCount = 0;
      this.lastBlockadeCell = -1;
    }

    setSize(newSize, seed = null) {
      const norm = this._normalizeSize(newSize);
      this._allocate(norm);
      this.generateMaze(seed !== null ? seed : this.seed);
    }

    setBraiding(braiding) {
      this.braiding = Math.max(0.05, Math.min(0.65, Number(braiding)));
    }

    setSparseMode(enabled) {
      this.sparseMode = Boolean(enabled);
    }

    _clearQueues() {
      this._invalBuckets.clear();
      this._invalMinV = Infinity;
      this._relaxFrontier.length = 0;
      this._inRelaxFrontier.fill(0);
      this._relaxSeeds.length = 0;
      this._inRelaxSeeds.fill(0);
      this.active.fill(0);
    }

    // -------------------------------------------------------------------------
    // Braided Labyrinth Generator (Guaranteed Multiple Alternate Corridors!)
    // -------------------------------------------------------------------------
    generateMaze(seed = null) {
      if (seed !== null && seed !== undefined) {
        this.seed = seed >>> 0;
      } else {
        this.seed = (this.seed + 1013904223) >>> 0;
      }
      const rng = mulberry32(this.seed);
      const H = this.H;
      const W = this.W;

      this.wall.fill(1);
      this.wound.fill(0);
      this.shockTouched.fill(0);
      this.shockFade.fill(0);
      this._clearQueues();

      // 1. Randomized iterative DFS (Recursive Backtracker) on odd cells
      const startR = 1;
      const startC = 1;
      this.wall[startR * W + startC] = 0;
      const stack = [[startR, startC]];

      while (stack.length > 0) {
        const [cy, cx] = stack[stack.length - 1];
        const nbrs = [];
        for (let d = 0; d < 4; d++) {
          const ny = cy + DIRS[d][0] * 2;
          const nx = cx + DIRS[d][1] * 2;
          if (ny > 0 && ny < H - 1 && nx > 0 && nx < W - 1 && this.wall[ny * W + nx] === 1) {
            nbrs.push([ny, nx, cy + DIRS[d][0], cx + DIRS[d][1]]);
          }
        }
        if (nbrs.length === 0) {
          stack.pop();
        } else {
          const pick = nbrs[Math.floor(rng() * nbrs.length)];
          this.wall[pick[2] * W + pick[3]] = 0;
          this.wall[pick[0] * W + pick[1]] = 0;
          stack.push([pick[0], pick[1]]);
        }
      }

      // Helper: check if opening wall (y, x) creates an ugly 2x2 open room
      const createsOpen2x2 = (y, x) => {
        const offsets = [
          [-1, -1], [-1, 0], [0, -1], [0, 0],
        ];
        for (const [oy, ox] of offsets) {
          const by = y + oy;
          const bx = x + ox;
          if (by < 1 || bx < 1 || by + 1 >= H - 1 || bx + 1 >= W - 1) continue;
          let openCnt = 0;
          for (let dy = 0; dy <= 1; dy++) {
            for (let dx = 0; dx <= 1; dx++) {
              const py = by + dy;
              const px = bx + dx;
              if ((py === y && px === x) || this.wall[py * W + px] === 0) openCnt++;
            }
          }
          if (openCnt === 4) return true;
        }
        return false;
      };

      // 2. Braid dead-ends to guarantee rich local alternate detours
      const deadEndProb = Math.min(0.92, this.braiding * 2.4);
      for (let y = 1; y < H - 1; y += 2) {
        for (let x = 1; x < W - 1; x += 2) {
          if (this.wall[y * W + x] !== 0) continue;
          let openDirs = 0;
          const closedDirs = [];
          for (let d = 0; d < 4; d++) {
            const wy = y + DIRS[d][0];
            const wx = x + DIRS[d][1];
            const ny = y + DIRS[d][0] * 2;
            const nx = x + DIRS[d][1] * 2;
            if (this.wall[wy * W + wx] === 0) {
              openDirs++;
            } else if (ny > 0 && ny < H - 1 && nx > 0 && nx < W - 1 && this.wall[ny * W + nx] === 0) {
              closedDirs.push([wy, wx]);
            }
          }
          if (openDirs === 1 && closedDirs.length > 0 && rng() < deadEndProb) {
            // Shuffle closedDirs and pick first that doesn't create a 2x2 room
            for (let k = closedDirs.length - 1; k > 0; k--) {
              const j = Math.floor(rng() * (k + 1));
              const tmp = closedDirs[k];
              closedDirs[k] = closedDirs[j];
              closedDirs[j] = tmp;
            }
            for (const [wy, wx] of closedDirs) {
              if (!createsOpen2x2(wy, wx)) {
                this.wall[wy * W + wx] = 0;
                break;
              }
            }
          }
        }
      }

      // 3. Controlled loop openings on clean separator walls (for dense multi-route braiding)
      const loopProb = this.braiding * 0.55;
      for (let y = 1; y < H - 1; y++) {
        for (let x = 1; x < W - 1; x++) {
          const idx = y * W + x;
          if (this.wall[idx] !== 1) continue;
          const vertSep =
            this.wall[(y - 1) * W + x] === 0 &&
            this.wall[(y + 1) * W + x] === 0 &&
            this.wall[y * W + (x - 1)] === 1 &&
            this.wall[y * W + (x + 1)] === 1;
          const horizSep =
            this.wall[y * W + (x - 1)] === 0 &&
            this.wall[y * W + (x + 1)] === 0 &&
            this.wall[(y - 1) * W + x] === 1 &&
            this.wall[(y + 1) * W + x] === 1;
          if ((vertSep || horizSep) && rng() < loopProb && !createsOpen2x2(y, x)) {
            this.wall[idx] = 0;
          }
        }
      }

      // Guarantee Start & Goal are open
      this.wall[this.startIdx] = 0;
      this.wall[this.goalIdx] = 0;
      this.baseWall.set(this.wall);

      this._recountPassable();
      // Initial System-1 compiled steady-state solution (frozen equilibrium!)
      this.recomputeFullDense(false);
      this.lastShockCellsUpdated = 0;
      this.lastStepEvaluatedCells = 0;
      this.sparseSavedPct = 100.0;
      this.shockSparseSavedPct = 100.0;
      this.stepSparseSavedPct = 100.0;
      this.shockCount = 0;
      this.lastBlockadeCell = -1;
      this.resetAgent();
    }

    _recountPassable() {
      let cnt = 0;
      for (let i = 0; i < this.N; i++) {
        if (this.wall[i] === 0) cnt++;
      }
      this.totalPassableCells = Math.max(1, cnt);
    }

    resetAgent() {
      this.agentY = this.startY;
      this.agentX = this.startX;
      this.prevAgentY = this.startY;
      this.prevAgentX = this.startX;
      this.agentProgress = 1.0;
      this.agentPauseTicks = 0;
      this._tracePathFromAgent();
    }

    // -------------------------------------------------------------------------
    // Exact Dense Bellman / BFS Ground-Truth Solver (Also Used for Verification!)
    // -------------------------------------------------------------------------
    computeDenseReference() {
      const H = this.H;
      const W = this.W;
      const N = this.N;
      const dist = new Float32Array(N);
      const par = new Int32Array(N);
      dist.fill(V_INF);
      par.fill(-1);

      if (this.wall[this.goalIdx] !== 0) {
        return { V: dist, parent: par, startDist: V_INF, agentDist: V_INF };
      }

      const q = new Int32Array(N);
      let head = 0;
      let tail = 0;
      dist[this.goalIdx] = 0;
      q[tail++] = this.goalIdx;

      while (head < tail) {
        const u = q[head++];
        const uy = Math.floor(u / W);
        const ux = u - uy * W;
        const nd = dist[u] + 1;
        for (let d = 0; d < 4; d++) {
          const ny = uy + DIRS[d][0];
          const nx = ux + DIRS[d][1];
          if (ny < 0 || ny >= H || nx < 0 || nx >= W) continue;
          const v = ny * W + nx;
          if (this.wall[v] === 0 && nd < dist[v]) {
            dist[v] = nd;
            par[v] = u;
            q[tail++] = v;
          }
        }
      }

      const agentIdx = this.agentY * W + this.agentX;
      return {
        V: dist,
        parent: par,
        startDist: dist[this.startIdx],
        agentDist: dist[agentIdx],
      };
    }

    /**
     * Full dense Bellman recomputation across all passable cells.
     * When `recordAsDenseShock = true` (e.g. S1/S2 sparse mode disabled),
     * lights up the entire passable maze to show 0% sparse savings vs S1/S2!
     */
    recomputeFullDense(recordAsDenseShock = false) {
      const ref = this.computeDenseReference();
      this.V.set(ref.V);
      this.parent.set(ref.parent);
      this._clearQueues();

      let maxV = 1.0;
      for (let i = 0; i < this.N; i++) {
        if (this.V[i] < V_INF - 1 && this.V[i] > maxV) maxV = this.V[i];
      }
      this.maxFiniteV = maxV;

      if (recordAsDenseShock) {
        this.shockTouched.fill(0);
        let touched = 0;
        for (let i = 0; i < this.N; i++) {
          if (this.wall[i] === 0) {
            this.shockTouched[i] = 1;
            this.shockFade[i] = 1.0;
            this.wound[i] = Math.max(this.wound[i], 0.95);
            touched++;
          }
        }
        this.lastShockCellsUpdated = touched;
        this.lastStepEvaluatedCells = touched;
        this.shockSparseSavedPct = 0.0;
        this.stepSparseSavedPct = 0.0;
        this.sparseSavedPct = 0.0;
        this.shockCount++;
      } else {
        this.wound.fill(0);
        this.shockTouched.fill(0);
        this.shockFade.fill(0);
      }

      this._tracePathFromAgent();
      return {
        pathLength: this.pathLength,
        pathValid: this.pathValid,
        startDist: ref.startDist,
      };
    }

    // -------------------------------------------------------------------------
    // Incremental System-2 Wound Queue Helpers
    // -------------------------------------------------------------------------
    _beginNewShockIfIdle() {
      if (!this.isRepairing()) {
        this.shockTouched.fill(0);
        this.shockFade.fill(0);
        this.lastShockCellsUpdated = 0;
        this.shockCount++;
      }
    }

    _markShockTouched(idx) {
      if (this.wall[idx] === 0 && this.shockTouched[idx] === 0) {
        this.shockTouched[idx] = 1;
        this.lastShockCellsUpdated++;
      }
      this.shockFade[idx] = 1.0;
    }

    _enqueueInvalidation(idx, oldV) {
      const bucketKey = Math.round(oldV);
      this.V[idx] = V_INF;
      this.parent[idx] = -1;
      this.active[idx] = 1;
      this.wound[idx] = Math.max(this.wound[idx], 1.55);
      this._markShockTouched(idx);

      let list = this._invalBuckets.get(bucketKey);
      if (!list) {
        list = [];
        this._invalBuckets.set(bucketKey, list);
      }
      list.push(idx);
      if (bucketKey < this._invalMinV) {
        this._invalMinV = bucketKey;
      }
    }

    _addRelaxSeed(idx) {
      if (this._inRelaxSeeds[idx] === 0) {
        this._inRelaxSeeds[idx] = 1;
        this._relaxSeeds.push(idx);
      }
    }

    _addRelaxFrontier(idx) {
      if (this._inRelaxFrontier[idx] === 0) {
        this._inRelaxFrontier[idx] = 1;
        this._relaxFrontier.push(idx);
      }
    }

    _hasAlternativeIntactParent(idx, targetParentV, forbiddenIdx) {
      const W = this.W;
      const H = this.H;
      const y = Math.floor(idx / W);
      const x = idx - y * W;
      for (let d = 0; d < 4; d++) {
        const ny = y + DIRS[d][0];
        const nx = x + DIRS[d][1];
        if (ny < 0 || ny >= H || nx < 0 || nx >= W) continue;
        const nIdx = ny * W + nx;
        if (nIdx === forbiddenIdx) continue;
        if (this.wall[nIdx] === 0 && this.V[nIdx] < V_INF - 1 && Math.abs(this.V[nIdx] - targetParentV) < 0.5) {
          return nIdx;
        }
      }
      return -1;
    }

    isRepairing() {
      return (
        this._invalBuckets.size > 0 ||
        this._relaxSeeds.length > 0 ||
        this._relaxFrontier.length > 0
      );
    }

    // -------------------------------------------------------------------------
    // Online World Shocks: Wall Drop / Wall Removal / Surgical Path Blockade
    // -------------------------------------------------------------------------
    canEditCell(y, x) {
      if (y <= 0 || y >= this.H - 1 || x <= 0 || x >= this.W - 1) return false;
      const idx = y * this.W + x;
      if (idx === this.startIdx || idx === this.goalIdx) return false;
      if (y === this.agentY && x === this.agentX) return false;
      return true;
    }

    /**
     * Set or toggle a cell between passable (0) and user shock wall (2).
     * Triggers strictly local System-2 Bellman repair (or full dense if S1/S2 off).
     */
    setWall(y, x, makeWall) {
      if (!this.canEditCell(y, x)) return false;
      const idx = y * this.W + x;
      const currentlyWall = this.wall[idx] !== 0;
      if (Boolean(makeWall) === currentlyWall) return false;

      if (makeWall) {
        const oldV = this.V[idx];
        this._beginNewShockIfIdle();
        this.wall[idx] = 2;
        this.V[idx] = V_INF;
        this.parent[idx] = -1;
        this.active[idx] = 0;
        this.wound[idx] = 2.0;
        this.lastBlockadeCell = idx;
        this._recountPassable();

        if (!this.sparseMode) {
          this.recomputeFullDense(true);
          return true;
        }

        // Only inspect immediate 4-neighbors that depended on this newly blocked cell!
        if (oldV < V_INF - 1) {
          for (let d = 0; d < 4; d++) {
            const ny = y + DIRS[d][0];
            const nx = x + DIRS[d][1];
            const nIdx = ny * this.W + nx;
            if (this.wall[nIdx] !== 0) continue;
            if (this.parent[nIdx] === idx) {
              const alt = this._hasAlternativeIntactParent(nIdx, oldV, idx);
              if (alt !== -1) {
                // Zero-cascade local re-parenting!
                this.parent[nIdx] = alt;
                this.wound[nIdx] = Math.max(this.wound[nIdx], 0.9);
                this._markShockTouched(nIdx);
              } else {
                this._enqueueInvalidation(nIdx, this.V[nIdx]);
              }
            }
          }
        }
        this._updateSparseMetrics();
        this._tracePathFromAgent();
        return true;
      } else {
        // Removing a wall (opening a corridor / shortcut tunnel!)
        this._beginNewShockIfIdle();
        this.wall[idx] = 0;
        this.V[idx] = V_INF;
        this.parent[idx] = -1;
        this.wound[idx] = 1.65;
        this.active[idx] = 2;
        this._recountPassable();
        this._markShockTouched(idx);

        if (!this.sparseMode) {
          this.recomputeFullDense(true);
          return true;
        }

        // Seed relaxation from intact passable neighbors of the newly opened cell
        for (let d = 0; d < 4; d++) {
          const ny = y + DIRS[d][0];
          const nx = x + DIRS[d][1];
          const nIdx = ny * this.W + nx;
          if (this.wall[nIdx] === 0 && this.V[nIdx] < V_INF - 1) {
            this._addRelaxSeed(nIdx);
          }
        }
        this._addRelaxSeed(idx);
        this._updateSparseMetrics();
        this._tracePathFromAgent();
        return true;
      }
    }

    toggleWall(y, x) {
      if (!this.canEditCell(y, x)) return false;
      const idx = y * this.W + x;
      return this.setWall(y, x, this.wall[idx] === 0);
    }

    /**
     * Drop a surgical blockade directly ahead on the agent's live shortest path!
     * Prefers a path cell 3..7 hops ahead so the user sees an immediate local S2 repair
     * bubble and live rerouting.
     */
    dropBlockadeAhead(lookahead = 4) {
      this._tracePathFromAgent();
      if (!this.pathValid || this.path.length < 3) {
        // Fall back to path from Start if agent is near Goal
        const full = this.tracePathFrom(this.startY, this.startX);
        if (!full.valid || full.cells.length < 3) return null;
        const pick = Math.min(full.cells.length - 2, Math.max(1, lookahead));
        const [ty, tx] = full.cells[pick];
        if (this.setWall(ty, tx, true)) return { y: ty, x: tx };
        return null;
      }

      const maxIdx = this.path.length - 2; // never block Goal
      const ideal = Math.min(maxIdx, Math.max(1, lookahead));
      // Search around ideal index for an editable path cell
      for (let delta = 0; delta <= maxIdx; delta++) {
        for (const cand of [ideal + delta, ideal - delta]) {
          if (cand >= 1 && cand <= maxIdx) {
            const [ty, tx] = this.path[cand];
            if (this.canEditCell(ty, tx)) {
              if (this.setWall(ty, tx, true)) {
                return { y: ty, x: tx };
              }
            }
          }
        }
      }
      return null;
    }

    // Alias matching spec naming
    dropBlockadeOnPath(lookahead = 4) {
      return this.dropBlockadeAhead(lookahead);
    }

    clearUserWalls() {
      let changed = false;
      const toRestore = [];
      for (let i = 0; i < this.N; i++) {
        if (this.wall[i] !== this.baseWall[i]) {
          toRestore.push([Math.floor(i / this.W), i % this.W, this.baseWall[i] !== 0]);
        }
      }
      for (const [y, x, isW] of toRestore) {
        if (this.setWall(y, x, isW)) changed = true;
      }
      if (!changed && this.isRepairing()) {
        this.solveToConvergence();
      }
      return changed;
    }

    // -------------------------------------------------------------------------
    // Core System-2 Wavefront Step (1 Local Wave Layer per Step!)
    // -------------------------------------------------------------------------
    step(options = {}) {
      const advanceAgent = options.advanceAgent ?? false;
      const W = this.W;
      const H = this.H;

      // Gently decay visual wounds & shock trails on quiescent cells
      for (let i = 0; i < this.N; i++) {
        if (this.wound[i] > 0.004) {
          this.wound[i] *= this.active[i] > 0 ? 0.94 : 0.86;
          if (this.wound[i] < 0.004) this.wound[i] = 0;
        }
        if (this.shockFade[i] > 0.004 && !this.isRepairing()) {
          this.shockFade[i] *= 0.985;
          if (this.shockFade[i] < 0.004) this.shockFade[i] = 0;
        }
      }

      let evaluated = 0;

      // Phase 1: Strictly Layered Parent-Dependency Invalidation (increasing oldV order)
      if (this._invalBuckets.size > 0) {
        // Find minimum non-empty oldV bucket
        let minKey = this._invalMinV;
        if (!this._invalBuckets.has(minKey)) {
          minKey = Infinity;
          for (const k of this._invalBuckets.keys()) {
            if (k < minKey) minKey = k;
          }
        }
        const wave = this._invalBuckets.get(minKey);
        this._invalBuckets.delete(minKey);
        this._invalMinV = Infinity;
        for (const k of this._invalBuckets.keys()) {
          if (k < this._invalMinV) this._invalMinV = k;
        }

        if (wave) {
          for (let wi = 0; wi < wave.length; wi++) {
            const u = wave[wi];
            this.active[u] = 0;
            evaluated++;
            const uy = Math.floor(u / W);
            const ux = u - uy * W;

            for (let d = 0; d < 4; d++) {
              const ny = uy + DIRS[d][0];
              const nx = ux + DIRS[d][1];
              if (ny < 0 || ny >= H || nx < 0 || nx >= W) continue;
              const v = ny * W + nx;
              if (this.wall[v] !== 0) continue;

              if (this.parent[v] === u && this.V[v] < V_INF - 1) {
                const vOld = this.V[v];
                // Because all invalidations at oldV <= minKey ALREADY have V = V_INF,
                // any remaining neighbor with V === vOld - 1 is guaranteed intact!
                const alt = this._hasAlternativeIntactParent(v, vOld - 1, u);
                if (alt !== -1) {
                  this.parent[v] = alt;
                  this.wound[v] = Math.max(this.wound[v], 0.95);
                  this._markShockTouched(v);
                  // `v` remains intact right on the perimeter of invalidated `u` -> Phase 2 seed!
                  this._addRelaxSeed(v);
                } else {
                  this._enqueueInvalidation(v, vOld);
                }
              } else if (this.V[v] < V_INF - 1) {
                // Intact perimeter cell bordering the invalidated pocket -> Phase 2 seed!
                this._addRelaxSeed(v);
              }
            }
          }
        }

        // If Phase 1 just finished, promote intact perimeter seeds into Phase 2 frontier!
        if (this._invalBuckets.size === 0 && this._relaxSeeds.length > 0) {
          for (let i = 0; i < this._relaxSeeds.length; i++) {
            const s = this._relaxSeeds[i];
            this._inRelaxSeeds[s] = 0;
            if (this.wall[s] === 0 && this.V[s] < V_INF - 1) {
              this._addRelaxFrontier(s);
            }
          }
          this._relaxSeeds.length = 0;
        }
      } else {
        // Flush any standalone relaxSeeds (e.g. from opening a wall shortcut!)
        if (this._relaxSeeds.length > 0) {
          for (let i = 0; i < this._relaxSeeds.length; i++) {
            const s = this._relaxSeeds[i];
            this._inRelaxSeeds[s] = 0;
            if (this.wall[s] === 0 && this.V[s] < V_INF - 1) {
              this._addRelaxFrontier(s);
            }
          }
          this._relaxSeeds.length = 0;
        }

        // Phase 2: Local Contractive Bellman Relaxation Wave (strictly on frontier!)
        if (this._relaxFrontier.length > 0) {
          const curWave = this._relaxFrontier;
          this._relaxFrontier = [];
          for (let i = 0; i < curWave.length; i++) {
            const u = curWave[i];
            this._inRelaxFrontier[u] = 0;
            this.active[u] = 0;
          }

          for (let i = 0; i < curWave.length; i++) {
            const u = curWave[i];
            if (this.wall[u] !== 0 || this.V[u] >= V_INF - 1) continue;
            evaluated++;
            const uy = Math.floor(u / W);
            const ux = u - uy * W;
            const candV = this.V[u] + 1;

            for (let d = 0; d < 4; d++) {
              const ny = uy + DIRS[d][0];
              const nx = ux + DIRS[d][1];
              if (ny < 0 || ny >= H || nx < 0 || nx >= W) continue;
              const v = ny * W + nx;
              if (this.wall[v] !== 0) continue;

              if (candV < this.V[v] - 1e-4) {
                this.V[v] = candV;
                this.parent[v] = u;
                this.active[v] = 2;
                this.wound[v] = Math.max(this.wound[v], 1.25);
                this._markShockTouched(v);
                this._addRelaxFrontier(v);
                if (candV > this.maxFiniteV) this.maxFiniteV = candV;
              }
            }
          }
        }
      }

      this.lastStepEvaluatedCells = evaluated;
      this.stepCount++;
      this._updateSparseMetrics();
      this._tracePathFromAgent();

      if (advanceAgent) {
        this.stepAgent();
      }
    }

    /**
     * Advance incremental System-2 repair waves until exact convergence (active empty).
     */
    solveToConvergence(maxSteps = 4096) {
      let steps = 0;
      while (this.isRepairing() && steps < maxSteps) {
        this.step({ advanceAgent: false });
        steps++;
      }
      // One calm quiescent tick so stepSparseSavedPct reflects 100% rest
      this.lastStepEvaluatedCells = 0;
      this._updateSparseMetrics();
      return steps;
    }

    _updateSparseMetrics() {
      const passable = Math.max(1, this.totalPassableCells);
      this.stepSparseSavedPct = Math.max(0, 100 * (1 - this.lastStepEvaluatedCells / passable));
      if (!this.sparseMode) {
        this.shockSparseSavedPct = 0;
        this.sparseSavedPct = 0;
      } else if (this.lastShockCellsUpdated > 0) {
        this.shockSparseSavedPct = Math.max(0, 100 * (1 - this.lastShockCellsUpdated / passable));
        this.sparseSavedPct = this.shockSparseSavedPct;
      } else {
        this.shockSparseSavedPct = 100.0;
        this.sparseSavedPct = this.stepSparseSavedPct;
      }
    }

    // -------------------------------------------------------------------------
    // Shortest-Path Policy Tracing & Live Walking Agent
    // -------------------------------------------------------------------------
    tracePathFrom(sy, sx) {
      const W = this.W;
      const H = this.H;
      const cells = [[sy, sx]];
      const visited = new Uint8Array(this.N);
      let cy = sy;
      let cx = sx;
      let idx = cy * W + cx;
      visited[idx] = 1;

      if (this.wall[idx] !== 0 || this.V[idx] >= V_INF - 1) {
        return { valid: false, cells, length: 0 };
      }

      const maxHops = this.N;
      for (let step = 0; step < maxHops; step++) {
        if (idx === this.goalIdx) {
          return { valid: true, cells, length: cells.length - 1 };
        }
        // Strictly local greedy descent on V (using parent when intact, else min neighbor)
        let nextIdx = this.parent[idx];
        if (
          nextIdx < 0 ||
          this.wall[nextIdx] !== 0 ||
          this.V[nextIdx] >= this.V[idx]
        ) {
          let bestV = this.V[idx];
          nextIdx = -1;
          for (let d = 0; d < 4; d++) {
            const ny = cy + DIRS[d][0];
            const nx = cx + DIRS[d][1];
            if (ny < 0 || ny >= H || nx < 0 || nx >= W) continue;
            const nIdx = ny * W + nx;
            if (this.wall[nIdx] === 0 && this.V[nIdx] < bestV) {
              bestV = this.V[nIdx];
              nextIdx = nIdx;
            }
          }
        }
        if (nextIdx < 0 || visited[nextIdx]) {
          return { valid: false, cells, length: 0 };
        }
        visited[nextIdx] = 1;
        idx = nextIdx;
        cy = Math.floor(idx / W);
        cx = idx - cy * W;
        cells.push([cy, cx]);
      }
      return { valid: false, cells, length: 0 };
    }

    _tracePathFromAgent() {
      this.pathMask.fill(0);
      const res = this.tracePathFrom(this.agentY, this.agentX);
      this.path = res.cells;
      this.pathValid = res.valid;
      this.pathLength = res.length;
      if (res.valid) {
        for (let i = 0; i < res.cells.length; i++) {
          this.pathMask[res.cells[i][0] * this.W + res.cells[i][1]] = 1;
        }
      }
    }

    /**
     * Advance the live agent 1 hop along the current shortest path.
     * Automatically pauses cleanly if the path ahead is mid-repair or blocked,
     * and loops back to Start after briefly celebrating at the Goal!
     */
    stepAgent() {
      if (this.agentPauseTicks > 0) {
        this.agentPauseTicks--;
        return false;
      }

      if (this.agentY === this.goalY && this.agentX === this.goalX) {
        // Reached goal -> loop back cleanly to Start
        this.resetAgent();
        this.agentPauseTicks = 2;
        return true;
      }

      // Pause briefly while the agent's local cell is invalidated (S2 repairing!)
      const curIdx = this.agentY * this.W + this.agentX;
      if (this.V[curIdx] >= V_INF - 1) {
        return false;
      }

      this._tracePathFromAgent();
      if (!this.pathValid || this.path.length < 2) {
        return false;
      }

      const [ny, nx] = this.path[1];
      this.prevAgentY = this.agentY;
      this.prevAgentX = this.agentX;
      this.agentY = ny;
      this.agentX = nx;
      this.agentProgress = 0.0;
      this._tracePathFromAgent();

      if (this.agentY === this.goalY && this.agentX === this.goalX) {
        this.agentPauseTicks = 4;
      }
      return true;
    }

    getTelemetry() {
      let activeCount = 0;
      let totalWound = 0;
      for (let i = 0; i < this.N; i++) {
        if (this.active[i] > 0) activeCount++;
        totalWound += this.wound[i];
      }
      return {
        size: this.size,
        stepCount: this.stepCount,
        shockCount: this.shockCount,
        repairing: this.isRepairing(),
        activeCount,
        totalWound,
        lastShockCellsUpdated: this.lastShockCellsUpdated,
        lastStepEvaluatedCells: this.lastStepEvaluatedCells,
        totalPassableCells: this.totalPassableCells,
        sparseSavedPct: this.sparseSavedPct,
        shockSparseSavedPct: this.shockSparseSavedPct,
        stepSparseSavedPct: this.stepSparseSavedPct,
        pathLength: this.pathLength,
        pathValid: this.pathValid,
        agentY: this.agentY,
        agentX: this.agentX,
      };
    }
  }

  const VitaMazeEngine = {
    V_INF,
    WoundMazeEngine,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = VitaMazeEngine;
  } else {
    root.VitaMazeEngine = VitaMazeEngine;
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
