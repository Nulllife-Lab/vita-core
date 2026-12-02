/**
 * VITA Self-Healing Circuits (Wolfram W1.5) — Dual-Layer Strictly Local 3x3 Cellular Automaton
 *
 * Faithful JavaScript implementation of:
 *   - `src/foundations/wolfram_inverse_ruliology.py` (Embryonic Digital Logic CA)
 *   - `src/foundations/wolfram_auto_circuit_compiler.py` (ANF Mobius + CSE + Collision-Free Place & Route)
 *
 * Dual-Layer Strictly Local 3x3 Architecture (ZERO global coordinates, ZERO global clock):
 *   Layer A — Morphogenesis:
 *     Exact VITA 8-neighbor Sobel harmonic coordinate consensus W = [[1,2,1],[2,0,2],[1,2,1]]
 *     with asynchronous firing (`fireRate`), local wound sensor (`ch 7`), H10 boundary growth brake,
 *     and S1/S2 wound-gated sparse computation. Grows entire working logic circuits from 1 single
 *     seed cell and autonomously regrows severed wires & logic gates mid-computation.
 *   Layer B — Live Local Signal Propagation:
 *     Strictly local 4-neighbor Boolean wavefront propagation across living wires, insulated
 *     orthogonal wire bridges, and logic gates (NOT, AND, OR, XOR) into live OUTPUT pads.
 *     Supports clockless odd-NOT Ring Oscillators that die when severed and restart on regrowth.
 */
(function (root) {
  "use strict";

  // ---------------------------------------------------------------------------
  // Cell Types & Strictly Local 4-Neighbor Receptor Bits
  // ---------------------------------------------------------------------------
  const CELL_EMPTY = 0;
  const CELL_WIRE = 1;
  const CELL_WIRE_BRIDGE = 2;
  const CELL_INPUT_A = 3;
  const CELL_INPUT_B = 4;
  const CELL_INPUT_C = 5;
  const CELL_INPUT_D = 6;
  const CELL_NOT = 7;
  const CELL_AND = 8;
  const CELL_OR = 9;
  const CELL_XOR = 10;
  const CELL_OUTPUT_0 = 11;
  const CELL_OUTPUT_1 = 12;

  const CELL_TYPES = {
    EMPTY: CELL_EMPTY,
    WIRE: CELL_WIRE,
    WIRE_BRIDGE: CELL_WIRE_BRIDGE,
    INPUT_A: CELL_INPUT_A,
    INPUT_B: CELL_INPUT_B,
    INPUT_C: CELL_INPUT_C,
    INPUT_D: CELL_INPUT_D,
    NOT: CELL_NOT,
    AND: CELL_AND,
    OR: CELL_OR,
    XOR: CELL_XOR,
    OUTPUT_0: CELL_OUTPUT_0,
    OUTPUT_1: CELL_OUTPUT_1,
  };

  const CELL_TYPE_NAMES = [
    "EMPTY",
    "WIRE",
    "BRIDGE",
    "IN_A",
    "IN_B",
    "IN_C",
    "IN_D",
    "NOT",
    "AND",
    "OR",
    "XOR",
    "OUT_0",
    "OUT_1",
  ];

  const INPUT_CELL_TYPES = [CELL_INPUT_A, CELL_INPUT_B, CELL_INPUT_C, CELL_INPUT_D];
  const OUTPUT_CELL_TYPES = [CELL_OUTPUT_0, CELL_OUTPUT_1];

  const DIR_N = 1; // reads (y-1, x).sigV
  const DIR_S = 2; // reads (y+1, x).sigV
  const DIR_W = 4; // reads (y, x-1).sigH
  const DIR_E = 8; // reads (y, x+1).sigH

  // Exact VITA 3x3 Sobel-harmonic neighbor kernel: W = [[1,2,1],[2,0,2],[1,2,1]]
  // Note: nw * ox == SOBEL_X_8, nw * oy == SOBEL_Y_8
  const NBR_OFFSETS = [
    [-1, -1, 1], [0, -1, 2], [1, -1, 1],
    [-1,  0, 2],             [1,  0, 2],
    [-1,  1, 1], [0,  1, 2], [1,  1, 1],
  ];

  function nowMs() {
    return typeof performance !== "undefined" ? performance.now() : Date.now();
  }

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
  // CircuitBuilder — Declarative Local 4-Neighbor Circuit Blueprint
  // ---------------------------------------------------------------------------
  class CircuitBuilder {
    constructor(cfg) {
      this.height = cfg.height;
      this.width = cfg.width;
      this.id = cfg.id || "custom";
      this.name = cfg.name || "Circuit";
      this.nInputs = cfg.nInputs ?? 2;
      this.nOutputs = cfg.nOutputs ?? 1;
      this.isOscillator = Boolean(cfg.isOscillator);
      this.inputLabels = cfg.inputLabels || ["A", "B", "C", "D"].slice(0, this.nInputs);
      this.outputLabels = cfg.outputLabels || ["Out", "Out1"].slice(0, this.nOutputs);
      this.expectedFn = cfg.expectedFn || null;
      this.truthTable = cfg.truthTable || null;
      this.nGates = cfg.nGates ?? 0;

      this.cellType = new Uint8Array(this.height * this.width);
      this.dir = new Uint8Array(this.height * this.width);
    }

    place(y, x, ctype, dirsStr) {
      const idx = y * this.width + x;
      this.cellType[idx] = ctype;
      let mask = 0;
      if (typeof dirsStr === "number") {
        mask = dirsStr;
      } else if (typeof dirsStr === "string") {
        const s = dirsStr.toUpperCase();
        if (s.indexOf("N") !== -1) mask |= DIR_N;
        if (s.indexOf("S") !== -1) mask |= DIR_S;
        if (s.indexOf("W") !== -1) mask |= DIR_W;
        if (s.indexOf("E") !== -1) mask |= DIR_E;
      }
      this.dir[idx] = mask;
      return this;
    }

    wire(pts, allowCrossover = true) {
      const W = this.width;
      for (let p = 0; p < pts.length - 1; p++) {
        const y0 = pts[p][0];
        const x0 = pts[p][1];
        const y1 = pts[p + 1][0];
        const x1 = pts[p + 1][1];
        if (y0 !== y1 && x0 !== x1) {
          throw new Error(`Wire segment must be orthogonal: (${y0},${x0}) -> (${y1},${x1})`);
        }
        const dy = Math.sign(y1 - y0);
        const dx = Math.sign(x1 - x0);
        let inDir = 0;
        if (dy === 1) inDir = DIR_N;
        else if (dy === -1) inDir = DIR_S;
        else if (dx === 1) inDir = DIR_W;
        else if (dx === -1) inDir = DIR_E;
        else continue;

        const steps = Math.max(Math.abs(y1 - y0), Math.abs(x1 - x0));
        for (let s = 1; s <= steps; s++) {
          const cy = y0 + s * dy;
          const cx = x0 + s * dx;
          const idx = cy * W + cx;
          const existing = this.cellType[idx];
          if (existing === CELL_EMPTY) {
            this.cellType[idx] = CELL_WIRE;
            this.dir[idx] = inDir;
          } else if (existing === CELL_WIRE) {
            const hasH = (this.dir[idx] & (DIR_W | DIR_E)) !== 0;
            const hasV = (this.dir[idx] & (DIR_N | DIR_S)) !== 0;
            const isH = inDir === DIR_W || inDir === DIR_E;
            if (allowCrossover && ((isH && hasV) || (!isH && hasH))) {
              this.cellType[idx] = CELL_WIRE_BRIDGE;
            }
            this.dir[idx] |= inDir;
          } else if (existing === CELL_WIRE_BRIDGE) {
            this.dir[idx] |= inDir;
          } else {
            // Arriving at a gate or output cell: connect its local incoming receptor
            this.dir[idx] |= inDir;
          }
        }
      }
      return this;
    }

    build() {
      let gates = 0;
      for (let i = 0; i < this.cellType.length; i++) {
        const t = this.cellType[i];
        if (t === CELL_NOT || t === CELL_AND || t === CELL_OR || t === CELL_XOR) gates++;
      }
      return {
        id: this.id,
        name: this.name,
        height: this.height,
        width: this.width,
        cellType: new Uint8Array(this.cellType),
        dir: new Uint8Array(this.dir),
        nInputs: this.nInputs,
        nOutputs: this.nOutputs,
        isOscillator: this.isOscillator,
        inputLabels: this.inputLabels.slice(),
        outputLabels: this.outputLabels.slice(),
        expectedFn: this.expectedFn,
        truthTable: this.truthTable ? this.truthTable.slice() : null,
        nGates: gates,
      };
    }
  }

  // ---------------------------------------------------------------------------
  // Connected-Component Morphogen Scaffold & Canonical Seed Picker
  // ---------------------------------------------------------------------------
  function connectScaffold(activeMask, H, W) {
    const scaffold = new Uint8Array(activeMask);
    const labels = new Int32Array(H * W);
    const queue = new Int32Array(H * W);

    function labelComponents() {
      labels.fill(0);
      let compCount = 0;
      for (let i = 0; i < H * W; i++) {
        if (!scaffold[i] || labels[i] !== 0) continue;
        compCount++;
        let head = 0;
        let tail = 0;
        queue[tail++] = i;
        labels[i] = compCount;
        while (head < tail) {
          const cur = queue[head++];
          const cy = Math.floor(cur / W);
          const cx = cur - cy * W;
          for (let oy = -1; oy <= 1; oy++) {
            const ny = cy + oy;
            if (ny < 0 || ny >= H) continue;
            const nRow = ny * W;
            for (let ox = -1; ox <= 1; ox++) {
              if (ox === 0 && oy === 0) continue;
              const nx = cx + ox;
              if (nx < 0 || nx >= W) continue;
              const nIdx = nRow + nx;
              if (scaffold[nIdx] && labels[nIdx] === 0) {
                labels[nIdx] = compCount;
                queue[tail++] = nIdx;
              }
            }
          }
        }
      }
      return compCount;
    }

    let guard = 0;
    while (guard++ < 32) {
      const nComp = labelComponents();
      if (nComp <= 1) break;
      const c1 = [];
      const other = [];
      for (let y = 0; y < H; y++) {
        const row = y * W;
        for (let x = 0; x < W; x++) {
          const l = labels[row + x];
          if (l === 1) c1.push([y, x]);
          else if (l > 1) other.push([y, x]);
        }
      }
      if (c1.length === 0 || other.length === 0) break;

      let bestD2 = Infinity;
      let p0 = c1[0];
      let p1 = other[0];
      for (let i = 0; i < c1.length; i++) {
        const ay = c1[i][0];
        const ax = c1[i][1];
        for (let j = 0; j < other.length; j++) {
          const dy = ay - other[j][0];
          const dx = ax - other[j][1];
          const d2 = dy * dy + dx * dx;
          if (d2 < bestD2) {
            bestD2 = d2;
            p0 = c1[i];
            p1 = other[j];
          }
        }
      }
      const steps = Math.max(Math.abs(p1[0] - p0[0]), Math.abs(p1[1] - p0[1])) * 2 + 1;
      for (let s = 0; s <= steps; s++) {
        const t = steps === 0 ? 0 : s / steps;
        const y = Math.round(p0[0] + (p1[0] - p0[0]) * t);
        const x = Math.round(p0[1] + (p1[1] - p0[1]) * t);
        if (y >= 0 && y < H && x >= 0 && x < W) {
          scaffold[y * W + x] = 1;
        }
      }
    }
    return scaffold;
  }

  function pickSeed(scaffold, activeMask, H, W) {
    const cy = (H - 1) * 0.5;
    const cx = (W - 1) * 0.5;
    let bestY = Math.floor(H / 2);
    let bestX = Math.floor(W / 2);
    let bestScore = Infinity;

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        if (!activeMask[idx] && !scaffold[idx]) continue;
        // Prefer an active circuit cell near the center
        const dist = Math.hypot(y - cy, x - cx);
        const penalty = activeMask[idx] ? 0 : 100;
        const score = dist + penalty;
        if (score < bestScore) {
          bestScore = score;
          bestY = y;
          bestX = x;
        }
      }
    }
    return [bestY, bestX];
  }

  // ---------------------------------------------------------------------------
  // Compiled CircuitDNA (Decoded ONLY via local body-frame (u, v)!)
  // ---------------------------------------------------------------------------
  class CircuitDNA {
    constructor(cfg) {
      this.id = cfg.id;
      this.name = cfg.name;
      this.height = cfg.height;
      this.width = cfg.width;
      this.seedY = cfg.seedY;
      this.seedX = cfg.seedX;
      this.coordScale = cfg.coordScale;
      this.nInputs = cfg.nInputs;
      this.nOutputs = cfg.nOutputs;
      this.isOscillator = cfg.isOscillator;
      this.inputLabels = cfg.inputLabels;
      this.outputLabels = cfg.outputLabels;
      this.expectedFn = cfg.expectedFn;
      this.truthTable = cfg.truthTable;
      this.compileMs = cfg.compileMs;
      this.nGates = cfg.nGates;

      this.scaffold = cfg.scaffold;   // Uint8Array(H * W)
      this.cellType = cfg.cellType;   // Uint8Array(H * W)
      this.dir = cfg.dir;             // Uint8Array(H * W)

      let circuitCells = 0;
      let scaffoldCells = 0;
      for (let i = 0; i < this.scaffold.length; i++) {
        if (this.scaffold[i]) scaffoldCells++;
        if (this.cellType[i] !== CELL_EMPTY) circuitCells++;
      }
      this.expectedCircuitCells = circuitCells;
      this.expectedScaffoldCells = scaffoldCells;
    }

    /**
     * Strictly local DNA gene readout at body-frame morphogen coordinate (u, v).
     * Never sees global grid coordinates!
     */
    decodeAt(u, v, out) {
      const x = Math.round(u * this.coordScale + this.seedX);
      const y = Math.round(v * this.coordScale + this.seedY);
      if (x < 0 || x >= this.width || y < 0 || y >= this.height) {
        out.m = 0;
        out.cellType = CELL_EMPTY;
        out.dir = 0;
        return out;
      }
      const idx = y * this.width + x;
      const m = this.scaffold[idx];
      out.m = m;
      out.cellType = m ? this.cellType[idx] : CELL_EMPTY;
      out.dir = m ? this.dir[idx] : 0;
      return out;
    }
  }

  function compileBlueprintToDNA(blueprint, options = {}) {
    const t0 = nowMs();
    const pad = options.pad ?? 1;
    const H0 = blueprint.height;
    const W0 = blueprint.width;
    const H = H0 + 2 * pad;
    const W = W0 + 2 * pad;

    const cellType = new Uint8Array(H * W);
    const dir = new Uint8Array(H * W);
    const activeMask = new Uint8Array(H * W);

    for (let y = 0; y < H0; y++) {
      for (let x = 0; x < W0; x++) {
        const src = y * W0 + x;
        const dst = (y + pad) * W + (x + pad);
        const ct = blueprint.cellType[src];
        cellType[dst] = ct;
        dir[dst] = blueprint.dir[src];
        if (ct !== CELL_EMPTY) activeMask[dst] = 1;
      }
    }

    const scaffold = connectScaffold(activeMask, H, W);
    const [seedY, seedX] = pickSeed(scaffold, activeMask, H, W);
    const coordScale = Math.max(H, W) * 0.5;
    const compileMs = Math.max(0.05, (options.extraCompileMs || 0) + (nowMs() - t0));

    return new CircuitDNA({
      id: blueprint.id,
      name: blueprint.name,
      height: H,
      width: W,
      seedY,
      seedX,
      coordScale,
      nInputs: blueprint.nInputs,
      nOutputs: blueprint.nOutputs,
      isOscillator: blueprint.isOscillator,
      inputLabels: blueprint.inputLabels,
      outputLabels: blueprint.outputLabels,
      expectedFn: blueprint.expectedFn,
      truthTable: blueprint.truthTable,
      compileMs,
      nGates: blueprint.nGates,
      scaffold,
      cellType,
      dir,
    });
  }

  // ---------------------------------------------------------------------------
  // W1.5 Automatic Truth-Table -> Gate DAG -> Manhattan Place & Route Compiler
  // (JS port of `src/foundations/wolfram_auto_circuit_compiler.py`)
  // ---------------------------------------------------------------------------
  function mobiusANF(truthVec, nInputs) {
    const n = 1 << nInputs;
    const a = new Int32Array(n);
    for (let idx = 0; idx < n; idx++) {
      let mask = 0;
      for (let b = 0; b < nInputs; b++) {
        if ((idx >> (nInputs - 1 - b)) & 1) mask |= 1 << b;
      }
      a[mask] = truthVec[idx] & 1;
    }
    for (let b = 0; b < nInputs; b++) {
      const step = 1 << b;
      for (let m = 0; m < n; m++) {
        if (m & step) a[m] ^= a[m ^ step];
      }
    }
    const monomials = [];
    for (let m = 0; m < n; m++) {
      if (a[m] & 1) monomials.push(m); // bitmask of variables in monomial
    }
    return monomials;
  }

  function bitCount(mask) {
    let c = 0;
    let x = mask;
    while (x) {
      x &= x - 1;
      c++;
    }
    return c;
  }

  class CSEBuilder {
    constructor(nInputs) {
      this.nInputs = nInputs;
      this.nodes = [];
      this._table = Object.create(null);
      for (let i = 0; i < nInputs; i++) {
        this.nodes.push({ id: i, op: "INPUT", inputs: [i] });
      }
    }

    addGate(op, inputs) {
      let inp = inputs.slice();
      if (op === "AND" || op === "XOR" || op === "OR") {
        if (inp[0] === inp[1] && (op === "AND" || op === "OR")) return inp[0];
        if (inp[0] > inp[1]) inp = [inp[1], inp[0]];
      }
      const key = `${op}:${inp.join(",")}`;
      if (this._table[key] !== undefined) return this._table[key];
      const id = this.nodes.length;
      this.nodes.push({ id, op, inputs: inp });
      this._table[key] = id;
      return id;
    }

    buildAndChain(ids) {
      let cur = ids[0];
      for (let i = 1; i < ids.length; i++) cur = this.addGate("AND", [cur, ids[i]]);
      return cur;
    }

    buildXorChain(ids) {
      let cur = ids[0];
      for (let i = 1; i < ids.length; i++) cur = this.addGate("XOR", [cur, ids[i]]);
      return cur;
    }

    synthesizeANF(monomials) {
      if (monomials.length === 0) {
        const nx0 = this.addGate("NOT", [0]);
        return this.addGate("AND", [0, nx0]);
      }

      let hasConstOne = false;
      const nonConst = [];
      for (let i = 0; i < monomials.length; i++) {
        if (monomials[i] === 0) hasConstOne = true;
        else nonConst.push(monomials[i]);
      }

      if (nonConst.length === 0) {
        const nx0 = this.addGate("NOT", [0]);
        return this.addGate("OR", [0, nx0]);
      }

      // Compact peephole for 2-literal OR: x_a ^ x_b ^ (x_a & x_b) === OR(x_a, x_b)
      if (nonConst.length === 3) {
        const singles = nonConst.filter((m) => bitCount(m) === 1);
        const doubles = nonConst.filter((m) => bitCount(m) === 2);
        if (singles.length === 2 && doubles.length === 1 && (singles[0] | singles[1]) === doubles[0]) {
          const va = Math.round(Math.log2(singles[0]));
          const vb = Math.round(Math.log2(singles[1]));
          const orNode = this.addGate("OR", [va, vb]);
          return hasConstOne ? this.addGate("NOT", [orNode]) : orNode;
        }
      }

      // Count variable frequency for kernel factoring
      const counts = new Int32Array(this.nInputs);
      for (let i = 0; i < nonConst.length; i++) {
        const m = nonConst[i];
        for (let v = 0; v < this.nInputs; v++) {
          if ((m >> v) & 1) counts[v]++;
        }
      }

      let bestV = 0;
      for (let v = 1; v < this.nInputs; v++) {
        if (counts[v] > counts[bestV]) bestV = v;
      }

      const bitV = 1 << bestV;
      const withV = [];
      const withoutV = [];
      for (let i = 0; i < nonConst.length; i++) {
        const m = nonConst[i];
        if (m & bitV) withV.push(m ^ bitV);
        else withoutV.push(m);
      }

      let body;
      const hasMultiWithV = withV.some((m) => m !== 0);
      if (withV.length >= 2 && hasMultiWithV) {
        const subNode = this.synthesizeANF(withV);
        const termV = this.addGate("AND", [bestV, subNode]);
        if (withoutV.length > 0) {
          const remNode = this.synthesizeANF(withoutV);
          body = this.addGate("XOR", [termV, remNode]);
        } else {
          body = termV;
        }
      } else {
        const sorted = nonConst.slice().sort((a, b) => bitCount(a) - bitCount(b) || a - b);
        const termNodes = [];
        for (let i = 0; i < sorted.length; i++) {
          const m = sorted[i];
          const vars = [];
          for (let v = 0; v < this.nInputs; v++) {
            if ((m >> v) & 1) vars.push(v);
          }
          termNodes.push(this.buildAndChain(vars));
        }
        body = this.buildXorChain(termNodes);
      }

      return hasConstOne ? this.addGate("NOT", [body]) : body;
    }
  }

  function synthesizeTruthTableToDAG(name, nInputs, nOutputs, truthFn) {
    const t0 = nowMs();
    const nRows = 1 << nInputs;
    const cols = [];
    for (let oi = 0; oi < nOutputs; oi++) cols.push(new Int32Array(nRows));

    for (let idx = 0; idx < nRows; idx++) {
      const bits = [];
      for (let b = 0; b < nInputs; b++) bits.push((idx >> (nInputs - 1 - b)) & 1);
      const out = truthFn.apply(null, bits);
      for (let oi = 0; oi < nOutputs; oi++) cols[oi][idx] = out[oi] & 1;
    }

    const cse = new CSEBuilder(nInputs);
    const outputNodeIds = [];
    for (let oi = 0; oi < nOutputs; oi++) {
      const monos = mobiusANF(cols[oi], nInputs);
      outputNodeIds.push(cse.synthesizeANF(monos));
    }

    return {
      name,
      nInputs,
      nOutputs,
      nodes: cse.nodes,
      outputNodeIds,
      expectedFn: truthFn,
      synthMs: nowMs() - t0,
    };
  }

  function autoPlaceAndRoute(dag, options = {}) {
    const opToCell = {
      NOT: CELL_NOT,
      AND: CELL_AND,
      OR: CELL_OR,
      XOR: CELL_XOR,
    };

    const nNodes = dag.nodes.length;
    const gates = dag.nodes.filter((n) => n.op !== "INPUT");
    const yPos = new Int32Array(nNodes);
    const xPos = new Int32Array(nNodes);

    // Generous 2-row spacing for clean readable architectural layout on small circuits
    const rowStride = nNodes <= 6 ? 2 : 1;
    let nextX = 4;

    for (let i = 0; i < nNodes; i++) {
      const node = dag.nodes[i];
      yPos[node.id] = 1 + i * rowStride;
      if (node.op === "INPUT") {
        xPos[node.id] = 1;
      } else if (node.op === "NOT") {
        xPos[node.id] = nextX;
        nextX += 3;
      } else {
        const xg = nextX + 1;
        xPos[node.id] = xg;
        nextX = xg + 3;
      }
    }

    const outY = [];
    const outX = [];
    const baseOutY = 1 + nNodes * rowStride;
    for (let oi = 0; oi < dag.nOutputs; oi++) {
      outY.push(baseOutY + oi * rowStride);
      outX.push(nextX);
      nextX += 2;
    }

    const H = baseOutY + dag.nOutputs * rowStride + 1;
    const W = nextX + 1;

    const builder = new CircuitBuilder({
      id: options.id || "custom",
      name: dag.name,
      height: H,
      width: W,
      nInputs: dag.nInputs,
      nOutputs: dag.nOutputs,
      inputLabels: options.inputLabels || ["A", "B", "C", "D"].slice(0, dag.nInputs),
      outputLabels: options.outputLabels || ["Out", "Out1"].slice(0, dag.nOutputs),
      expectedFn: dag.expectedFn,
      truthTable: options.truthTable || null,
    });

    const maxTapX = new Int32Array(nNodes);
    for (let i = 0; i < nNodes; i++) maxTapX[i] = xPos[i];

    for (let i = 0; i < gates.length; i++) {
      const g = gates[i];
      const xg = xPos[g.id];
      if (g.inputs.length === 1) {
        const u = g.inputs[0];
        if (xg > maxTapX[u]) maxTapX[u] = xg;
      } else {
        const u = g.inputs[0];
        const v = g.inputs[1];
        if (xg > maxTapX[u]) maxTapX[u] = xg;
        if (xg - 1 > maxTapX[v]) maxTapX[v] = xg - 1;
      }
    }
    for (let oi = 0; oi < dag.nOutputs; oi++) {
      const drv = dag.outputNodeIds[oi];
      if (outX[oi] > maxTapX[drv]) maxTapX[drv] = outX[oi];
    }

    // 1. Place inputs, gates, outputs
    for (let i = 0; i < nNodes; i++) {
      const node = dag.nodes[i];
      const y = yPos[node.id];
      const x = xPos[node.id];
      if (node.op === "INPUT") {
        builder.place(y, x, INPUT_CELL_TYPES[node.inputs[0]]);
      } else {
        builder.place(y, x, opToCell[node.op]);
      }
    }
    for (let oi = 0; oi < dag.nOutputs; oi++) {
      builder.place(outY[oi], outX[oi], OUTPUT_CELL_TYPES[oi]);
    }

    // 2. Horizontal source buses (strictly eastward)
    for (let i = 0; i < nNodes; i++) {
      const node = dag.nodes[i];
      const y = yPos[node.id];
      const x0 = xPos[node.id];
      const x1 = maxTapX[node.id];
      if (x1 > x0) builder.wire([[y, x0], [y, x1]], true);
    }

    // 3. Disjoint vertical fan-in drops (strictly southward)
    for (let i = 0; i < gates.length; i++) {
      const g = gates[i];
      const yg = yPos[g.id];
      const xg = xPos[g.id];
      if (g.inputs.length === 1) {
        const u = g.inputs[0];
        builder.wire([[yPos[u], xg], [yg, xg]], true);
      } else {
        const u = g.inputs[0];
        const v = g.inputs[1];
        builder.wire([[yPos[u], xg], [yg, xg]], true);
        builder.wire([[yPos[v], xg - 1], [yg, xg - 1], [yg, xg]], true);
      }
    }

    // 4. Output drops
    for (let oi = 0; oi < dag.nOutputs; oi++) {
      const drv = dag.outputNodeIds[oi];
      builder.wire([[yPos[drv], outX[oi]], [outY[oi], outX[oi]]], true);
    }

    return builder.build();
  }

  /**
   * Synthesize & compile a custom 2-input Boolean truth table [y00, y01, y10, y11]
   * into a self-healing strictly local 3x3 CircuitDNA in <10 ms.
   */
  function compileCustomTruthTable(bits4, name) {
    const t0 = nowMs();
    const tt = [bits4[0] ? 1 : 0, bits4[1] ? 1 : 0, bits4[2] ? 1 : 0, bits4[3] ? 1 : 0];
    const code = tt.join("");
    const knownNames = {
      "0000": "Const 0",
      "0001": "AND",
      "0010": "A & !B",
      "0011": "Pass A",
      "0100": "!A & B",
      "0101": "Pass B",
      "0110": "XOR",
      "0111": "OR",
      "1000": "NOR",
      "1001": "XNOR",
      "1010": "NOT B",
      "1011": "B -> A",
      "1100": "NOT A",
      "1101": "A -> B",
      "1110": "NAND",
      "1111": "Const 1",
    };
    const label = name || `Custom (${knownNames[code] || code})`;
    const truthFn = (a, b) => [tt[(a ? 2 : 0) | (b ? 1 : 0)]];
    const dag = synthesizeTruthTableToDAG(label, 2, 1, truthFn);
    const bp = autoPlaceAndRoute(dag, {
      id: "custom",
      inputLabels: ["A", "B"],
      outputLabels: ["Out"],
      truthTable: tt,
    });
    const extraMs = nowMs() - t0;
    return compileBlueprintToDNA(bp, { pad: 1, extraCompileMs: extraMs });
  }

  // ---------------------------------------------------------------------------
  // 5 Built-In Canonical Circuit Blueprints
  // ---------------------------------------------------------------------------
  function buildHalfAdderBlueprint() {
    const b = new CircuitBuilder({
      id: "half_adder",
      name: "Half-Adder",
      height: 11,
      width: 15,
      nInputs: 2,
      nOutputs: 2,
      inputLabels: ["A", "B"],
      outputLabels: ["Sum", "Carry"],
      expectedFn: (a, bIn) => [a ^ bIn, a & bIn],
    });
    b.place(2, 1, CELL_INPUT_A);
    b.place(8, 1, CELL_INPUT_B);
    b.place(3, 8, CELL_XOR);
    b.place(7, 8, CELL_AND);
    b.place(3, 13, CELL_OUTPUT_0);
    b.place(7, 13, CELL_OUTPUT_1);

    b.wire([[2, 1], [2, 8], [3, 8]]);
    b.wire([[2, 4], [6, 4], [6, 8], [7, 8]]);
    b.wire([[8, 1], [8, 8], [7, 8]]);
    b.wire([[8, 6], [3, 6], [3, 8]]);
    b.wire([[3, 8], [3, 13]]);
    b.wire([[7, 8], [7, 13]]);
    return b.build();
  }

  function buildMux2Blueprint() {
    const b = new CircuitBuilder({
      id: "mux2",
      name: "2-to-1 MUX",
      height: 13,
      width: 19,
      nInputs: 3,
      nOutputs: 1,
      inputLabels: ["A", "B", "Sel"],
      outputLabels: ["Out"],
      expectedFn: (a, bIn, sel) => [sel ? bIn : a],
    });
    b.place(2, 1, CELL_INPUT_A);
    b.place(10, 1, CELL_INPUT_B);
    b.place(6, 1, CELL_INPUT_C); // Sel
    b.place(4, 6, CELL_NOT);     // !Sel
    b.place(3, 11, CELL_AND);    // A & !Sel
    b.place(9, 11, CELL_AND);    // B & Sel
    b.place(6, 15, CELL_OR);     // Out
    b.place(6, 17, CELL_OUTPUT_0);

    b.wire([[2, 1], [2, 11], [3, 11]]);
    b.wire([[6, 1], [6, 6], [4, 6]]);
    b.wire([[4, 6], [4, 9], [3, 9], [3, 11]]);
    b.wire([[6, 6], [6, 11], [9, 11]]);
    b.wire([[10, 1], [10, 11], [9, 11]]);
    b.wire([[3, 11], [3, 15], [6, 15]]);
    b.wire([[9, 11], [9, 15], [6, 15]]);
    b.wire([[6, 15], [6, 17]]);
    return b.build();
  }

  function buildMajority3Blueprint() {
    const b = new CircuitBuilder({
      id: "majority3",
      name: "3-Majority",
      height: 13,
      width: 19,
      nInputs: 3,
      nOutputs: 1,
      inputLabels: ["A", "B", "C"],
      outputLabels: ["Maj"],
      expectedFn: (a, bIn, c) => [(a + bIn + c) >= 2 ? 1 : 0],
    });
    b.place(2, 1, CELL_INPUT_A);
    b.place(7, 1, CELL_INPUT_B);
    b.place(11, 1, CELL_INPUT_C);
    b.place(3, 8, CELL_AND);   // A & B
    b.place(7, 8, CELL_OR);    // A | B
    b.place(9, 13, CELL_AND);  // C & (A | B)
    b.place(6, 15, CELL_OR);   // (A & B) | (C & (A | B))
    b.place(6, 17, CELL_OUTPUT_0);

    b.wire([[2, 1], [2, 8], [3, 8]]);
    b.wire([[2, 4], [6, 4], [6, 8], [7, 8]]);
    b.wire([[7, 1], [7, 8]]);
    b.wire([[7, 6], [3, 6], [3, 8]]);
    b.wire([[7, 8], [7, 13], [9, 13]]);
    b.wire([[11, 1], [11, 13], [9, 13]]);
    b.wire([[3, 8], [3, 15], [6, 15]]);
    b.wire([[9, 13], [9, 15], [6, 15]]);
    b.wire([[6, 15], [6, 17]]);
    return b.build();
  }

  function buildParity4Blueprint() {
    const b = new CircuitBuilder({
      id: "parity4",
      name: "4-Parity",
      height: 15,
      width: 19,
      nInputs: 4,
      nOutputs: 1,
      inputLabels: ["A", "B", "C", "D"],
      outputLabels: ["Parity"],
      expectedFn: (a, bIn, c, d) => [a ^ bIn ^ c ^ d],
    });
    b.place(2, 1, CELL_INPUT_A);
    b.place(6, 1, CELL_INPUT_B);
    b.place(9, 1, CELL_INPUT_C);
    b.place(13, 1, CELL_INPUT_D);
    b.place(4, 7, CELL_XOR);
    b.place(11, 7, CELL_XOR);
    b.place(7, 13, CELL_XOR);
    b.place(7, 17, CELL_OUTPUT_0);

    b.wire([[2, 1], [2, 7], [4, 7]]);
    b.wire([[6, 1], [6, 7], [4, 7]]);
    b.wire([[9, 1], [9, 7], [11, 7]]);
    b.wire([[13, 1], [13, 7], [11, 7]]);
    b.wire([[4, 7], [4, 13], [7, 13]]);
    b.wire([[11, 7], [11, 13], [7, 13]]);
    b.wire([[7, 13], [7, 17]]);
    return b.build();
  }

  function buildRingOscillatorBlueprint() {
    // 24-cell clockwise feedback ring with 3 evenly spaced NOT gates (odd chain -> clockless pulses!)
    const b = new CircuitBuilder({
      id: "ring_oscillator",
      name: "Ring Oscillator",
      height: 11,
      width: 15,
      nInputs: 0,
      nOutputs: 1,
      isOscillator: true,
      inputLabels: [],
      outputLabels: ["Clk"],
      expectedFn: null,
    });
    b.place(2, 2, CELL_NOT);
    b.place(4, 8, CELL_NOT);
    b.place(8, 4, CELL_NOT);
    b.place(6, 12, CELL_OUTPUT_0);

    b.wire([[2, 2], [2, 8], [4, 8]], false);
    b.wire([[4, 8], [8, 8], [8, 4]], false);
    b.wire([[8, 4], [8, 2], [2, 2]], false);
    b.wire([[6, 8], [6, 12]], false);
    return b.build();
  }

  const PRESET_BUILDERS = {
    half_adder: buildHalfAdderBlueprint,
    mux2: buildMux2Blueprint,
    majority3: buildMajority3Blueprint,
    parity4: buildParity4Blueprint,
    ring_oscillator: buildRingOscillatorBlueprint,
  };

  const PRESET_LIST = [
    { id: "half_adder", label: "Adder", name: "Half-Adder" },
    { id: "mux2", label: "MUX", name: "2-to-1 MUX" },
    { id: "majority3", label: "Maj", name: "3-Majority" },
    { id: "parity4", label: "Parity", name: "4-Parity" },
    { id: "ring_oscillator", label: "Osc", name: "Ring Oscillator" },
  ];

  function compilePreset(presetId) {
    const fn = PRESET_BUILDERS[presetId];
    if (!fn) throw new Error(`Unknown circuit preset: ${presetId}`);
    const t0 = nowMs();
    const bp = fn();
    return compileBlueprintToDNA(bp, { pad: 1, extraCompileMs: nowMs() - t0 });
  }

  // ---------------------------------------------------------------------------
  // Dual-Layer Strictly Local 3x3 Self-Healing Circuit Engine
  // ---------------------------------------------------------------------------
  class SelfHealingCircuitEngine {
    constructor(dna, options = {}) {
      this.dna = dna;
      this.margin = options.margin ?? 3;
      const span = Math.max(dna.height, dna.width);
      this.gridH = span + 2 * this.margin;
      this.gridW = span + 2 * this.margin;
      this.offY = Math.floor((this.gridH - dna.height) * 0.5);
      this.offX = Math.floor((this.gridW - dna.width) * 0.5);
      this.nCells = this.gridH * this.gridW;

      // Primary cellular state arrays (strictly local per-cell channels)
      this.m = new Float32Array(this.nCells);
      this.u = new Float64Array(this.nCells);
      this.v = new Float64Array(this.nCells);
      this.cellType = new Uint8Array(this.nCells);
      this.dir = new Uint8Array(this.nCells);
      this.sigH = new Uint8Array(this.nCells);
      this.sigV = new Uint8Array(this.nCells);
      this.sig = new Uint8Array(this.nCells);
      this.wound = new Float32Array(this.nCells);
      this.overgrowth = new Uint8Array(this.nCells);

      // Visual-only decay buffers (never read by local transition laws)
      this.scar = new Float32Array(this.nCells);
      this.pulseGlow = new Float32Array(this.nCells);

      // Double buffers
      this._m = new Float32Array(this.nCells);
      this._u = new Float64Array(this.nCells);
      this._v = new Float64Array(this.nCells);
      this._cellType = new Uint8Array(this.nCells);
      this._dir = new Uint8Array(this.nCells);
      this._sigH = new Uint8Array(this.nCells);
      this._sigV = new Uint8Array(this.nCells);
      this._wound = new Float32Array(this.nCells);
      this._overgrowth = new Uint8Array(this.nCells);

      // S1/S2 wound-gated sparse wake masks
      this.morphActiveMask = new Uint8Array(this.nCells);
      this._nextMorphActive = new Uint8Array(this.nCells);
      this.sigActiveMask = new Uint8Array(this.nCells);
      this._nextSigActive = new Uint8Array(this.nCells);

      // Pre-allocated scratch buffers for zero-GC verifyTruthTable()
      this._simH = new Uint8Array(this.nCells);
      this._simV = new Uint8Array(this.nCells);
      this._simTmpH = new Uint8Array(this.nCells);
      this._simTmpV = new Uint8Array(this.nCells);
      this._liveCircuitIdx = new Int32Array(this.nCells);
      this._decScratch = { m: 0, cellType: CELL_EMPTY, dir: 0 };

      // Live external input pins [A, B, C, D]
      this.inputs = [1, 0, 1, 0];

      // Telemetry
      this.stepCount = 0;
      this.lastEvaluatedCells = 0;
      this.lastAliveCircuitCells = 0;
      this.lastAliveScaffoldCells = 0;
      this.lastTotalWound = 0;
      this.lazarusMarker = null;
    }

    setInputs(bits) {
      let changed = false;
      for (let i = 0; i < 4; i++) {
        const b = bits[i] ? 1 : 0;
        if (this.inputs[i] !== b) {
          this.inputs[i] = b;
          changed = true;
        }
      }
      if (changed) this._wakeAllInputCells();
    }

    toggleInput(index) {
      if (index < 0 || index >= 4) return 0;
      this.inputs[index] = this.inputs[index] ? 0 : 1;
      this._wakeAllInputCells();
      return this.inputs[index];
    }

    _wakeAllInputCells() {
      const H = this.gridH;
      const W = this.gridW;
      for (let y = 0; y < H; y++) {
        const row = y * W;
        for (let x = 0; x < W; x++) {
          const idx = row + x;
          const t = this.cellType[idx];
          if (t >= CELL_INPUT_A && t <= CELL_INPUT_D && this.m[idx] > 0.5) {
            this._wakeSignalCross(y, x);
          }
        }
      }
    }

    _wakeMorphNeighborhood(cy, cx, radius = 2) {
      const H = this.gridH;
      const W = this.gridW;
      for (let dy = -radius; dy <= radius; dy++) {
        const y = cy + dy;
        if (y < 0 || y >= H) continue;
        const row = y * W;
        for (let dx = -radius; dx <= radius; dx++) {
          const x = cx + dx;
          if (x < 0 || x >= W) continue;
          this.morphActiveMask[row + x] = 1;
        }
      }
    }

    _wakeSignalCross(y, x, targetMask) {
      const mask = targetMask || this.sigActiveMask;
      const W = this.gridW;
      const H = this.gridH;
      const idx = y * W + x;
      mask[idx] = 1;
      if (y > 0) mask[idx - W] = 1;
      if (y < H - 1) mask[idx + W] = 1;
      if (x > 0) mask[idx - 1] = 1;
      if (x < W - 1) mask[idx + 1] = 1;
    }

    wakeAll() {
      this.morphActiveMask.fill(1);
      this.sigActiveMask.fill(1);
    }

    clearGrid() {
      this.m.fill(0);
      this.u.fill(0);
      this.v.fill(0);
      this.cellType.fill(CELL_EMPTY);
      this.dir.fill(0);
      this.sigH.fill(0);
      this.sigV.fill(0);
      this.sig.fill(0);
      this.wound.fill(0);
      this.overgrowth.fill(0);
      this.scar.fill(0);
      this.pulseGlow.fill(0);
      this.morphActiveMask.fill(0);
      this.sigActiveMask.fill(0);
      this.stepCount = 0;
      this.lastAliveCircuitCells = 0;
      this.lastAliveScaffoldCells = 0;
      this.lastEvaluatedCells = 0;
      this.lastTotalWound = 0;
      this.lazarusMarker = null;
    }

    _recountAlive() {
      let circ = 0;
      let scaf = 0;
      for (let i = 0; i < this.nCells; i++) {
        if (this.m[i] > 0.5) {
          scaf++;
          if (this.cellType[i] !== CELL_EMPTY) circ++;
        }
      }
      this.lastAliveCircuitCells = circ;
      this.lastAliveScaffoldCells = scaf;
    }

    /**
     * Plant ONE single seed cell carrying ONLY local coordinate (u=0, v=0).
     */
    seedSingleCell(cy = null, cx = null, seedU = 0.0, seedV = 0.0) {
      this.clearGrid();
      const y = cy !== null ? cy : this.offY + this.dna.seedY;
      const x = cx !== null ? cx : this.offX + this.dna.seedX;
      const idx = y * this.gridW + x;
      const dec = this.dna.decodeAt(seedU, seedV, this._decScratch);

      this.m[idx] = 1.0;
      this.u[idx] = seedU;
      this.v[idx] = seedV;
      this.cellType[idx] = dec.cellType;
      this.dir[idx] = dec.dir;
      this.wound[idx] = 1.8;

      this._wakeMorphNeighborhood(y, x, 2);
      this._wakeSignalCross(y, x);
      this.lazarusMarker = { y, x, ttl: 95 };
      this._recountAlive();
    }

    /**
     * Initialize directly at healthy equilibrium (with settled live signals).
     */
    initializeHealthy() {
      this.clearGrid();
      const H = this.dna.height;
      const W = this.dna.width;
      const dec = this._decScratch;

      for (let dy = 0; dy < H; dy++) {
        const v = (dy - this.dna.seedY) / this.dna.coordScale;
        const gy = this.offY + dy;
        for (let dx = 0; dx < W; dx++) {
          const u = (dx - this.dna.seedX) / this.dna.coordScale;
          const gx = this.offX + dx;
          this.dna.decodeAt(u, v, dec);
          if (dec.m > 0.5) {
            const idx = gy * this.gridW + gx;
            this.m[idx] = 1.0;
            this.u[idx] = u;
            this.v[idx] = v;
            this.cellType[idx] = dec.cellType;
            this.dir[idx] = dec.dir;
            this.sigActiveMask[idx] = 1;
          }
        }
      }
      this._recountAlive();

      // Settle live signals purely locally so initial schematic is immediately computing
      const settle = this.dna.isOscillator ? 10 : this.gridH + this.gridW;
      for (let s = 0; s < settle; s++) {
        this._stepSignalsOnly(this.inputs, 1.0, false, Math.random);
      }
      this.pulseGlow.fill(0);
      this.morphActiveMask.fill(0);
      if (!this.dna.isOscillator) this.sigActiveMask.fill(0);
      this.lastEvaluatedCells = 0;
      this.lastTotalWound = 0;
    }

    // -------------------------------------------------------------------------
    // Interactive Sabotage & Radiation Primitives
    // -------------------------------------------------------------------------
    _killCell(y, x) {
      const W = this.gridW;
      const idx = y * W + x;
      const wasCircuit = this.m[idx] > 0.5 && this.cellType[idx] !== CELL_EMPTY;
      this.m[idx] = 0;
      this.u[idx] = 0;
      this.v[idx] = 0;
      this.cellType[idx] = CELL_EMPTY;
      this.dir[idx] = 0;
      this.sigH[idx] = 0;
      this.sigV[idx] = 0;
      this.sig[idx] = 0;
      this.overgrowth[idx] = 0;
      this.wound[idx] = wasCircuit ? 1.5 : 0.4;
      if (wasCircuit) this.scar[idx] = 1.0;
      this.morphActiveMask[idx] = 1;
      this._wakeSignalCross(y, x);
    }

    eraseCircle(cy, cx, radius) {
      const H = this.gridH;
      const W = this.gridW;
      const r2 = radius * radius;
      const wakeR2 = (radius + 2.2) * (radius + 2.2);
      const rInt = Math.ceil(radius) + 2;

      for (let dy = -rInt; dy <= rInt; dy++) {
        const y = Math.round(cy + dy);
        if (y < 0 || y >= H) continue;
        for (let dx = -rInt; dx <= rInt; dx++) {
          const x = Math.round(cx + dx);
          if (x < 0 || x >= W) continue;
          const d2 = dy * dy + dx * dx;
          const idx = y * W + x;
          if (d2 <= r2) {
            this._killCell(y, x);
          } else if (d2 <= wakeR2) {
            this.morphActiveMask[idx] = 1;
            if (this.m[idx] > 0.5) {
              this.wound[idx] = Math.max(this.wound[idx], 1.25);
              this._wakeSignalCross(y, x);
            }
          }
        }
      }
      this._recountAlive();
    }

    /**
     * Slice cleanly across live circuit wires & gates (guaranteed to hit active logic!).
     */
    slashCut(vertical = true) {
      const H = this.gridH;
      const W = this.gridW;

      // Find bounding box of currently living circuit cells so slash always hits real wires/gates
      let minY = H, maxY = -1, minX = W, maxX = -1;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const idx = y * W + x;
          if (this.m[idx] > 0.5 && this.cellType[idx] !== CELL_EMPTY) {
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
          }
        }
      }
      if (maxX < minX) return 0;

      const midX = Math.floor((minX + maxX) * 0.5);
      const midY = Math.floor((minY + maxY) * 0.5);
      const halfThick = (maxX - minX) >= 10 ? 2 : 1;
      let cutCount = 0;

      for (let y = Math.max(0, minY - 1); y <= Math.min(H - 1, maxY + 1); y++) {
        for (let x = Math.max(0, minX - 1); x <= Math.min(W - 1, maxX + 1); x++) {
          const hit = vertical
            ? Math.abs(x - midX) <= halfThick
            : Math.abs(y - midY - Math.round((x - midX) * 0.3)) <= halfThick;
          if (hit) {
            if (this.m[y * W + x] > 0.5) cutCount++;
            this._killCell(y, x);
          }
        }
      }
      this.morphActiveMask.fill(1);
      this.sigActiveMask.fill(1);
      this._recountAlive();
      return cutCount;
    }

    /**
     * Blast wipe (`wipeFraction` e.g. 0.50) OR 99.9% single-cell Lazarus wipe (`singleCell = true`).
     */
    catastrophicWipe(wipeFraction = 0.5, singleCell = false, rngOpt = null) {
      const rng = rngOpt || Math.random;
      const H = this.gridH;
      const W = this.gridW;
      const aliveIdx = [];
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const idx = y * W + x;
          if (this.m[idx] > 0.5 && this.cellType[idx] !== CELL_EMPTY) {
            aliveIdx.push(idx);
          }
        }
      }
      if (aliveIdx.length === 0) {
        this.seedSingleCell();
        return { survived: 1, wipedPct: 99.9 };
      }

      const chosen = aliveIdx[Math.floor(rng() * aliveIdx.length)];
      const keepY = Math.floor(chosen / W);
      const keepX = chosen % W;

      let survived = 0;
      if (singleCell) {
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) {
            const idx = y * W + x;
            if (y === keepY && x === keepX) {
              survived = 1;
              this.wound[idx] = 2.0;
              this.scar[idx] = 0;
            } else if (this.m[idx] > 0.5) {
              this._killCell(y, x);
            } else {
              this.wound[idx] = 0;
            }
          }
        }
        this.morphActiveMask.fill(0);
        this._wakeMorphNeighborhood(keepY, keepX, 3);
        this.lazarusMarker = { y: keepY, x: keepX, ttl: 110 };
      } else {
        // Spatial 50% blast centered slightly right of center (severs core gates & wires!)
        let sumY = 0, sumX = 0;
        for (let i = 0; i < aliveIdx.length; i++) {
          sumY += Math.floor(aliveIdx[i] / W);
          sumX += aliveIdx[i] % W;
        }
        const cy = Math.round(sumY / aliveIdx.length);
        const cx = Math.round(sumX / aliveIdx.length);

        // Sort living cells by distance to blast center and kill top wipeFraction
        const dists = aliveIdx.map((idx) => {
          const y = Math.floor(idx / W);
          const x = idx % W;
          return { idx, y, x, d2: (y - cy) * (y - cy) + (x - cx) * (x - cx) + rng() * 1.5 };
        });
        dists.sort((a, b) => a.d2 - b.d2);
        const killCount = Math.max(1, Math.min(aliveIdx.length - 1, Math.round(aliveIdx.length * wipeFraction)));
        for (let i = 0; i < killCount; i++) {
          this._killCell(dists[i].y, dists[i].x);
        }
        survived = aliveIdx.length - killCount;
        this.morphActiveMask.fill(1);
        this.sigActiveMask.fill(1);
      }

      this._recountAlive();
      const wipedPct = 100 * (1 - survived / Math.max(1, aliveIdx.length));
      return { survived, wipedPct, keepY, keepX };
    }

    /**
     * Inject cosmic-ray radiation: live signal bit-flips + micro-cuts into living wires/gates.
     */
    injectCosmicRays(intensity = 0.04, rngOpt = null) {
      const rng = rngOpt || Math.random;
      const H = this.gridH;
      const W = this.gridW;
      const nHits = Math.max(1, Math.round(this.dna.expectedCircuitCells * intensity));
      for (let k = 0; k < nHits; k++) {
        const y = this.offY + Math.floor(rng() * this.dna.height);
        const x = this.offX + Math.floor(rng() * this.dna.width);
        if (y < 0 || y >= H || x < 0 || x >= W) continue;
        const idx = y * W + x;
        if (this.m[idx] > 0.5 && this.cellType[idx] !== CELL_EMPTY) {
          if (rng() < 0.45) {
            this._killCell(y, x);
            this._wakeMorphNeighborhood(y, x, 2);
          } else {
            // Single-event upset: transient signal bit-flip + local wound spark
            this.sigH[idx] = this.sigH[idx] ? 0 : 1;
            this.sigV[idx] = this.sigV[idx] ? 0 : 1;
            this.sig[idx] = this.sigH[idx] | this.sigV[idx];
            this.wound[idx] = Math.max(this.wound[idx], 1.1);
            this.pulseGlow[idx] = 1.0;
            this._wakeSignalCross(y, x);
            this._wakeMorphNeighborhood(y, x, 1);
          }
        }
      }
      this._recountAlive();
    }

    // -------------------------------------------------------------------------
    // Strictly Local Layer B Signal Propagation Helper
    // -------------------------------------------------------------------------
    _stepSignalsOnly(inputs, fireRateSignal, sparseMode, rng) {
      const H = this.gridH;
      const W = this.gridW;
      const mArr = this.m;
      const typeArr = this.cellType;
      const dirArr = this.dir;
      const prevH = this.sigH;
      const prevV = this.sigV;
      const nextH = this._sigH;
      const nextV = this._sigV;
      const nextActive = this._nextSigActive;

      nextH.set(prevH);
      nextV.set(prevV);
      nextActive.fill(0);

      if (!sparseMode) this.sigActiveMask.fill(1);

      const inA = inputs[0] ? 1 : 0;
      const inB = inputs[1] ? 1 : 0;
      const inC = inputs[2] ? 1 : 0;
      const inD = inputs[3] ? 1 : 0;
      let sigEval = 0;

      for (let y = 0; y < H; y++) {
        const yOff = y * W;
        for (let x = 0; x < W; x++) {
          const idx = yOff + x;
          if (this.pulseGlow[idx] > 0.01) {
            this.pulseGlow[idx] *= 0.80;
          } else {
            this.pulseGlow[idx] = 0;
          }

          if (sparseMode && this.sigActiveMask[idx] === 0) continue;

          const alive = mArr[idx] > 0.5;
          const t = typeArr[idx];
          if (!alive || t === CELL_EMPTY) {
            if (prevH[idx] !== 0 || prevV[idx] !== 0) {
              nextH[idx] = 0;
              nextV[idx] = 0;
              this._wakeSignalCross(y, x, nextActive);
            }
            continue;
          }

          sigEval++;

          if (fireRateSignal < 1.0 && rng() > fireRateSignal) {
            nextActive[idx] = 1;
            continue;
          }

          // Strictly local 4-neighbor signal read
          const nVal = y > 0 && mArr[idx - W] > 0.5 ? prevV[idx - W] : 0;
          const sVal = y < H - 1 && mArr[idx + W] > 0.5 ? prevV[idx + W] : 0;
          const wVal = x > 0 && mArr[idx - 1] > 0.5 ? prevH[idx - 1] : 0;
          const eVal = x < W - 1 && mArr[idx + 1] > 0.5 ? prevH[idx + 1] : 0;

          const d = dirArr[idx];
          const inN = (d & DIR_N) ? 1 : 0;
          const inS = (d & DIR_S) ? 1 : 0;
          const inW = (d & DIR_W) ? 1 : 0;
          const inE = (d & DIR_E) ? 1 : 0;

          let candH = 0;
          let candV = 0;

          if (t === CELL_WIRE_BRIDGE) {
            candH = ((inW && wVal) || (inE && eVal)) ? 1 : 0;
            candV = ((inN && nVal) || (inS && sVal)) ? 1 : 0;
          } else {
            let val = 0;
            if (t === CELL_INPUT_A) val = inA;
            else if (t === CELL_INPUT_B) val = inB;
            else if (t === CELL_INPUT_C) val = inC;
            else if (t === CELL_INPUT_D) val = inD;
            else {
              const nIn = inN + inS + inW + inE;
              const nHigh =
                (inN && nVal ? 1 : 0) +
                (inS && sVal ? 1 : 0) +
                (inW && wVal ? 1 : 0) +
                (inE && eVal ? 1 : 0);
              if (t === CELL_WIRE || t === CELL_OR || t === CELL_OUTPUT_0 || t === CELL_OUTPUT_1) {
                val = nHigh > 0 ? 1 : 0;
              } else if (t === CELL_NOT) {
                val = nIn > 0 && nHigh === 0 ? 1 : 0;
              } else if (t === CELL_AND) {
                val = nIn > 0 && nHigh === nIn ? 1 : 0;
              } else if (t === CELL_XOR) {
                val = nHigh & 1;
              }
            }
            candH = val;
            candV = val;
          }

          nextH[idx] = candH;
          nextV[idx] = candV;
          if (candH !== prevH[idx] || candV !== prevV[idx]) {
            this.pulseGlow[idx] = 1.0;
            this._wakeSignalCross(y, x, nextActive);
          }
        }
      }

      // Swap signal buffers
      let tmp = this.sigH; this.sigH = this._sigH; this._sigH = tmp;
      tmp = this.sigV; this.sigV = this._sigV; this._sigV = tmp;
      tmp = this.sigActiveMask; this.sigActiveMask = this._nextSigActive; this._nextSigActive = tmp;

      for (let i = 0; i < this.nCells; i++) {
        this.sig[i] = this.sigH[i] | this.sigV[i];
      }
      return sigEval;
    }

    // -------------------------------------------------------------------------
    // Core Dual-Layer Strictly Local 3x3 Step (Morphogenesis + Live Signals)
    // -------------------------------------------------------------------------
    step(options = {}) {
      const fireRate = options.fireRate ?? 0.6;
      const fireRateSignal = options.fireRateSignal ?? 1.0;
      const h10BrakeEnabled = options.h10BrakeEnabled ?? true;
      const sparseMode = options.sparseMode ?? true;
      const inputs = options.inputs || this.inputs;
      const rng = options.rng || Math.random;

      const H = this.gridH;
      const W = this.gridW;
      const mArr = this.m;
      const uArr = this.u;
      const vArr = this.v;
      const typeArr = this.cellType;
      const dirArr = this.dir;
      const wArr = this.wound;
      const overArr = this.overgrowth;

      this._m.set(mArr);
      this._u.set(uArr);
      this._v.set(vArr);
      this._cellType.set(typeArr);
      this._dir.set(dirArr);
      this._wound.set(wArr);
      this._overgrowth.set(overArr);
      this._nextMorphActive.fill(0);

      if (!sparseMode || !h10BrakeEnabled) {
        this.morphActiveMask.fill(1);
      }

      const coordStep = 1.0 / this.dna.coordScale;
      const dec = this._decScratch;

      let morphEvaluated = 0;
      let aliveCircuit = 0;
      let aliveScaffold = 0;
      let totalWound = 0;

      // === Layer A: Strictly Local 3x3 Sobel Coordinate Consensus + DNA Expression ===
      for (let y = 0; y < H; y++) {
        const yOff = y * W;
        for (let x = 0; x < W; x++) {
          const idx = yOff + x;

          // Gently decay visual scar memory on unhealed dead cells
          if (this.scar[idx] > 0.005 && mArr[idx] <= 0.5) {
            this.scar[idx] *= 0.992;
          } else if (mArr[idx] > 0.5) {
            this.scar[idx] = 0;
          }

          if (sparseMode && this.morphActiveMask[idx] === 0) {
            if (mArr[idx] > 0.5) {
              aliveScaffold++;
              if (typeArr[idx] !== CELL_EMPTY) aliveCircuit++;
            }
            if (wArr[idx] > 0.004) {
              const dw = wArr[idx] * 0.76;
              this._wound[idx] = dw;
              totalWound += dw;
            } else {
              this._wound[idx] = 0;
            }
            continue;
          }

          // Gather strictly local 3x3 Sobel-weighted neighbor consensus
          let denom = 0.0;
          let sumMu = 0.0;
          let sumMv = 0.0;
          let gradX = 0.0;
          let gradY = 0.0;

          for (let k = 0; k < 8; k++) {
            const ox = NBR_OFFSETS[k][0];
            const oy = NBR_OFFSETS[k][1];
            const nw = NBR_OFFSETS[k][2];
            const ny = y + oy;
            const nx = x + ox;
            if (ny < 0 || ny >= H || nx < 0 || nx >= W) continue;
            const nIdx = ny * W + nx;
            if (mArr[nIdx] > 0.5) {
              denom += nw;
              sumMu += nw * uArr[nIdx];
              sumMv += nw * vArr[nIdx];
              gradX += nw * ox;
              gradY += nw * oy;
            }
          }

          const isAlive = mArr[idx] > 0.5;
          const hasNbr = denom > 0.5;

          if (!isAlive && !hasNbr) {
            this._wound[idx] = wArr[idx] * 0.7;
            totalWound += this._wound[idx];
            continue;
          }

          morphEvaluated++;

          // Asynchronous clock-free update mask (never drops an active wakeup token)
          if (fireRate < 1.0 && rng() > fireRate) {
            this._nextMorphActive[idx] = 1;
            if (isAlive) {
              aliveScaffold++;
              if (typeArr[idx] !== CELL_EMPTY) aliveCircuit++;
            }
            totalWound += wArr[idx];
            continue;
          }

          let uHat = uArr[idx];
          let vHat = vArr[idx];
          if (hasNbr) {
            uHat = (sumMu - coordStep * gradX) / denom;
            vHat = (sumMv - coordStep * gradY) / denom;
          }

          // Strictly local DNA gene readout at (uHat, vHat)
          this.dna.decodeAt(uHat, vHat, dec);
          let shouldLive = dec.m > 0.5;
          let isOver = 0;
          if (!h10BrakeEnabled && !shouldLive) {
            shouldLive = true;
            isOver = 1;
          }

          let nm = 0.0;
          let nu = 0.0;
          let nv = 0.0;
          let nt = CELL_EMPTY;
          let nd = 0;
          let nw = 0.0;

          if (shouldLive) {
            nm = 1.0;
            nu = uHat;
            nv = vHat;
            nt = isOver ? CELL_EMPTY : dec.cellType;
            nd = isOver ? 0 : dec.dir;

            const fateMismatch = nt !== typeArr[idx] ? 1.0 : 0.0;
            const dirMismatch = nd !== dirArr[idx] ? 0.5 : 0.0;
            const coordErr = Math.hypot(nu - uArr[idx], nv - vArr[idx]) * this.dna.coordScale;
            nw = (isAlive ? 0.0 : 1.3) + fateMismatch + dirMismatch + Math.min(1.0, coordErr * 0.8);
            if (isOver) nw = Math.max(nw, 0.85);

            aliveScaffold++;
            if (nt !== CELL_EMPTY) aliveCircuit++;
            this.scar[idx] = 0;
          } else {
            nw = isAlive ? 1.1 : 0.0;
          }

          if (nw > 2.0) nw = 2.0;

          this._m[idx] = nm;
          this._u[idx] = nu;
          this._v[idx] = nv;
          this._cellType[idx] = nt;
          this._dir[idx] = nd;
          this._wound[idx] = nw;
          this._overgrowth[idx] = isOver;
          totalWound += nw;

          const changed =
            isAlive !== shouldLive ||
            nt !== typeArr[idx] ||
            nd !== dirArr[idx] ||
            isOver !== overArr[idx];

          if (nw > 0.01 || changed) {
            for (let oy = -1; oy <= 1; oy++) {
              const ny = y + oy;
              if (ny < 0 || ny >= H) continue;
              const nRow = ny * W;
              for (let ox = -1; ox <= 1; ox++) {
                const nx = x + ox;
                if (nx < 0 || nx >= W) continue;
                this._nextMorphActive[nRow + nx] = 1;
              }
            }
            if (changed) {
              this._wakeSignalCross(y, x);
            }
          }
        }
      }

      // Swap Layer A buffers
      let t;
      t = this.m; this.m = this._m; this._m = t;
      t = this.u; this.u = this._u; this._u = t;
      t = this.v; this.v = this._v; this._v = t;
      t = this.cellType; this.cellType = this._cellType; this._cellType = t;
      t = this.dir; this.dir = this._dir; this._dir = t;
      t = this.wound; this.wound = this._wound; this._wound = t;
      t = this.overgrowth; this.overgrowth = this._overgrowth; this._overgrowth = t;
      t = this.morphActiveMask; this.morphActiveMask = this._nextMorphActive; this._nextMorphActive = t;

      // === Layer B: Concurrent Strictly Local 4-Neighbor Signal Propagation ===
      const sigEvaluated = this._stepSignalsOnly(inputs, fireRateSignal, sparseMode, rng);

      this.stepCount++;
      this.lastEvaluatedCells = Math.min(this.nCells, morphEvaluated + sigEvaluated);
      this.lastAliveCircuitCells = aliveCircuit;
      this.lastAliveScaffoldCells = aliveScaffold;
      this.lastTotalWound = totalWound;

      if (this.lazarusMarker && this.lazarusMarker.ttl > 0) {
        this.lazarusMarker.ttl--;
      }
    }

    /**
     * Read current live output values directly from living OUTPUT_0..OUTPUT_k cells.
     * Returns null for any output pad that is currently dead/severed.
     */
    readOutputs() {
      const nOut = this.dna.nOutputs;
      const out = [];
      for (let oi = 0; oi < nOut; oi++) {
        const targetType = OUTPUT_CELL_TYPES[oi];
        let found = false;
        let val = 0;
        for (let i = 0; i < this.nCells; i++) {
          if (this.m[i] > 0.5 && this.cellType[i] === targetType) {
            found = true;
            val = this.sigH[i] | this.sigV[i];
            break;
          }
        }
        out.push(found ? val : null);
      }
      return out;
    }

    /**
     * Live Zero-Peeking Truth-Table Verification!
     * Evaluates all 2^k input rows (or sustained clockless oscillation for Ring Oscillator)
     * strictly through the CURRENT live cellular grid's living wires & gates (with morphogenesis
     * frozen at the current snapshot so broken gates/wires genuinely fail until regrown!).
     */
    verifyTruthTable() {
      const H = this.gridH;
      const W = this.gridW;
      const mArr = this.m;
      const typeArr = this.cellType;
      const dirArr = this.dir;

      // Collect currently living circuit cell indices (identical to full-grid Layer B since dead cells = 0)
      const liveIdx = this._liveCircuitIdx;
      let nLive = 0;
      let out0Idx = -1;
      let out1Idx = -1;
      for (let i = 0; i < this.nCells; i++) {
        if (mArr[i] > 0.5 && typeArr[i] !== CELL_EMPTY) {
          liveIdx[nLive++] = i;
          if (typeArr[i] === CELL_OUTPUT_0) out0Idx = i;
          else if (typeArr[i] === CELL_OUTPUT_1) out1Idx = i;
        }
      }

      let simH = this._simH;
      let simV = this._simV;
      let tmpH = this._simTmpH;
      let tmpV = this._simTmpV;

      const stepFrozenSignals = (inA, inB, inC, inD) => {
        for (let k = 0; k < nLive; k++) {
          const idx = liveIdx[k];
          const y = Math.floor(idx / W);
          const x = idx - y * W;
          const t = typeArr[idx];
          const d = dirArr[idx];

          const nVal = y > 0 ? simV[idx - W] : 0;
          const sVal = y < H - 1 ? simV[idx + W] : 0;
          const wVal = x > 0 ? simH[idx - 1] : 0;
          const eVal = x < W - 1 ? simH[idx + 1] : 0;

          const inN = (d & DIR_N) ? 1 : 0;
          const inS = (d & DIR_S) ? 1 : 0;
          const inW = (d & DIR_W) ? 1 : 0;
          const inE = (d & DIR_E) ? 1 : 0;

          if (t === CELL_WIRE_BRIDGE) {
            tmpH[idx] = ((inW && wVal) || (inE && eVal)) ? 1 : 0;
            tmpV[idx] = ((inN && nVal) || (inS && sVal)) ? 1 : 0;
          } else {
            let val = 0;
            if (t === CELL_INPUT_A) val = inA;
            else if (t === CELL_INPUT_B) val = inB;
            else if (t === CELL_INPUT_C) val = inC;
            else if (t === CELL_INPUT_D) val = inD;
            else {
              const nIn = inN + inS + inW + inE;
              const nHigh =
                (inN && nVal ? 1 : 0) +
                (inS && sVal ? 1 : 0) +
                (inW && wVal ? 1 : 0) +
                (inE && eVal ? 1 : 0);
              if (t === CELL_WIRE || t === CELL_OR || t === CELL_OUTPUT_0 || t === CELL_OUTPUT_1) {
                val = nHigh > 0 ? 1 : 0;
              } else if (t === CELL_NOT) {
                val = nIn > 0 && nHigh === 0 ? 1 : 0;
              } else if (t === CELL_AND) {
                val = nIn > 0 && nHigh === nIn ? 1 : 0;
              } else if (t === CELL_XOR) {
                val = nHigh & 1;
              }
            }
            tmpH[idx] = val;
            tmpV[idx] = val;
          }
        }
        // Swap
        let sw = simH; simH = tmpH; tmpH = sw;
        sw = simV; simV = tmpV; tmpV = sw;
      };

      // --- Case 1: Clockless Ring Oscillator Verification ---
      if (this.dna.isOscillator) {
        simH.fill(0);
        simV.fill(0);
        tmpH.fill(0);
        tmpV.fill(0);

        const outAlive = out0Idx !== -1;
        let saw0 = false;
        let saw1 = false;
        let transitions = 0;

        if (outAlive) {
          // Warmup > ring perimeter so any broken open-loop ring drains to a static constant!
          for (let s = 0; s < 36; s++) stepFrozenSignals(0, 0, 0, 0);
          let prev = simH[out0Idx] | simV[out0Idx];
          if (prev === 0) saw0 = true;
          else saw1 = true;

          // Observation window > 2 * ring perimeter guarantees >= 2 flips for ANY intact odd-NOT loop
          for (let s = 0; s < 52; s++) {
            stepFrozenSignals(0, 0, 0, 0);
            const cur = simH[out0Idx] | simV[out0Idx];
            if (cur === 0) saw0 = true;
            else saw1 = true;
            if (cur !== prev) {
              transitions++;
              prev = cur;
            }
          }
        }

        const rows = [
          { label: "Output Alive", ok: outAlive },
          { label: "Low Phase", ok: outAlive && saw0 },
          { label: "High Phase", ok: outAlive && saw1 },
          { label: "Clockless Pulse", ok: outAlive && transitions >= 2 },
        ];
        let correct = 0;
        for (let i = 0; i < rows.length; i++) if (rows[i].ok) correct++;
        return {
          accuracyPct: (100 * correct) / rows.length,
          correct,
          total: rows.length,
          isOscillator: true,
          oscTransitions: transitions,
          rows,
        };
      }

      // --- Case 2: Exhaustive 2^k Combinational Truth-Table Verification ---
      const nIn = this.dna.nInputs;
      const nOut = this.dna.nOutputs;
      const total = 1 << nIn;
      const settleSteps = H + W + 12;
      const rows = [];
      let correct = 0;

      for (let r = 0; r < total; r++) {
        simH.fill(0);
        simV.fill(0);
        tmpH.fill(0);
        tmpV.fill(0);

        const bits = [];
        for (let b = 0; b < nIn; b++) bits.push((r >> (nIn - 1 - b)) & 1);
        const inA = bits[0] || 0;
        const inB = bits[1] || 0;
        const inC = bits[2] || 0;
        const inD = bits[3] || 0;

        for (let s = 0; s < settleSteps; s++) {
          stepFrozenSignals(inA, inB, inC, inD);
        }

        const got = [];
        if (nOut >= 1) got.push(out0Idx !== -1 ? (simH[out0Idx] | simV[out0Idx]) : null);
        if (nOut >= 2) got.push(out1Idx !== -1 ? (simH[out1Idx] | simV[out1Idx]) : null);

        const expected = this.dna.expectedFn.apply(null, bits);
        let ok = true;
        for (let oi = 0; oi < nOut; oi++) {
          if (got[oi] !== expected[oi]) {
            ok = false;
            break;
          }
        }
        if (ok) correct++;
        rows.push({ inputs: bits, expected, got, ok });
      }

      return {
        accuracyPct: (100 * correct) / total,
        correct,
        total,
        isOscillator: false,
        oscTransitions: 0,
        rows,
      };
    }

    getTelemetry() {
      const alivePct = Math.min(
        100,
        (100 * this.lastAliveCircuitCells) / Math.max(1, this.dna.expectedCircuitCells)
      );
      const sparseSavedPct = Math.max(
        0,
        100 * (1 - this.lastEvaluatedCells / Math.max(1, this.nCells))
      );
      return {
        stepCount: this.stepCount,
        aliveCircuitCells: this.lastAliveCircuitCells,
        expectedCircuitCells: this.dna.expectedCircuitCells,
        aliveScaffoldCells: this.lastAliveScaffoldCells,
        expectedScaffoldCells: this.dna.expectedScaffoldCells,
        alivePct,
        evaluatedCells: this.lastEvaluatedCells,
        totalCells: this.nCells,
        sparseSavedPct,
        totalWound: this.lastTotalWound,
      };
    }
  }

  const VitaCircuitEngine = {
    CELL_TYPES,
    CELL_TYPE_NAMES,
    DIR_N,
    DIR_S,
    DIR_W,
    DIR_E,
    PRESET_LIST,
    CircuitBuilder,
    CircuitDNA,
    SelfHealingCircuitEngine,
    compilePreset,
    compileCustomTruthTable,
    compileBlueprintToDNA,
    synthesizeTruthTableToDAG,
    autoPlaceAndRoute,
    mobiusANF,
    createRng,
  };

  root.VitaCircuitEngine = VitaCircuitEngine;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = VitaCircuitEngine;
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
