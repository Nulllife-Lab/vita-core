"""Wolfram W1.5: End-to-End Truth-Table -> Self-Healing Local Cellular Automaton Compiler.

Closes the remaining gap from W1 by eliminating ALL manual circuit layout and wiring:
  Arbitrary Boolean Spec / Truth Table (k inputs -> m outputs)
    --[1. Exact ANF / Kernel-Factored Logic Synthesis + Global CSE]-->  Compact Gate DAG
    --[2. Guaranteed Collision-Free Manhattan Channel Place & Route]--> 2D Local Blueprint
    --[3. Closed-Form Neural Fourier Ridge DNA Compilation (0 SGD)]-->  Strictly Local 3x3 CA

Every synthesized circuit:
  - Uses ZERO manual gate placement or wiring.
  - Grows from a SINGLE seed cell with NO global coordinates and NO global clock.
  - Achieves 100.0% truth-table accuracy across all 2^k input rows.
  - Autonomously detects live wire/gate cuts via local wound spikes and regrows to 100.0%.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from src.foundations.wolfram_inverse_ruliology import (
    CELL_AND,
    CELL_INPUT_A,
    CELL_INPUT_B,
    CELL_INPUT_C,
    CELL_INPUT_D,
    CELL_NOT,
    CELL_OR,
    CELL_OUT_0,
    CELL_OUT_1,
    CELL_OUT_2,
    CELL_XOR,
    CircuitBlueprint,
    CircuitBuilder,
    LogicCircuitDNA,
    compile_circuit_to_dna,
)

INPUT_CELL_TYPES = [CELL_INPUT_A, CELL_INPUT_B, CELL_INPUT_C, CELL_INPUT_D]
OUTPUT_CELL_TYPES = [CELL_OUT_0, CELL_OUT_1, CELL_OUT_2]


# ---------------------------------------------------------------------------
# Stage 1: Exact Boolean Synthesis (ANF Mobius Transform + Kernel Factoring + CSE)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GateNode:
    """A single node in the synthesized 2-input boolean DAG."""

    node_id: int
    op: str  # 'INPUT', 'NOT', 'AND', 'XOR', 'OR'
    inputs: tuple[int, ...]
    label: str = ""


@dataclass
class SynthesizedDAG:
    name: str
    n_inputs: int
    n_outputs: int
    nodes: list[GateNode]
    output_node_ids: list[int]
    synth_time_ms: float

    @property
    def n_gates(self) -> int:
        return sum(1 for n in self.nodes if n.op != "INPUT")

    def evaluate(self, bits: tuple[int, ...]) -> list[int]:
        vals: dict[int, int] = {}
        for n in self.nodes:
            if n.op == "INPUT":
                vals[n.node_id] = int(bits[n.inputs[0]])
            elif n.op == "NOT":
                vals[n.node_id] = 1 - vals[n.inputs[0]]
            elif n.op == "AND":
                vals[n.node_id] = vals[n.inputs[0]] & vals[n.inputs[1]]
            elif n.op == "XOR":
                vals[n.node_id] = vals[n.inputs[0]] ^ vals[n.inputs[1]]
            elif n.op == "OR":
                vals[n.node_id] = vals[n.inputs[0]] | vals[n.inputs[1]]
            else:
                raise ValueError(f"Unknown op: {n.op}")
        return [vals[oid] for oid in self.output_node_ids]


def _mobius_anf(truth_vec: np.ndarray, n_inputs: int) -> set[frozenset[int]]:
    """Compute the exact Algebraic Normal Form (Reed-Muller / GF(2) Mobius transform).

    truth_vec[idx] is the output bit for input bits where bit (n_inputs - 1 - b)
    is input x_b. Returns the set of monomials (each a frozenset of variable indices)
    whose XOR equals the boolean function identically on all 2^n_inputs rows.
    """
    n = 1 << n_inputs
    # Map standard big-endian truth table order to mask order where bit b = x_b
    a = np.zeros(n, dtype=np.int32)
    for idx in range(n):
        mask = 0
        for b in range(n_inputs):
            if (idx >> (n_inputs - 1 - b)) & 1:
                mask |= 1 << b
        a[mask] = int(truth_vec[idx]) & 1

    # Fast Zeta/Mobius transform over GF(2)
    for b in range(n_inputs):
        step = 1 << b
        for m in range(n):
            if m & step:
                a[m] ^= a[m ^ step]

    monomials: set[frozenset[int]] = set()
    for m in range(n):
        if a[m] & 1:
            vars_in_m = frozenset(b for b in range(n_inputs) if (m >> b) & 1)
            monomials.add(vars_in_m)
    return monomials


class _CSEBuilder:
    """Builds a deduplicated, structurally hashed 2-input gate DAG."""

    def __init__(self, n_inputs: int):
        self.n_inputs = n_inputs
        self.nodes: list[GateNode] = []
        self._table: dict[tuple, int] = {}
        for i in range(n_inputs):
            self.nodes.append(GateNode(node_id=i, op="INPUT", inputs=(i,), label=f"x{i}"))

    def add_gate(self, op: str, inputs: tuple[int, ...]) -> int:
        if op in ("AND", "XOR", "OR"):
            a, b = inputs
            if a == b:
                if op in ("AND", "OR"):
                    return a
            inputs = (min(a, b), max(a, b))
        key = (op, inputs)
        if key in self._table:
            return self._table[key]
        nid = len(self.nodes)
        self.nodes.append(GateNode(node_id=nid, op=op, inputs=inputs, label=f"{op}_{nid}"))
        self._table[key] = nid
        return nid

    def build_and_chain(self, node_ids: list[int]) -> int:
        cur = node_ids[0]
        for nxt in node_ids[1:]:
            cur = self.add_gate("AND", (cur, nxt))
        return cur

    def build_xor_chain(self, node_ids: list[int]) -> int:
        cur = node_ids[0]
        for nxt in node_ids[1:]:
            cur = self.add_gate("XOR", (cur, nxt))
        return cur

    def synthesize_anf(self, monomials: set[frozenset[int]]) -> int:
        """Recursively factor an ANF polynomial by highest-frequency literal + CSE.

        Automatically discovers compact factored forms (e.g., MUX = a ^ (s & (a ^ b)),
        Full-Adder Carry = (a & b) ^ (c & (a ^ b)), Parity = a ^ b ^ c ^ d).
        """
        if not monomials:
            # Constant 0: x0 AND NOT(x0)
            nx0 = self.add_gate("NOT", (0,))
            return self.add_gate("AND", (0, nx0))

        has_const_one = frozenset() in monomials
        non_const = set(monomials - {frozenset()})
        if not non_const:
            # Constant 1: x0 OR NOT(x0)
            nx0 = self.add_gate("NOT", (0,))
            return self.add_gate("OR", (0, nx0))

        # Check if factoring out the most frequent variable reduces gate count
        var_counts: dict[int, int] = {}
        for m in non_const:
            for v in m:
                var_counts[v] = var_counts.get(v, 0) + 1
        best_v = max(var_counts, key=lambda v: (var_counts[v], -v))

        # Factor if best_v appears in >= 2 terms (or if multi-literal terms share it)
        with_v = {m - {best_v} for m in non_const if best_v in m}
        without_v = {m for m in non_const if best_v not in m}

        if len(with_v) >= 2 and any(len(m) >= 1 for m in with_v):
            sub_node = self.synthesize_anf(with_v)
            term_v = self.add_gate("AND", (best_v, sub_node))
            if without_v:
                rem_node = self.synthesize_anf(without_v)
                body = self.add_gate("XOR", (term_v, rem_node))
            else:
                body = term_v
        else:
            # Directly synthesize sorted monomials and XOR them
            term_nodes: list[int] = []
            for m in sorted(non_const, key=lambda s: (len(s), sorted(s))):
                vars_sorted = sorted(m)
                term_nodes.append(self.build_and_chain(vars_sorted))
            body = self.build_xor_chain(term_nodes)

        if has_const_one:
            return self.add_gate("NOT", (body,))
        return body


def synthesize_truth_table_to_dag(
    name: str,
    n_inputs: int,
    n_outputs: int,
    truth_fn: Callable[..., list[int] | tuple[int, ...]],
) -> SynthesizedDAG:
    """Synthesize ANY k-input, m-output boolean function into a verified compact gate DAG."""
    if not (1 <= n_inputs <= 4):
        raise ValueError(f"Expected 1..4 inputs, got {n_inputs}")
    if not (1 <= n_outputs <= 3):
        raise ValueError(f"Expected 1..3 outputs, got {n_outputs}")

    t0 = time.perf_counter()
    n_rows = 1 << n_inputs
    table = np.zeros((n_rows, n_outputs), dtype=np.int32)
    for idx in range(n_rows):
        bits = tuple((idx >> (n_inputs - 1 - b)) & 1 for b in range(n_inputs))
        out = truth_fn(*bits)
        for oi in range(n_outputs):
            table[idx, oi] = int(out[oi]) & 1

    cse = _CSEBuilder(n_inputs)
    out_ids: list[int] = []
    for oi in range(n_outputs):
        monos = _mobius_anf(table[:, oi], n_inputs)
        out_ids.append(cse.synthesize_anf(monos))

    dag = SynthesizedDAG(
        name=name,
        n_inputs=n_inputs,
        n_outputs=n_outputs,
        nodes=cse.nodes,
        output_node_ids=out_ids,
        synth_time_ms=(time.perf_counter() - t0) * 1000.0,
    )

    # Strict self-check: verify 100% truth-table equivalence before place-and-route
    for idx in range(n_rows):
        bits = tuple((idx >> (n_inputs - 1 - b)) & 1 for b in range(n_inputs))
        got = dag.evaluate(bits)
        exp = [int(table[idx, oi]) for oi in range(n_outputs)]
        if got != exp:
            raise RuntimeError(f"Synthesis verification failed on {bits}: got {got}, expected {exp}")
    return dag


# ---------------------------------------------------------------------------
# Stage 2: Guaranteed Collision-Free Automatic 2D Place-and-Route
# ---------------------------------------------------------------------------
def auto_place_and_route(dag: SynthesizedDAG) -> CircuitBlueprint:
    """Place & route ANY synthesized boolean DAG onto a strictly local 2D CA grid.

    Uses a provably collision-free Manhattan channel-bus topology:
      - Every node i in topological order owns a dedicated horizontal bus row y_i.
      - Every gate g owns disjoint vertical tap columns (x_g - 1, x_g) strictly
        to the right of all earlier gates and strictly above all later gates.
      - Orthogonal bus/drop crossings automatically become insulated CROSSOVER cells.
      - Every output pin owns its own row at the bottom and column at the right.
    """
    op_to_cell = {
        "NOT": CELL_NOT,
        "AND": CELL_AND,
        "XOR": CELL_XOR,
        "OR": CELL_OR,
    }

    n_nodes = len(dag.nodes)
    gates = [n for n in dag.nodes if n.op != "INPUT"]
    n_gates = len(gates)

    # Assign unique row y_pos[node_id] and column x_pos[node_id]
    y_pos: dict[int, int] = {}
    x_pos: dict[int, int] = {}
    gate_col_offset: dict[int, int] = {}  # maps gate node_id -> x_g

    next_x = 3
    for idx, node in enumerate(dag.nodes):
        y_pos[node.node_id] = 1 + idx
        if node.op == "INPUT":
            x_pos[node.node_id] = 1
        elif node.op == "NOT":
            # 1-input gate only needs 1 vertical tap column (x_g)
            x_pos[node.node_id] = next_x
            gate_col_offset[node.node_id] = next_x
            next_x += 2
        else:
            # 2-input gate owns disjoint columns (x_g - 1) and x_g
            x_g = next_x + 1
            x_pos[node.node_id] = x_g
            gate_col_offset[node.node_id] = x_g
            next_x = x_g + 2

    # Output pins: each gets its own row below all gates and its own tap column!
    out_y: list[int] = []
    out_x: list[int] = []
    for oi in range(dag.n_outputs):
        out_y.append(1 + n_nodes + oi)
        out_x.append(next_x)
        next_x += 1

    H = 1 + n_nodes + dag.n_outputs + 1
    W = next_x + 1
    builder = CircuitBuilder(
        height=H,
        width=W,
        name=dag.name,
        n_inputs=dag.n_inputs,
        n_outputs=dag.n_outputs,
        description=f"Auto-synthesized ({n_gates} gates, {H}x{W} grid, 0 manual wiring)",
    )

    # Compute the rightmost tap column needed on each node's horizontal bus
    max_tap_x: dict[int, int] = {n.node_id: x_pos[n.node_id] for n in dag.nodes}
    for g in gates:
        xg = x_pos[g.node_id]
        if len(g.inputs) == 1:
            u = g.inputs[0]
            max_tap_x[u] = max(max_tap_x[u], xg)
        else:
            u, v = g.inputs
            # u drops at xg (into N), v drops at xg - 1 (turns E into W)
            max_tap_x[u] = max(max_tap_x[u], xg)
            max_tap_x[v] = max(max_tap_x[v], xg - 1)
    for oi, drv in enumerate(dag.output_node_ids):
        max_tap_x[drv] = max(max_tap_x[drv], out_x[oi])

    # 1. Place all input pins, logic gates, and output pins
    for node in dag.nodes:
        y, x = y_pos[node.node_id], x_pos[node.node_id]
        if node.op == "INPUT":
            builder.place(y, x, INPUT_CELL_TYPES[node.inputs[0]])
        else:
            builder.place(y, x, op_to_cell[node.op])
    for oi in range(dag.n_outputs):
        builder.place(out_y[oi], out_x[oi], OUTPUT_CELL_TYPES[oi])

    # 2. Lay all horizontal source buses FIRST (row y_i, strictly eastward)
    for node in dag.nodes:
        y = y_pos[node.node_id]
        x0 = x_pos[node.node_id]
        x1 = max_tap_x[node.node_id]
        if x1 > x0:
            builder.wire([(y, x0), (y, x1)], allow_crossover=True)

    # 3. Lay all vertical fan-in drops (guaranteed disjoint columns, strictly southward!)
    for g in gates:
        yg, xg = y_pos[g.node_id], x_pos[g.node_id]
        if len(g.inputs) == 1:
            u = g.inputs[0]
            builder.wire([(y_pos[u], xg), (yg, xg)], allow_crossover=True)
        else:
            u, v = g.inputs
            builder.wire([(y_pos[u], xg), (yg, xg)], allow_crossover=True)
            builder.wire([(y_pos[v], xg - 1), (yg, xg - 1), (yg, xg)], allow_crossover=True)

    # 4. Lay output drops
    for oi, drv in enumerate(dag.output_node_ids):
        builder.wire([(y_pos[drv], out_x[oi]), (out_y[oi], out_x[oi])], allow_crossover=True)

    return builder.build()


@dataclass
class EndToEndCompiledCircuit:
    dag: SynthesizedDAG
    blueprint: CircuitBlueprint
    dna: LogicCircuitDNA
    total_compile_ms: float


def compile_truth_table_to_ca(
    name: str,
    n_inputs: int,
    n_outputs: int,
    truth_fn: Callable[..., list[int] | tuple[int, ...]],
    dna_type: str = "neural_fourier",
) -> EndToEndCompiledCircuit:
    """One-call end-to-end compiler: Boolean Function -> Self-Healing Local 3x3 CA DNA."""
    t0 = time.perf_counter()
    dag = synthesize_truth_table_to_dag(name, n_inputs, n_outputs, truth_fn)
    bp = auto_place_and_route(dag)
    dna = compile_circuit_to_dna(bp, dna_type=dna_type)  # type: ignore[arg-type]
    total_ms = (time.perf_counter() - t0) * 1000.0
    return EndToEndCompiledCircuit(dag=dag, blueprint=bp, dna=dna, total_compile_ms=total_ms)
