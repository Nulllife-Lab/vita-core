"""Phase 3 (VITA v2):
  1. Automatic Multi-Scale Macro-Micro Graph Abstraction (zero hand-coded hierarchy)
     via fast sparse Louvain-style modularity optimization (works on arbitrary graphs).
  2. Vectorized Sparse Contractive Runtime scaling sub-linearly to 5,000+ nodes & 25,000+ edges
     with Macro-gated Micro wound-triggered active-set propagation (J_id < 0, rho < 1).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


@dataclass
class AutoHierarchyResult:
    n_nodes: int
    n_edges: int
    n_macro: int
    macro_id: np.ndarray            # (N,) int32 community ID per micro node
    macro_adj: sparse.csr_matrix    # (M, M) aggregated weighted macro adjacency
    macro_members: List[np.ndarray] # list of micro node indices per macro cluster
    modularity_q: float
    intra_edge_ratio: float
    discovery_ms: float


def compute_modularity(adj_sym: sparse.csr_matrix, comm: np.ndarray) -> float:
    """Exact Newman-Girvan modularity Q for an undirected weighted CSR adjacency matrix."""
    deg = np.asarray(adj_sym.sum(axis=1)).ravel().astype(np.float64)
    two_m = float(deg.sum())
    if two_m <= 1e-12:
        return 0.0
    # Sum of intra-community edge weights
    coo = adj_sym.tocoo()
    same = comm[coo.row] == comm[coo.col]
    e_in = float(coo.data[same].sum())
    # Sum of squared community degree totals
    n_c = int(comm.max()) + 1
    tot_deg = np.bincount(comm, weights=deg, minlength=n_c)
    q = (e_in / two_m) - float(np.sum((tot_deg / two_m) ** 2))
    return float(q)


def discover_macro_hierarchy(
    n_nodes: int,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_weights: Optional[np.ndarray] = None,
    max_levels: int = 3,
    resolution: float = 1.0,
    seed: int = 42,
) -> AutoHierarchyResult:
    """Zero-hand-coding Multi-Level Louvain Modularity Discovery on any sparse graph.

    Takes ONLY raw graph topology (edge_src, edge_dst, optional weights) — zero folder/module hints!
    Returns Macro-Micro hierarchy + aggregated Macro super-graph + modularity metrics.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    if edge_weights is None:
        w = np.ones(len(edge_src), dtype=np.float64)
    else:
        w = edge_weights.astype(np.float64)

    # Filter self-loops for community modularity and build symmetrized undirected graph
    valid = edge_src != edge_dst
    src = edge_src[valid].astype(np.int32)
    dst = edge_dst[valid].astype(np.int32)
    wv = w[valid]

    A_dir = sparse.csr_matrix((wv, (src, dst)), shape=(n_nodes, n_nodes), dtype=np.float64)
    A_sym = (A_dir + A_dir.T).tocsr()
    A_sym.sum_duplicates()

    # Multi-level Louvain loop
    cur_A = A_sym
    node_to_global = np.arange(n_nodes, dtype=np.int32)

    for level in range(max_levels):
        N_cur = cur_A.shape[0]
        if N_cur <= 2:
            break
        deg = np.asarray(cur_A.sum(axis=1)).ravel()
        two_m = float(deg.sum())
        if two_m <= 1e-12:
            break

        comm = np.arange(N_cur, dtype=np.int32)
        tot_deg = deg.copy()

        indptr = cur_A.indptr
        indices = cur_A.indices
        data = cur_A.data

        improved_any = False
        # Local modularity greedy moves (up to 6 passes per level)
        for _pass in range(6):
            order = rng.permutation(N_cur)
            moves = 0
            for u in order:
                s_idx, e_idx = indptr[u], indptr[u + 1]
                if s_idx == e_idx:
                    continue
                nbrs = indices[s_idx:e_idx]
                wts = data[s_idx:e_idx]
                c_u = int(comm[u])
                k_u = deg[u]

                # Remove u from its current community temporarily (keep self-loop weight in cur_A!)
                tot_deg[c_u] -= k_u

                # Accumulate edge weights to neighboring communities (excluding self-loop u->u from k_in)
                not_self = nbrs != u
                nbr_other = nbrs[not_self]
                wts_other = wts[not_self]
                if len(nbr_other) == 0:
                    tot_deg[c_u] += k_u
                    continue

                nbr_comms = comm[nbr_other]
                cand_c, inv = np.unique(nbr_comms, return_inverse=True)
                k_in = np.bincount(inv, weights=wts_other)

                # Exact Newman-Girvan delta_Q proportional to k_in[c] - resolution * (k_u * tot_deg[c]) / two_m
                scores = k_in - resolution * (k_u * tot_deg[cand_c]) / two_m

                best_pos = int(np.argmax(scores))
                best_c = int(cand_c[best_pos])
                best_score = float(scores[best_pos])

                stay_mask = cand_c == c_u
                stay_score = float(scores[stay_mask][0]) if np.any(stay_mask) else (-resolution * (k_u * tot_deg[c_u]) / two_m)

                if best_c != c_u and best_score > stay_score + 1e-12:
                    comm[u] = best_c
                    tot_deg[best_c] += k_u
                    moves += 1
                    improved_any = True
                else:
                    tot_deg[c_u] += k_u

            if moves <= max(1, int(0.002 * N_cur)):
                break

        if not improved_any:
            break

        # Relabel communities densely 0..M-1
        _, dense_comm = np.unique(comm, return_inverse=True)
        dense_comm = dense_comm.astype(np.int32)
        M_new = int(dense_comm.max()) + 1

        # Compose mapping from original micro nodes to new coarse level
        node_to_global = dense_comm[node_to_global]

        if M_new == N_cur or M_new <= 2:
            break

        # Aggregate graph into super-nodes: KEEP self-loops (diagonal = internal community weight!)
        P = sparse.csr_matrix(
            (np.ones(N_cur, dtype=np.float64), (np.arange(N_cur), dense_comm)),
            shape=(N_cur, M_new),
        )
        cur_A = (P.T @ cur_A @ P).tocsr()
        cur_A.eliminate_zeros()

    # Final dense relabeling sorted by cluster size descending
    uniq, counts = np.unique(node_to_global, return_counts=True)
    order_c = uniq[np.argsort(-counts)]
    remap = np.zeros(int(node_to_global.max()) + 1, dtype=np.int32)
    remap[order_c] = np.arange(len(order_c), dtype=np.int32)
    macro_id = remap[node_to_global]
    n_macro = len(order_c)

    # Build directed aggregated Macro adjacency from original directed edges
    P_final = sparse.csr_matrix(
        (np.ones(n_nodes, dtype=np.float64), (np.arange(n_nodes), macro_id)),
        shape=(n_nodes, n_macro),
    )
    macro_adj = (P_final.T @ A_dir @ P_final).tocsr()
    macro_adj.setdiag(0.0)
    macro_adj.eliminate_zeros()

    macro_members = [np.where(macro_id == c)[0].astype(np.int32) for c in range(n_macro)]
    mod_q = compute_modularity(A_sym, macro_id)
    intra_ratio = float(np.mean(macro_id[src] == macro_id[dst])) if len(src) > 0 else 1.0
    disc_ms = 1000.0 * (time.perf_counter() - t0)

    return AutoHierarchyResult(
        n_nodes=n_nodes,
        n_edges=len(src),
        n_macro=n_macro,
        macro_id=macro_id,
        macro_adj=macro_adj,
        macro_members=macro_members,
        modularity_q=mod_q,
        intra_edge_ratio=intra_ratio,
        discovery_ms=disc_ms,
    )


# ---------------------------------------------------------------------------
# 2. Vectorized Sparse Contractive Graph Runtime (scales to 5,000+ nodes!)
# ---------------------------------------------------------------------------

class VectorizedSparseContractiveGraph:
    """Large-scale contractive living graph engine (J_id = -alpha < 0, rho(gamma * W) < 1).

    Compares:
      - propagate_full_graph(...)         : Flat O(K_ticks * (N + E)) full-graph relaxation
      - propagate_sparse_hierarchical(...): Macro-gated, wound-triggered sparse active-set propagation
    """

    def __init__(
        self,
        n_nodes: int,
        edge_src: np.ndarray,
        edge_dst: np.ndarray,
        edge_weights: Optional[np.ndarray] = None,
        hierarchy: Optional[AutoHierarchyResult] = None,
        alpha: float = 0.65,
        gamma: float = 0.72,
        n_channels: int = 16,
    ):
        self.n_nodes = int(n_nodes)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.n_channels = int(n_channels)

        valid = edge_src != edge_dst
        src = edge_src[valid].astype(np.int32)
        dst = edge_dst[valid].astype(np.int32)
        w = np.ones(len(src), dtype=np.float32) if edge_weights is None else edge_weights[valid].astype(np.float32)

        # Propagation matrix W_in: row i sums incoming weights from j -> i, row-normalized for strict contraction!
        # Since ||W_in||_inf <= 1.0, spectral radius rho(gamma * W_in) <= gamma = 0.72 < 1.0 GUARANTEED!
        in_deg = np.bincount(dst, weights=w, minlength=self.n_nodes).astype(np.float32)
        w_norm = (w / np.maximum(in_deg[dst], 1.0)).astype(np.float32)

        self.W_in = sparse.csr_matrix((w_norm, (dst, src)), shape=(self.n_nodes, self.n_nodes), dtype=np.float32)
        self.W_out = self.W_in.T.tocsr()

        # Compact orthogonal channel mixing matrix for 16-channel VITA state (||M_ch||_2 = 1.0 -> preserves contraction!)
        rng_m = np.random.default_rng(7)
        Q_mat, _ = np.linalg.qr(rng_m.normal(size=(self.n_channels, self.n_channels)).astype(np.float32))
        self.M_ch = (0.85 * np.eye(self.n_channels, dtype=np.float32) + 0.15 * Q_mat).astype(np.float32)
        # Normalize spectral norm <= 1.0
        sv_max = float(np.linalg.norm(self.M_ch, 2))
        if sv_max > 1.0:
            self.M_ch /= sv_max

        self.hierarchy = hierarchy
        if hierarchy is not None:
            self.macro_out = (hierarchy.macro_adj + hierarchy.macro_adj.T).tocsr()

    def propagate_full_graph(
        self,
        shock_nodes: np.ndarray,
        shock_mag: float = 1.0,
        n_ticks: int = 14,
    ) -> Dict[str, object]:
        """Flat full-graph 16-channel contractive relaxation touching all N nodes at every tick."""
        t0 = time.perf_counter()
        C = self.n_channels
        s = np.zeros((self.n_nodes, C), dtype=np.float32)
        s[shock_nodes, 0] = float(shock_mag)
        H = np.zeros((self.n_nodes, C), dtype=np.float32)
        a = self.alpha
        g = self.gamma

        for _ in range(n_ticks):
            msg = self.W_in.dot(H)
            mixed = msg @ self.M_ch
            target = np.clip(s + g * mixed, -1.5, 1.5)
            H = (1.0 - a) * H + a * target

        elapsed_ms = 1000.0 * (time.perf_counter() - t0)
        h_mag = np.linalg.norm(H, axis=-1)
        return {
            "h": h_mag,
            "H": H,
            "node_updates": int(n_ticks * self.n_nodes),
            "elapsed_ms": elapsed_ms,
        }

    def propagate_sparse_hierarchical(
        self,
        shock_nodes: np.ndarray,
        shock_mag: float = 1.0,
        n_ticks: int = 14,
        active_eps: float = 4e-4,
    ) -> Dict[str, object]:
        """Vectorized Wound-Triggered Sparse Active-Set 16-Channel Contractive Runtime.

        Exact mathematical equivalence to full-graph 16-channel contractive dynamics up to
        `active_eps`, using incremental vectorized CSR slice pushes on ONLY active wounded nodes!
        """
        t0 = time.perf_counter()
        C = self.n_channels
        a = self.alpha
        g = self.gamma

        s = np.zeros((self.n_nodes, C), dtype=np.float32)
        s[shock_nodes, 0] = float(shock_mag)

        H = np.zeros((self.n_nodes, C), dtype=np.float32)
        msg_buf = np.zeros((self.n_nodes, C), dtype=np.float32)

        active = np.unique(shock_nodes.astype(np.int32))
        total_updates = 0
        wounded_macros = set()

        indptr = self.W_out.indptr
        indices = self.W_out.indices
        data = self.W_out.data

        for _ in range(n_ticks):
            if len(active) == 0:
                break
            total_updates += int(len(active))

            # Update ONLY active nodes' 16-channel contractive state
            old_H = H[active]
            mixed = msg_buf[active] @ self.M_ch
            target = np.clip(s[active] + g * mixed, -1.5, 1.5)
            new_H = (1.0 - a) * old_H + a * target
            dH = new_H - old_H
            H[active] = new_H

            # Emit ONLY from nodes with meaningful state delta
            delta_norm = np.max(np.abs(dH), axis=-1)
            changed = delta_norm > active_eps
            if not np.any(changed):
                break

            emitters = active[changed]
            emit_dH = dH[changed]

            if self.hierarchy is not None:
                wounded_macros.update(self.hierarchy.macro_id[emitters].tolist())

            # Fast vectorized outgoing CSR push for ONLY emitters
            starts = indptr[emitters]
            ends = indptr[emitters + 1]
            counts = ends - starts
            tot_e = int(counts.sum())
            if tot_e == 0:
                active = emitters
                continue

            # Gather flat destination indices & weights without Python per-edge loops
            out_nbrs_list = [indices[st:en] for st, en in zip(starts, ends) if st < en]
            out_nbrs = np.concatenate(out_nbrs_list)
            out_wts = np.concatenate([data[st:en] for st, en in zip(starts, ends) if st < en])
            rep_emit = np.repeat(np.arange(len(emitters), dtype=np.int32), counts)
            contrib = emit_dH[rep_emit] * out_wts[:, None]
            np.add.at(msg_buf, out_nbrs, contrib)

            active = np.unique(np.concatenate([emitters, out_nbrs]))

        elapsed_ms = 1000.0 * (time.perf_counter() - t0)
        h_mag = np.linalg.norm(H, axis=-1)
        return {
            "h": h_mag,
            "H": H,
            "node_updates": int(total_updates),
            "elapsed_ms": elapsed_ms,
            "n_wounded_macros": len(wounded_macros),
        }


# ---------------------------------------------------------------------------
# 3. Synthetic Modular Monorepo / Digital-Twin Graph Generator (up to 5,000+ nodes)
# ---------------------------------------------------------------------------

def generate_modular_monorepo_graph(
    n_nodes: int,
    n_modules: int,
    avg_intra_deg: float = 5.0,
    avg_inter_deg: float = 0.65,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Generate a realistic modular directed dependency graph with latent service boundaries.

    At N=5,000, n_modules=50 -> ~28,000+ directed edges with dense intra-module dependencies
    and realistic sparse cross-module API calls.
    """
    rng = np.random.default_rng(seed)
    true_mod = np.arange(n_nodes, dtype=np.int32) * n_modules // n_nodes

    src_parts = []
    dst_parts = []

    for m in range(n_modules):
        members = np.where(true_mod == m)[0]
        sz = len(members)
        if sz <= 1:
            continue
        # Ensure connected intra-module backbone + preferential/random intra-module edges
        n_intra = int(sz * avg_intra_deg)
        u_in = rng.integers(0, sz, size=n_intra)
        v_in = rng.integers(0, sz, size=n_intra)
        keep = u_in != v_in
        src_parts.append(members[u_in[keep]])
        dst_parts.append(members[v_in[keep]])

        # Ring backbone inside module so no isolated sub-fragments
        src_parts.append(members)
        dst_parts.append(np.roll(members, -1))

    # Sparse cross-module API dependency edges (mostly between adjacent/related services)
    n_inter = int(n_nodes * avg_inter_deg)
    u_out = rng.integers(0, n_nodes, size=n_inter)
    # Connect to another module (biased toward neighboring service IDs to mimic layered architecture)
    mod_shift = rng.choice([-2, -1, 1, 2, 3], size=n_inter)
    target_mod = (true_mod[u_out] + mod_shift) % n_modules
    # Pick random node inside target_mod
    mod_size = max(n_nodes // n_modules, 1)
    v_out = np.clip(target_mod * mod_size + rng.integers(0, mod_size, size=n_inter), 0, n_nodes - 1)
    keep_out = u_out != v_out
    src_parts.append(u_out[keep_out].astype(np.int32))
    dst_parts.append(v_out[keep_out].astype(np.int32))

    edge_src = np.concatenate(src_parts).astype(np.int32)
    edge_dst = np.concatenate(dst_parts).astype(np.int32)
    # Deduplicate edges
    keys = edge_src.astype(np.int64) * n_nodes + edge_dst.astype(np.int64)
    _, uniq_idx = np.unique(keys, return_index=True)
    edge_src = edge_src[uniq_idx]
    edge_dst = edge_dst[uniq_idx]

    return {
        "n_nodes": n_nodes,
        "n_modules": n_modules,
        "true_mod": true_mod,
        "edge_src": edge_src,
        "edge_dst": edge_dst,
    }
