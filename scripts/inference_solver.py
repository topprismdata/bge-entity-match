#!/usr/bin/env python3
"""
Decoupled Constrained Inference Solver Interface (TopoER Layer 4).

Separates the mathematical entity-identity objective:
    max_X  sum_{i,j} x_{ij} U_{ij} - lambda * Phi(X)
from any single business cardinality assumption (P1-06 / R2-04).

Accepts EITHER:
  - Sparse candidate edge dict: Dict[int, Dict[int, float]]  (O(|E|) memory!)
  - Dense utility matrix: np.ndarray of shape (n_q, n_c)      (legacy / ablation compatibility)

Supported backends:
  - one_to_one  (HungarianSolver): Exact 1:1 bipartite assignment with virtual
                rejection columns (+unmatch_th) restricted to active candidate columns.
  - many_to_one (ManyToOneSolver): O(|E|) N:1 assignment allowing multiple query accounts
                to resolve to the same physical store candidate.
  - threshold   (ThresholdSolver): O(|E|) unconstrained top-1 linkage above threshold.
"""
from typing import Dict, List, Optional, Union

import numpy as np
from scipy.optimize import linear_sum_assignment


def solve_assignment(
    fused_utility: Union[np.ndarray, Dict[int, Dict[int, float]]],
    unique_q_idx: List[int],
    unmatch_th: float,
    mode: str = "one_to_one",
) -> Dict[int, Optional[int]]:
    """
    Solve constrained entity linkage over unique query indices.

    Args:
        fused_utility: Sparse edge dict {qi: {ci: score}} OR dense (n_q, n_c) numpy array.
        unique_q_idx: List of unique query row indices to solve jointly.
        unmatch_th: Minimum utility threshold to link a query to a candidate.
        mode: One of {'one_to_one', 'many_to_one', 'threshold'}.

    Returns:
        Mapping {qi: matched_ci or None}.
    """
    n_uq = len(unique_q_idx)
    if n_uq == 0:
        return {}

    is_sparse = isinstance(fused_utility, dict)

    if mode in ("many_to_one", "threshold"):
        assigned: Dict[int, Optional[int]] = {}
        if is_sparse:
            for qi in unique_q_idx:
                c_scores = fused_utility.get(qi)
                if not c_scores:
                    assigned[qi] = None
                    continue
                best_ci, best_sc = max(c_scores.items(), key=lambda kv: kv[1])
                assigned[qi] = int(best_ci) if float(best_sc) >= unmatch_th else None
        else:
            n_c = fused_utility.shape[1]
            if n_c == 0:
                return {qi: None for qi in unique_q_idx}
            for qi in unique_q_idx:
                row = fused_utility[qi]
                best_ci = int(np.argmax(row))
                assigned[qi] = best_ci if float(row[best_ci]) >= unmatch_th else None
        return assigned

    if mode == "one_to_one":
        assigned = {}
        if is_sparse:
            # R3-03: Exact Connected-Component Decomposition over bipartite graph (Q, C_active, E >= unmatch_th).
            # Because utility is additive and 1:1 constraints are independent across disconnected components,
            # solving each component via Hungarian is mathematically IDENTICAL to global optimum while
            # avoiding O(N^2) dense memory allocation!
            q_adj: Dict[int, List[int]] = {}
            c_adj: Dict[int, List[int]] = {}
            for qi in unique_q_idx:
                valid_cs = [int(ci) for ci, sc in fused_utility.get(qi, {}).items() if sc >= unmatch_th]
                if not valid_cs:
                    assigned[qi] = None
                    continue
                q_adj[qi] = valid_cs
                for ci in valid_cs:
                    c_adj.setdefault(ci, []).append(qi)

            visited_q = set()
            for start_q in q_adj:
                if start_q in visited_q:
                    continue
                # BFS to collect one connected component (comp_q, comp_c)
                comp_q: List[int] = []
                comp_c_set = set()
                queue = [start_q]
                visited_q.add(start_q)
                while queue:
                    curr_q = queue.pop()
                    comp_q.append(curr_q)
                    for ci in q_adj[curr_q]:
                        if ci not in comp_c_set:
                            comp_c_set.add(ci)
                            for nbr_q in c_adj.get(ci, ()):
                                if nbr_q not in visited_q:
                                    visited_q.add(nbr_q)
                                    queue.append(nbr_q)

                # Fast path: single-query component needs no matrix at all!
                if len(comp_q) == 1:
                    qi = comp_q[0]
                    best_ci = max(q_adj[qi], key=lambda ci: fused_utility[qi][ci])
                    assigned[qi] = best_ci
                    continue

                comp_c = sorted(comp_c_set)
                c_to_col = {ci: idx for idx, ci in enumerate(comp_c)}
                nq_k, nc_k = len(comp_q), len(comp_c)
                cost_mat = np.full((nq_k, nc_k + nq_k), -1.0, dtype=np.float64)
                cost_mat[:, nc_k:] = unmatch_th
                for r_i, qi in enumerate(comp_q):
                    for ci, sc in fused_utility.get(qi, {}).items():
                        col = c_to_col.get(int(ci))
                        if col is not None:
                            cost_mat[r_i, col] = float(sc)
                row_ind, col_ind = linear_sum_assignment(-cost_mat)
                for r_i, col_i in zip(row_ind, col_ind):
                    qi = comp_q[r_i]
                    if col_i < nc_k and cost_mat[r_i, col_i] >= unmatch_th:
                        assigned[qi] = comp_c[int(col_i)]
                    else:
                        assigned[qi] = None
            return assigned
        else:
            n_c = fused_utility.shape[1]
            if n_c == 0:
                return {qi: None for qi in unique_q_idx}
            cost_mat = np.full((n_uq, n_c + n_uq), unmatch_th, dtype=np.float64)
            for r_i, qi in enumerate(unique_q_idx):
                cost_mat[r_i, :n_c] = fused_utility[qi]
            row_ind, col_ind = linear_sum_assignment(-cost_mat)
            for r_i, c_i in zip(row_ind, col_ind):
                qi = unique_q_idx[r_i]
                if c_i < n_c and fused_utility[qi, c_i] >= unmatch_th:
                    assigned[qi] = int(c_i)
                else:
                    assigned[qi] = None
            return assigned

    raise ValueError(f"Unsupported constrained inference solver mode: {mode!r}")
