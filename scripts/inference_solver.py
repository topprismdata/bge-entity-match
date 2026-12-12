#!/usr/bin/env python3
"""
Decoupled Constrained Inference Solver Interface (TopoER Layer 4).

Separates the mathematical entity-identity objective:
    max_X  sum_{i,j} x_{ij} U_{ij} - lambda * Phi(X)
from any single business cardinality assumption (P1-06).

Supported backends:
  - one_to_one  (HungarianSolver): Exact 1:1 bipartite assignment with virtual
                rejection columns (+unmatch_th). Best for canonical 1:1 store master alignment.
  - many_to_one (ManyToOneSolver): Allows multiple query accounts (N) to resolve to
                the same physical store candidate (1), e.g., multiple distributor/SFA codes
                sharing one physical outlet.
  - threshold   (ThresholdSolver): Independent top-1 acceptance above threshold without
                mutual-exclusion constraints (equivalent to many_to_one with optional top-k).
"""
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment


def solve_assignment(
    fused_mat: np.ndarray,
    unique_q_idx: List[int],
    unmatch_th: float,
    mode: str = "one_to_one",
) -> Dict[int, Optional[int]]:
    """
    Solve constrained entity linkage over unique query indices.

    Args:
        fused_mat: (n_q, n_c) utility matrix U_{ij} (unscored pairs < 0).
        unique_q_idx: List of unique query row indices to solve jointly.
        unmatch_th: Minimum utility threshold to link a query to a candidate.
        mode: One of {'one_to_one', 'many_to_one', 'threshold'}.

    Returns:
        Mapping {qi: matched_ci or None}.
    """
    n_c = fused_mat.shape[1]
    n_uq = len(unique_q_idx)
    assigned: Dict[int, Optional[int]] = {}

    if n_uq == 0 or n_c == 0:
        return {qi: None for qi in unique_q_idx}

    if mode == "one_to_one":
        # Positive +unmatch_th in virtual rejection columns ensures linear_sum_assignment(-cost_mat)
        # prefers any candidate with U_{ij} > unmatch_th and prefers rejection over U_{ij} < unmatch_th.
        cost_mat = np.full((n_uq, n_c + n_uq), unmatch_th, dtype=np.float64)
        for r_i, qi in enumerate(unique_q_idx):
            cost_mat[r_i, :n_c] = fused_mat[qi]
        row_ind, col_ind = linear_sum_assignment(-cost_mat)
        for r_i, c_i in zip(row_ind, col_ind):
            qi = unique_q_idx[r_i]
            if c_i < n_c and fused_mat[qi, c_i] >= unmatch_th:
                assigned[qi] = int(c_i)
            else:
                assigned[qi] = None
        return assigned

    if mode in ("many_to_one", "threshold"):
        # N:1 or unconstrained top-1: each query links to its highest-utility physical store >= unmatch_th
        for qi in unique_q_idx:
            row = fused_mat[qi]
            best_ci = int(np.argmax(row))
            if float(row[best_ci]) >= unmatch_th:
                assigned[qi] = best_ci
            else:
                assigned[qi] = None
        return assigned

    raise ValueError(f"Unsupported constrained inference solver mode: {mode!r}")
