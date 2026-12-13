"""Phase 3 – Prediction: the most probable DAG given the pair posteriors of the E-step (ILP).

Variables ``x_ij ∈ {0, 1}`` – edge ``i → j``.  With ``P(i → j) = Pz_ij · Po_ij`` and ``P(no edge) = 1 − Pz_ij``
the log-likelihood (up to a constant) is

    max  Σ_{i≠j} x_ij [log(Pz_ij Po_ij) − log(1 − Pz_ij)]

subject to

    x_ij + x_ji ≤ 1                       one direction per pair
    Σ_{(i→j) ∈ C} x_ij ≤ |C| − 1          for every directed cycle C (added lazily)

Solved with ``scipy.optimize.milp`` (HiGHS); cycle constraints are generated for the cycles of the current
solution until there are none.  The solver is fixed – nothing here is trained.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

__all__ = ["ilp_dag"]


def ilp_dag(Pz: np.ndarray, Po: np.ndarray, eps: float = 1e-4, max_rounds: int = 500) -> np.ndarray:
    """Binary DAG ``adj`` (row – parent) maximising the likelihood above."""
    Pz = np.clip(np.asarray(Pz, float), eps, 1 - eps)
    Po = np.clip(np.asarray(Po, float), eps, 1 - eps)
    d = len(Pz)
    gain = np.log(Pz * Po) - np.log(1 - Pz)                       # gain of x_ij = 1
    E = [(i, j) for i in range(d) for j in range(d) if i != j and gain[i, j] > 0]
    adj = np.zeros((d, d), int)
    if not E:
        return adj
    col = {e: k for k, e in enumerate(E)}
    c = -np.array([gain[i, j] for i, j in E])                      # milp minimises
    rows, lo, hi = [], [], []

    def add(coef: dict, l: float, h: float):
        rows.append(coef); lo.append(l); hi.append(h)

    for (i, j) in E:
        if (j, i) in col and i < j:
            add({col[(i, j)]: 1, col[(j, i)]: 1}, -np.inf, 1)
    seen = set()
    for _ in range(max_rounds):
        cons = []
        if rows:
            M = lil_matrix((len(rows), len(E)))
            for k, coef in enumerate(rows):
                for v, a in coef.items():
                    M[k, v] = a
            cons = [LinearConstraint(M.tocsr(), np.array(lo), np.array(hi))]
        res = milp(c, constraints=cons, integrality=np.ones(len(E)), bounds=Bounds(0, 1))
        if res.x is None:
            raise RuntimeError(f"ILP failed: {res.message}")
        on = [E[k] for k in range(len(E)) if res.x[k] > 0.5]
        D = nx.DiGraph(on)
        cycles = []
        for C in nx.strongly_connected_components(D):
            if len(C) > 1:
                cycles += list(nx.simple_cycles(D.subgraph(C), length_bound=d))
        if not cycles:
            for i, j in on:
                adj[i, j] = 1
            return adj
        for cyc in cycles:
            edges = [(cyc[t], cyc[(t + 1) % len(cyc)]) for t in range(len(cyc))]
            key = frozenset(edges)
            if key not in seen:
                seen.add(key)
                add({col[e]: 1 for e in edges}, -np.inf, len(edges) - 1)
    raise RuntimeError("ILP: cycle cuts did not converge")
