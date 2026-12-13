"""Figures of the notebook and of the report (matplotlib only)."""
from __future__ import annotations

from typing import Optional, Sequence

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

__all__ = ["COLORS", "draw_graph", "SACHS_POS"]

COLORS = dict(blue="#3b6ea8", orange="#d9822b", green="#3a9a5b", red="#c8463d", gray="#8c8c8c",
              purple="#7d5ba6")

# node positions for the 11 Sachs proteins (order of :data:`matryoshka.data.SACHS_VARS`): the Raf–Mek–Erk–Akt chain
# on the right, PKC and PKA in the middle, the plcg–PIP lipid pathway on the left
SACHS_POS = {k: p for k, p in enumerate([(0.0, 1.0), (0.45, 1.05), (-0.95, 0.15), (-1.05, -0.55), (-0.55, -0.05),
                                         (0.95, 0.55), (1.0, -0.25), (0.15, 0.1), (-0.3, 0.75), (0.45, -0.95),
                                         (-0.25, -0.95)])}


def draw_graph(adj: np.ndarray, names: Sequence[str], truth: Optional[np.ndarray] = None, ax=None,
               title: str = "", pos=None, node_color="#eef3fa", undirected: bool = False):
    """Predicted DAG; with ``truth``: green – correct, orange – reversed, red – extra, dashed gray – missed.
    ``undirected`` – a skeleton: pairs without arrows, compared with the skeleton of ``truth``."""
    d = len(names)
    if undirected:
        sk = lambda M: np.triu(((np.asarray(M) > 0.5) | (np.asarray(M).T > 0.5)).astype(int), 1)
        adj = sk(adj)
        truth = None if truth is None else sk(truth)
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    G = nx.DiGraph(); G.add_nodes_from(range(d))
    pos = pos or nx.circular_layout(G)
    est = np.asarray(adj) > 0.5
    groups = {"correct": [], "reversed": [], "extra": [], "missed": []}
    for i, j in np.argwhere(est):
        if truth is None or truth[i, j] > 0.5:
            groups["correct"].append((i, j))
        elif truth[j, i] > 0.5:
            groups["reversed"].append((i, j))
        else:
            groups["extra"].append((i, j))
    if truth is not None:
        for i, j in np.argwhere(np.asarray(truth) > 0.5):
            if not est[i, j] and not est[j, i]:
                groups["missed"].append((i, j))
    style = dict(correct=(COLORS["green"], "solid"), reversed=(COLORS["orange"], "solid"),
                 extra=(COLORS["red"], "solid"), missed=(COLORS["gray"], "dashed"))
    for k, E in groups.items():
        if E:
            c, ls = style[k]
            nx.draw_networkx_edges(G, pos, edgelist=E, ax=ax, edge_color=c, style=ls, width=1.8 if k != "missed" else 1.0,
                                   arrows=True, arrowstyle="-" if undirected else "-|>",
                                   arrowsize=14, node_size=900, connectionstyle="arc3,rad=0.08")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=900, node_color=node_color, edgecolors="#555")
    nx.draw_networkx_labels(G, pos, {k: n for k, n in enumerate(names)}, ax=ax, font_size=7)
    if truth is not None:
        ru = dict(correct="верных", reversed="перевёрнутых", extra="лишних", missed="пропущено")
        lab = ", ".join(f"{ru[k]}: {len(v)}" for k, v in groups.items())
        title = f"{title}\n{lab}" if title else lab
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    return ax
