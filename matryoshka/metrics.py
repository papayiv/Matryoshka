"""Quality of a predicted graph and the baselines (PC, GES, NOTEARS, random DAG).

All graphs are ``adj`` matrices, row – parent.

Baselines (observational data, as the proposed method):

* ``pc``     – PC algorithm, Fisher-z test (Spirtes et al., 2000; causal-learn); CPDAG – undirected
               edges are counted in the skeleton and as half-correct in the directed metrics
               (:func:`cpdag_to_adj` gives both directions, see :func:`metrics`);
* ``ges``    – GES with BIC (Chickering, 2002; causal-learn), CPDAG as above;
* ``notears``– linear NOTEARS (Zheng et al., 2018), own compact implementation (L-BFGS-B on the
               augmented Lagrangian), threshold 0.3;
* ``random`` – random DAG with the true number of edges (mean over random draws).
"""
from __future__ import annotations

from typing import Dict

import numpy as np

__all__ = ["metrics", "run_pc", "run_ges", "run_notears", "random_dag_metrics", "cpdag_to_adj"]


def metrics(est: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    """SHD, precision / recall / F1 of directed edges, skeleton F1, number of edges.

    ``est`` may contain both ``i → j`` and ``j → i`` (an undirected CPDAG edge): it is counted
    as one skeleton edge; in the directed metrics it contributes ½ true positive if one direction is true.
    SHD: missing + extra + reversed skeleton edges; an undirected edge of a true one costs 0.5 (no
    orientation claimed).
    """
    est = (np.asarray(est) > 0.5).astype(int)
    truth = (np.asarray(truth) > 0.5).astype(int)
    np.fill_diagonal(est, 0)
    d = len(truth)
    tp = fp = 0.0
    shd = 0.0
    sk_e = sk_t = sk_tp = 0
    for i in range(d):
        for j in range(i + 1, d):
            e_ij, e_ji = est[i, j], est[j, i]
            t_ij, t_ji = truth[i, j], truth[j, i]
            se, st = e_ij or e_ji, t_ij or t_ji
            sk_e += se; sk_t += st; sk_tp += se and st
            if se and not st:
                shd += 1
                fp += 1
            elif st and not se:
                shd += 1
            elif se and st:
                if e_ij and e_ji:                           # undirected
                    shd += 0.5
                    tp += 0.5; fp += 0.5
                elif (e_ij and t_ij) or (e_ji and t_ji):
                    tp += 1
                else:
                    shd += 1
                    fp += 1
    n_est = tp + fp
    n_true = truth.sum()
    prec = tp / n_est if n_est else 0.0
    rec = tp / n_true if n_true else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    sp = sk_tp / sk_e if sk_e else 0.0
    sr = sk_tp / sk_t if sk_t else 1.0
    return dict(shd=shd, precision=prec, recall=rec, f1=f1,
                skeleton_f1=2 * sp * sr / (sp + sr) if sp + sr else 0.0, n_edges=int(sk_e))


def cpdag_to_adj(G: np.ndarray) -> np.ndarray:
    """causal-learn ``GeneralGraph.graph``: ``G[j, i] = 1, G[i, j] = −1`` ⇔ ``i → j``; ``−1, −1`` – undirected."""
    d = len(G)
    adj = np.zeros((d, d), int)
    for i in range(d):
        for j in range(d):
            if i == j:
                continue
            if G[j, i] == 1 and G[i, j] == -1:
                adj[i, j] = 1
            elif G[i, j] == -1 and G[j, i] == -1:
                adj[i, j] = adj[j, i] = 1
    return adj


def run_pc(X: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    from causallearn.search.ConstraintBased.PC import pc
    cg = pc(X, alpha, "fisherz", show_progress=False)
    return cpdag_to_adj(cg.G.graph)


def run_ges(X: np.ndarray) -> np.ndarray:
    from causallearn.search.ScoreBased.GES import ges
    rec = ges(X, score_func="local_score_BIC")
    return cpdag_to_adj(rec["G"].graph)


def run_notears(X: np.ndarray, lam: float = 0.05, thr: float = 0.3, max_iter: int = 50,
                h_tol: float = 1e-8, rho_max: float = 1e16) -> np.ndarray:
    """Linear NOTEARS, least squares + L1 (Zheng et al., 2018, Algorithm 1)."""
    import scipy.linalg as sla
    import scipy.optimize as sopt

    X = X - X.mean(0)
    n, d = X.shape

    def _adj(w):
        return (w[:d * d] - w[d * d:]).reshape(d, d)

    def _func(w, rho, alpha):
        W = _adj(w)
        R = X - X @ W
        loss = 0.5 / n * (R ** 2).sum()
        g_loss = -1.0 / n * X.T @ R
        E = sla.expm(W * W)
        h = np.trace(E) - d
        g_h = E.T * W * 2
        obj = loss + 0.5 * rho * h * h + alpha * h + lam * w.sum()
        g = g_loss + (rho * h + alpha) * g_h
        return obj, np.concatenate([g + lam, -g + lam]).ravel()

    w, rho, alpha, h = np.zeros(2 * d * d), 1.0, 0.0, np.inf
    bnds = [(0, 0) if i == j else (0, None) for _ in range(2) for i in range(d) for j in range(d)]
    for _ in range(max_iter):
        while rho < rho_max:
            sol = sopt.minimize(_func, w, args=(rho, alpha), method="L-BFGS-B", jac=True, bounds=bnds)
            w_new = sol.x
            h_new = np.trace(sla.expm(_adj(w_new) ** 2)) - d
            if h_new > 0.25 * h:
                rho *= 10
            else:
                break
        w, h = w_new, h_new
        alpha += rho * h
        if h <= h_tol or rho >= rho_max:
            break
    W = _adj(w)
    return (np.abs(W) > thr).astype(int)


def random_dag_metrics(truth: np.ndarray, n_rep: int = 200, seed: int = 0) -> Dict[str, float]:
    """Mean metrics of a random DAG (random order, random edges, as many as in the truth)."""
    rng = np.random.default_rng(seed)
    d = len(truth)
    m = int((truth > 0.5).sum())
    out = []
    for _ in range(n_rep):
        order = rng.permutation(d)
        pairs = [(order[a], order[b]) for a in range(d) for b in range(a + 1, d)]
        pick = rng.choice(len(pairs), min(m, len(pairs)), replace=False)
        adj = np.zeros((d, d), int)
        for k in pick:
            adj[pairs[k]] = 1
        out.append(metrics(adj, truth))
    return {k: float(np.mean([o[k] for o in out])) for k in out[0]}
