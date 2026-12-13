"""The matryoshka: an unsupervised EM over the causal graph whose E- and M-steps contain EMs.

Nothing is trained on a collection: every quantity is estimated from the dataset itself.

Model of one observational dataset::

    X_j = f_j(X_pa(j)) + E_j,     E_j ~ Σ_k π_jk N(μ_jk, σ_jk²)          (additive non-Gaussian noise)

The exogenous variable of node ``j`` is ``U_j = (C_j, ε_j)`` – the mixture component and the standardized noise
– so ``p(x_j | x_pa) = Σ_k π_jk N(x_j − f_j(x_pa); μ_jk, σ_jk²)``.  ``f_j`` – ridge regression on linear terms and
random Fourier features of the parents.

One objective (penalised log-likelihood, BIC with the **exact** effective degrees of freedom of the ridge fit):

    S(G, θ) = Σ_j [ Σ_t log p(x_tj | x_t,pa(j); θ_j) − ½ (df_j(pa) + 3K − 1) log n ]

The nested EM ("matryoshka"):

* **outer E-step – abduction** (:func:`abduction`): for the current graph and mechanisms infer the exogenous
  variables (residuals ``e_tj`` and the posterior of the components – itself the E-step of the mixture EM) and the
  posterior of every pair's configuration ``{none, i→j, j→i}`` given the rest of the graph,
  ``q ∝ exp(S)``, the Laplace/BIC approximation of the marginal likelihood.  Every configuration needs its
  mechanisms refitted – an **inner EM** (mixture noise) per node and parent set;
* **outer M-step – intervention** (:func:`intervention`): move the graph to the mode of ``q`` pair by pair
  (most decisive pairs first), accepting a move only if it raises ``S`` and keeps the graph acyclic; refit the
  mechanisms of the changed nodes – again an **inner EM**.

``S`` never decreases (inner EMs are monotone for fixed ``f``; outer moves are accepted only if they increase
``S``), the set of DAGs is finite, so the procedure stops after finitely many outer iterations at a local maximum.
Phase 3 (:func:`matryoshka.prediction.ilp_dag`) turns ``q`` into the most probable DAG.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

__all__ = ["EMConfig", "gmm_em", "NodeFitter", "abduction", "intervention", "nested_em", "matryoshka_em", "total_score",
           "pair_scores"]


@dataclass
class EMConfig:
    n_features: int = 50         # random Fourier features of the parents
    ridge: float = 1e-2          # λ relative to the number of rows
    bandwidth: float = 1.0
    K: int = 3                   # mixture components of the noise
    gmm_iters: int = 50
    max_outer: int = 10
    seed: int = 0


# --------------------------------------------------------------------------
# inner EM: Gaussian mixture of the noise
# --------------------------------------------------------------------------
def gmm_em(e: np.ndarray, K: int = 3, iters: int = 50, tol: float = 1e-6, min_sd: float = 1e-3) -> Dict:
    """EM for a 1-D Gaussian mixture.  Returns ``pi, mu, sd``, per-row log-density ``ll`` and the responsibilities
    ``r`` (the posterior of the component – the discrete part of the exogenous variable)."""
    e = np.asarray(e, float)
    n = len(e)
    s = e.std() + 1e-12
    mu = np.quantile(e, (np.arange(K) + 0.5) / K)
    sd = np.full(K, s / K ** 0.5)
    pi = np.full(K, 1.0 / K)
    prev = -np.inf
    for _ in range(iters):
        lp = np.log(pi) - np.log(sd) - 0.5 * np.log(2 * np.pi) - 0.5 * ((e[:, None] - mu) / sd) ** 2   # (n, K)
        m = lp.max(1, keepdims=True)
        ll = (m + np.log(np.exp(lp - m).sum(1, keepdims=True)))[:, 0]
        r = np.exp(lp - ll[:, None])                                         # E-step
        nk = r.sum(0) + 1e-12
        pi = nk / n                                                          # M-step
        mu = (r * e[:, None]).sum(0) / nk
        sd = np.sqrt((r * (e[:, None] - mu) ** 2).sum(0) / nk)
        sd = np.maximum(sd, min_sd * s)
        tot = ll.sum()
        if tot - prev < tol * n:
            break
        prev = tot
    lp = np.log(pi) - np.log(sd) - 0.5 * np.log(2 * np.pi) - 0.5 * ((e[:, None] - mu) / sd) ** 2
    m = lp.max(1, keepdims=True)
    ll = (m + np.log(np.exp(lp - m).sum(1, keepdims=True)))[:, 0]
    return dict(pi=pi, mu=mu, sd=sd, ll=ll, r=np.exp(lp - ll[:, None]))


# --------------------------------------------------------------------------
# a node's mechanism for a given parent set
# --------------------------------------------------------------------------
class NodeFitter:
    """Fits ``f_j`` (ridge on linear + RFF features, exact effective dof) and the mixture noise (inner EM);
    caches by ``(node, parent set)``."""

    def __init__(self, X: np.ndarray, cfg: Optional[EMConfig] = None):
        self.cfg = cfg = cfg or EMConfig()
        self.X = np.asarray(X, float)
        d = self.X.shape[1]
        rng = np.random.default_rng(cfg.seed)
        self.omega = rng.standard_normal((d, cfg.n_features)) / cfg.bandwidth
        self.phase = rng.uniform(0, 2 * np.pi, cfg.n_features)
        self.cache: Dict[Tuple[int, Tuple[int, ...]], Dict] = {}

    def features(self, P: Tuple[int, ...], X: Optional[np.ndarray] = None) -> np.ndarray:
        X = self.X if X is None else X
        if not P:
            return np.ones((len(X), 1))
        Z = X[:, list(P)]
        proj = Z @ self.omega[list(P)] / np.sqrt(len(P)) + self.phase
        return np.column_stack([Z, np.sqrt(2.0 / self.cfg.n_features) * np.cos(proj), np.ones(len(Z))])

    def fit(self, j: int, P) -> Dict:
        key = (j, tuple(sorted(P)))
        if key in self.cache:
            return self.cache[key]
        cfg = self.cfg
        y = self.X[:, j]
        n = len(y)
        F = self.features(key[1])
        if key[1]:
            U, s, Vt = np.linalg.svd(F, full_matrices=False)
            lam = cfg.ridge * n
            shrink = s / (s ** 2 + lam)
            w = Vt.T @ (shrink * (U.T @ y))
            df = float((s ** 2 / (s ** 2 + lam)).sum())                      # tr of the hat matrix
        else:
            w = np.array([y.mean()])
            df = 1.0
        e = y - F @ w
        g = gmm_em(e, cfg.K, cfg.gmm_iters)                                   # inner EM
        n_par = df + 3 * cfg.K - 1
        score = float(g["ll"].sum() - 0.5 * n_par * math.log(n))
        out = dict(w=w, df=df, gmm=g, resid=e, loglik=float(g["ll"].sum()), score=score, n=n)
        self.cache[key] = out
        return out

    def score(self, j: int, P) -> float:
        return self.fit(j, P)["score"]


def _parents(G: np.ndarray, j: int) -> Tuple[int, ...]:
    return tuple(np.flatnonzero(G[:, j] > 0.5))


def _acyclic_with(G: np.ndarray, i: int, j: int) -> bool:
    """Can ``i → j`` be added to ``G`` (without the pair) without a cycle?"""
    D = nx.DiGraph(np.argwhere(G > 0.5).tolist())
    return not (D.has_node(j) and D.has_node(i) and nx.has_path(D, j, i))


def total_score(fitter: NodeFitter, G: np.ndarray) -> float:
    return sum(fitter.score(j, _parents(G, j)) for j in range(len(G)))


# --------------------------------------------------------------------------
# outer E-step: abduction
# --------------------------------------------------------------------------
def pair_scores(fitter: NodeFitter, G: np.ndarray, i: int, j: int) -> Dict[str, float]:
    """Score of the nodes ``i, j`` for the three configurations of the pair (the rest of ``G`` fixed); a
    configuration closing a cycle gets ``−∞``."""
    base = G.copy()
    base[i, j] = base[j, i] = 0
    pi, pj = set(_parents(base, i)), set(_parents(base, j))
    out = {"none": fitter.score(i, tuple(pi)) + fitter.score(j, tuple(pj))}
    out["ij"] = (fitter.score(i, tuple(pi)) + fitter.score(j, tuple(pj | {i}))) if _acyclic_with(base, i, j) else -np.inf
    out["ji"] = (fitter.score(i, tuple(pi | {j})) + fitter.score(j, tuple(pj))) if _acyclic_with(base, j, i) else -np.inf
    return out


def abduction(fitter: NodeFitter, G: np.ndarray) -> Dict:
    """Outer E-step.  Exogenous variables of the current graph (residual ``e_j``, component posterior ``r_j``,
    standardized ``ε_j``) and, for every pair, ``q(config) ∝ exp(S)`` given the rest of ``G``:
    ``Pz = q(ij) + q(ji)``, ``Po = q(ij) / (q(ij) + q(ji))``."""
    d = len(G)
    U = {}
    for j in range(d):
        m = fitter.fit(j, _parents(G, j))
        g = m["gmm"]
        k = g["r"].argmax(1)
        U[j] = dict(e=m["resid"], r=g["r"], eps=(m["resid"] - g["mu"][k]) / g["sd"][k])
    Pz, Po, gain = np.zeros((d, d)), np.full((d, d), 0.5), np.zeros((d, d))
    for i in range(d):
        for j in range(i + 1, d):
            s = pair_scores(fitter, G, i, j)
            v = np.array([s["none"], s["ij"], s["ji"]])
            p = np.exp(v - v.max()); p /= p.sum()
            Pz[i, j] = Pz[j, i] = p[1] + p[2]
            o = p[1] / (p[1] + p[2]) if p[1] + p[2] > 0 else 0.5
            if not np.isfinite(s["ij"]) and not np.isfinite(s["ji"]):
                o = 0.5
            Po[i, j], Po[j, i] = o, 1 - o
            gain[i, j] = gain[j, i] = v.max() - v[0 if G[i, j] + G[j, i] == 0 else (1 if G[i, j] else 2)]
    np.fill_diagonal(Po, 0)
    return dict(U=U, Pz=Pz, Po=Po, gain=gain)


# --------------------------------------------------------------------------
# outer M-step: intervention
# --------------------------------------------------------------------------
def intervention(fitter: NodeFitter, G: np.ndarray, E: Dict) -> Tuple[np.ndarray, int]:
    """Outer M-step.  Visit the pairs by decreasing gain of their best configuration (from the E-step); re-evaluate
    against the current graph and move only if the total score increases (acyclicity kept).  Returns the new graph
    and the number of moves; the mechanisms of the moved nodes are refitted (inner EM, cached)."""
    G = G.copy()
    d = len(G)
    order = sorted(((E["gain"][i, j], i, j) for i in range(d) for j in range(i + 1, d) if E["gain"][i, j] > 0),
                   reverse=True)
    moves = 0
    for _, i, j in order:
        s = pair_scores(fitter, G, i, j)
        cur = "ij" if G[i, j] else ("ji" if G[j, i] else "none")
        best = max(s, key=s.get)
        if best != cur and s[best] > s[cur] + 1e-9:
            G[i, j] = G[j, i] = 0
            if best == "ij":
                G[i, j] = 1
            elif best == "ji":
                G[j, i] = 1
            moves += 1
    return G, moves


def nested_em(X: np.ndarray, cfg: Optional[EMConfig] = None, G_init: Optional[np.ndarray] = None) -> Dict:
    """The outer EM (abduction ↔ intervention) until the graph stops changing.  ``X`` – standardized rows.
    Returns the final graph ``G``, the E-step posteriors ``Pz, Po``,
    the abducted exogenous variables ``U``, the fitter and the history of the score."""
    cfg = cfg or EMConfig()
    fitter = NodeFitter(X, cfg)
    d = X.shape[1]
    G = np.zeros((d, d)) if G_init is None else (np.asarray(G_init) > 0.5).astype(float)
    hist: List[Dict] = [dict(outer=0, score=total_score(fitter, G), edges=int(G.sum()), moves=0, G=G.copy())]
    E = abduction(fitter, G)
    for t in range(1, cfg.max_outer + 1):
        G, moves = intervention(fitter, G, E)                    # M
        E = abduction(fitter, G)                                 # E (for the next M and the final posteriors)
        hist.append(dict(outer=t, score=total_score(fitter, G), edges=int(G.sum()), moves=moves, G=G.copy()))
        if moves == 0:
            break
    n_rows = len(X)
    for h in hist:
        h["score_per_row"] = h["score"] / n_rows
    return dict(G=G, Pz=E["Pz"], Po=E["Po"], U=E["U"], fitter=fitter, history=hist)


def matryoshka_em(X: np.ndarray, cfg: Optional[EMConfig] = None) -> Dict:
    """End to end: standardize, nested EM (phases 1–2), phase 3 (ILP on the E-step posteriors).
    Returns ``adj`` (final DAG), ``graphs`` (the sequence of graphs, one per outer iteration), ``Pz, Po``,
    ``U`` (abducted exogenous variables), ``history``, ``fitter``, ``mu, sd`` (the standardization)."""
    from .prediction import ilp_dag
    X = np.asarray(X, float)
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Xs = np.clip((X - mu) / sd, -6, 6)
    out = nested_em(Xs, cfg)
    out["adj"] = ilp_dag(out["Pz"], out["Po"])
    out["graphs"] = [h["G"] for h in out["history"]]
    out.update(mu=mu, sd=sd, Xs=Xs)
    return out
