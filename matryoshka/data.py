"""Data: Sachs et al. (2005), the test models of the lab-4 collection, synthetic SCMs with known noise.

Conventions used in the whole package
-------------------------------------
* ``X`` – samples ``(n, d)``; columns are the observed variables ``X_1..X_d``.
* ``adj[i, j] = 1``  ⇔  edge ``X_i → X_j`` (row – parent, column – child).
  Lab 4 (``scmformer``) stores the transpose (row – child), see :func:`from_scmformer`.
* Observational data only.

The test models come from the collection of lab 4 – RLC circuit, Euler equations, random SCMs, the seven team
families (``scmformer``, needs the packages of labs 1–4) – and the biology-like family :func:`bio_case`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

__all__ = ["N_MAX", "COLLECTION_MIX", "standardize", "bio_case", "from_scmformer", "test_models", "SACHS_VARS",
           "default_sachs_dir", "dequantize", "load_sachs", "sachs_truth", "simulate_anm"]

N_MAX = 12          # at most 12 columns per test model; Sachs has 11

# Lab-4 families plus the biology-like family "bio": the physics families repeat a handful of near-deterministic
# graphs and the random DAGs are often linear-Gaussian – neither carries what a signalling network (Sachs) has:
# saturation, multiplicative non-Gaussian noise, a detection floor.
_TEAM = ("maxwell", "yeoh", "wave", "acoustic", "burgers", "navier", "quarter_car")
COLLECTION_MIX = {"rlc": 0.05, "euler": 0.05, "random": 0.30, "bio": 0.25, **{f: 0.35 / len(_TEAM) for f in _TEAM}}
_ROWS = 256         # kept for the random stream: the models are the same as in the lab-4 comparison


def standardize(X: np.ndarray, clip: float = 6.0) -> np.ndarray:
    """Zero mean, unit variance per column, clipped to ``±clip``."""
    X = np.asarray(X, float)
    sd = X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return np.clip((X - X.mean(0)) / sd, -clip, clip)



# --------------------------------------------------------------------------
# test models of the collection
# --------------------------------------------------------------------------
def bio_case(rng: np.random.Generator, n: int = 400) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Biology-like SCM (signalling cascade), returned on the log scale like the Sachs data.

    Random DAG of 5–12 nodes (expected in-degree ≈ 1.5).  Roots: log-normal abundances.  A child's activity
    is a sum of Hill terms of its parents, activating ``x^h / (K^h + x^h)`` or inhibiting
    ``K^h / (K^h + x^h)`` (Michaelis–Menten for ``h = 1``):
    ``x_j = (b_j + s_j Σ_i h_ij(x_i)) · exp(σ_j ε_j)`` with non-Gaussian ``ε`` (Laplace, skewed Gumbel,
    Student-t(4)) – multiplicative noise; then a detection floor ``x ← max(x, floor)``; output ``log x``
    (an additive-noise model on the log scale).  Columns in random order.
    """
    d = int(rng.integers(5, N_MAX + 1))
    order = rng.permutation(d)
    p_edge = min(0.9, 3.0 / (d - 1))
    adj = np.zeros((d, d))
    for a in range(d):
        for b in range(a + 1, d):
            if rng.random() < p_edge:
                adj[order[a], order[b]] = 1
    noise = [lambda m: rng.laplace(0, 1 / np.sqrt(2), m),
             lambda m: (rng.gumbel(0, 1, m) - 0.5772) / 1.2825,
             lambda m: rng.standard_t(4, m) / np.sqrt(2)]
    x = np.zeros((n, d))
    for j in order:
        eps = noise[rng.integers(len(noise))](n)
        pa = np.flatnonzero(adj[:, j])
        if len(pa) == 0:
            x[:, j] = np.exp(rng.normal(3, 0.5) + rng.uniform(0.3, 0.8) * eps)
            continue
        act = np.zeros(n)
        for i in pa:
            K = np.median(x[:, i]) * rng.uniform(0.5, 2.0)
            h = rng.choice([1.0, 2.0, 3.0])
            r = (x[:, i] / K) ** h
            act += rng.uniform(0.5, 2.0) * (r / (1 + r) if rng.random() < 0.75 else 1 / (1 + r))
        base = np.exp(rng.normal(2, 0.5))
        x[:, j] = (0.1 * base + base * act) * np.exp(rng.uniform(0.15, 0.4) * eps)
    floor = np.quantile(x, rng.uniform(0.0, 0.05), axis=0)
    x = np.maximum(x, floor)
    perm = rng.permutation(d)
    return np.log(x[:, perm]), adj[np.ix_(perm, perm)], [f"b{k}" for k in range(d)]


def from_scmformer(case) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Observational data and ``adj`` (row – parent) of a lab-4 ``Case``."""
    from rlcfreq.structure import OBS
    X = case.regimes[OBS][case.variables].to_numpy(float)
    return X, case.adjacency().T.copy(), list(case.variables)



def test_models(n_models: int, seed: int = 33, mix: Optional[Mapping[str, float]] = None,
                max_drop: int = 2) -> List[Dict]:
    """``n_models`` simulated models, observational regime only: a random family of the mix → drop up to
    ``max_drop`` columns (latent projection) → random column order.  Returns ``dict(X, adj, names, family)``;
    the same seed gives the same models (seed 33 – the test models of the report)."""
    from scmformer import augment
    from scmformer.collection import GENERATORS

    mix = dict(mix or COLLECTION_MIX)
    fams = list(mix)
    p = np.array([mix[f] for f in fams], float)
    p /= p.sum()
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n_models:
        fam = str(rng.choice(fams, p=p))
        if fam == "bio":
            X, adj, var = bio_case(rng)
        else:
            case = GENERATORS[fam](rng)
            k = len(case.variables)
            n_drop = int(rng.integers(0, min(max_drop, k - 4) + 1)) if k > 4 else 0
            if n_drop:
                case = augment.drop_columns(case, [str(v) for v in rng.choice(case.variables, n_drop, replace=False)])
            case = augment.permute(case, rng)
            X, adj, var = from_scmformer(case)
        if len(var) > N_MAX or not np.isfinite(X).all() or (X.std(0) == 0).any():
            continue
        rng.choice(len(X), _ROWS, replace=len(X) < _ROWS)      # the row subsample of lab 4 (keeps the stream)
        out.append(dict(X=X, adj=adj, names=var, family=fam))
    return out


# --------------------------------------------------------------------------
# Sachs et al. (2005): flow cytometry of 11 phosphoproteins in human T cells
# --------------------------------------------------------------------------
SACHS_VARS = ["praf", "pmek", "plcg", "PIP2", "PIP3", "p44/42", "pakts473", "PKA", "PKC", "P38", "pjnk"]
_SACHS_ROWS = 7466  # cyto_full_data.csv (CausalDiscoveryToolbox): the 9 condition files of Sachs et al.
_SACHS_OBS = 853    # the first one – anti-CD3/CD28 stimulation without inhibitors, the observational data


def default_sachs_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "sachs"


def dequantize(X: np.ndarray, digits: int = 3, seed: int = 0) -> np.ndarray:
    """Replace values rounded to ``digits`` significant digits by a uniform draw from their rounding interval.

    The Sachs intensities are stored with 3 significant digits (≈ 300 distinct values per column of 853):
    exact ties put spikes into the residual distribution (the noise mixture collapses onto them).  Positive data only.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float)
    step = 10.0 ** (np.floor(np.log10(np.abs(X))) - (digits - 1))
    return np.maximum(X + rng.uniform(-0.5, 0.5, X.shape) * step, 1e-9)


def load_sachs(path: Optional[Path] = None, log: bool = True, dequant: bool = True) -> np.ndarray:
    """The observational data: condition ``cd3cd28``, 853 × 11; ``dequant`` – undo the rounding to 3 significant
    digits (:func:`dequantize`); ``log`` – natural log of intensities."""
    import pandas as pd
    df = pd.read_csv(Path(path or default_sachs_dir()) / "cyto_full_data.csv")
    if list(df.columns) != SACHS_VARS or len(df) != _SACHS_ROWS:
        raise ValueError("unexpected layout of cyto_full_data.csv")
    X = df.iloc[:_SACHS_OBS].to_numpy(float)
    if dequant:
        X = dequantize(X)
    return np.log(X) if log else X


# The 17-arc DAG of Sachs et al. (2005, Fig. 3), as distributed with bnlearn
# (Scutari, useR! 2013 slides: "[PKC][PKA|PKC][praf|PKC:PKA][pmek|PKC:PKA:praf]
# [p44.42|pmek:PKA][pakts473|p44.42:PKA][P38|PKC:PKA][pjnk|PKC:PKA][plcg][PIP3|plcg][PIP2|plcg:PIP3]").
SACHS_PARENTS_17 = {
    "PKC": (), "PKA": ("PKC",), "praf": ("PKC", "PKA"), "pmek": ("PKC", "PKA", "praf"),
    "p44/42": ("pmek", "PKA"), "pakts473": ("p44/42", "PKA"), "P38": ("PKC", "PKA"),
    "pjnk": ("PKC", "PKA"), "plcg": (), "PIP3": ("plcg",), "PIP2": ("plcg", "PIP3"),
}


def sachs_truth(kind: str = "dag17", path: Optional[Path] = None) -> np.ndarray:
    """Ground truth as ``adj`` (row – parent).

    ``dag17`` – the 17-arc DAG above (main reference: it is acyclic, so every DAG learner can reach it);
    ``consensus18`` – CausalDiscoveryToolbox ``cyto_full_target.csv`` (18 edges, contains the
    directed cycle ``plcg → PIP2 → PIP3 → plcg``, so no DAG matches it exactly).
    """
    k = {v: i for i, v in enumerate(SACHS_VARS)}
    adj = np.zeros((11, 11))
    if kind == "dag17":
        for c, pa in SACHS_PARENTS_17.items():
            for p in pa:
                adj[k[p], k[c]] = 1
        return adj
    if kind == "consensus18":
        import pandas as pd
        t = pd.read_csv(Path(path or default_sachs_dir()) / "cyto_full_target.csv")
        for c, e in zip(t["Cause"], t["Effect"]):
            adj[k[c], k[e]] = 1
        return adj
    raise ValueError(kind)


# --------------------------------------------------------------------------
# SCM with known exogenous noise (for measuring the reconstruction of U)
# --------------------------------------------------------------------------
def simulate_anm(d: int, n: int, rng: np.random.Generator, p_edge: float = 0.35):
    """Random DAG, nonlinear additive-noise SCM ``X_j = Σ_i a_ij h_ij(X_i) + s_j E_j`` with non-Gaussian noise.

    ``h`` – one of tanh, sin, a quadratic, a softplus; ``E_j`` – uniform, Laplace or Student-t(5), scaled to unit
    variance; ``s_j ∈ [0.3, 0.7]`` (roots: 1).  Returns ``X (n, d)``, ``adj`` (row – parent), ``E (n, d)``.
    """
    order = rng.permutation(d)
    adj = np.zeros((d, d))
    for a in range(d):
        for b in range(a + 1, d):
            if rng.random() < p_edge:
                adj[order[a], order[b]] = 1
    funcs = [np.tanh, np.sin, lambda v: 0.5 * v ** 2 - 0.5, lambda v: np.log1p(np.exp(v)) - 0.7]
    noises = [lambda m: rng.uniform(-np.sqrt(3), np.sqrt(3), m), lambda m: rng.laplace(0, 1 / np.sqrt(2), m),
              lambda m: rng.standard_t(5, m) / np.sqrt(5 / 3)]
    X, E = np.zeros((n, d)), np.zeros((n, d))
    for j in order:
        E[:, j] = noises[rng.integers(len(noises))](n)
        pa = np.flatnonzero(adj[:, j])
        if len(pa) == 0:
            X[:, j] = E[:, j]
            continue
        sig = 0.0
        for i in pa:
            sig = sig + rng.choice([-1, 1]) * rng.uniform(0.8, 1.5) * funcs[rng.integers(len(funcs))](X[:, i])
        sig = (sig - sig.mean()) / (sig.std() + 1e-9)
        X[:, j] = sig + rng.uniform(0.3, 0.7) * E[:, j]
    return X, adj, E
