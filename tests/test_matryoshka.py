"""Unit tests: ``python -m pytest -q`` (≈ 10 s on a CPU)."""
import networkx as nx
import numpy as np

from matryoshka.data import SACHS_VARS, dequantize, load_sachs, sachs_truth, simulate_anm, standardize
from matryoshka.em import EMConfig, NodeFitter, abduction, gmm_em, intervention, matryoshka_em, pair_scores, total_score
from matryoshka.metrics import cpdag_to_adj, metrics, random_dag_metrics, run_notears
from matryoshka.prediction import ilp_dag


def chain_data(n=800, seed=0):
    """x0 → x1 → x2 with non-Gaussian noise, nonlinear mechanisms."""
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-2, 2, n)
    x1 = np.tanh(1.5 * x0) + 0.3 * rng.uniform(-1, 1, n)
    x2 = x1 ** 2 + 0.2 * rng.laplace(size=n)
    adj = np.zeros((3, 3)); adj[0, 1] = adj[1, 2] = 1
    return np.column_stack([x0, x1, x2]), adj


def is_dag(adj):
    return nx.is_directed_acyclic_graph(nx.DiGraph(np.argwhere(np.asarray(adj) > 0.5).tolist()))


# ---------------------------------------------------------------- data
def test_sachs_layout_and_truth():
    X = load_sachs()
    assert X.shape == (853, 11) and np.isfinite(X).all()
    t17, t18 = sachs_truth("dag17"), sachs_truth("consensus18")
    assert t17.sum() == 17 and t18.sum() == 18
    assert is_dag(t17) and not is_dag(t18)                            # the consensus graph contains a cycle
    k = SACHS_VARS.index
    assert t17[k("praf"), k("pmek")] == 1 and t17[k("pmek"), k("p44/42")] == 1


def test_dequantize_stays_in_the_rounding_interval():
    X = np.array([[123.0, 4.56], [0.0789, 1000.0]])
    D = dequantize(X)
    step = 10.0 ** (np.floor(np.log10(X)) - 2)
    assert (np.abs(D - X) <= 0.5 * step + 1e-12).all() and not np.allclose(D, X)


def test_standardize_and_simulate_anm():
    X, adj, E = simulate_anm(6, 500, np.random.default_rng(0))
    Z = standardize(X, clip=np.inf)                                # (the default clips heavy tails at ±6)
    assert np.allclose(Z.mean(0), 0, atol=0.05) and np.allclose(Z.std(0), 1, atol=0.05)
    assert is_dag(adj) and E.shape == X.shape
    assert np.allclose(X[:, adj.sum(0) == 0], E[:, adj.sum(0) == 0])  # roots are their own noise


# ---------------------------------------------------------------- inner EM
def test_gmm_em_is_monotone_and_fits_a_bimodal_sample():
    rng = np.random.default_rng(0)
    e = np.concatenate([rng.normal(-2, 0.5, 600), rng.normal(2, 0.5, 400)])
    g = gmm_em(e, K=3)
    assert abs(g["ll"].mean() - (-1.39)) < 0.1                     # ≈ entropy of the true mixture, negated
    assert np.allclose(g["r"].sum(1), 1) and abs(g["pi"].sum() - 1) < 1e-9
    lls = [gmm_em(e, K=3, iters=k)["ll"].sum() for k in (1, 3, 10, 30)]
    assert all(b >= a - 1e-6 for a, b in zip(lls, lls[1:]))         # EM never decreases the likelihood


def test_gmm_em_does_not_degenerate_on_ties():
    e = np.repeat([0.0, 1.0], 200)                                  # exact ties: σ is floored, not zero
    g = gmm_em(e, K=3)
    assert np.isfinite(g["ll"]).all() and (g["sd"] > 0).all()


# ---------------------------------------------------------------- mechanisms and the score
def test_node_fitter_prefers_the_true_parent_and_caches():
    X, _ = chain_data()
    f = NodeFitter(standardize(X))
    assert f.score(1, (0,)) > f.score(1, ())                       # x0 explains x1
    assert f.score(2, (1,)) > f.score(2, (0,))                     # x1 is the direct parent of x2
    assert f.fit(1, (0,)) is f.fit(1, (0,))
    m = f.fit(1, (0,))
    assert 1 < m["df"] < 2 + EMConfig().n_features                 # exact effective dof of the ridge fit


def test_pair_scores_forbid_cycles():
    X, _ = chain_data()
    f = NodeFitter(standardize(X))
    G = np.zeros((3, 3)); G[0, 1] = G[1, 2] = 1
    s = pair_scores(f, G, 0, 2)
    assert s["ji"] == -np.inf and np.isfinite(s["ij"]) and np.isfinite(s["none"])


# ---------------------------------------------------------------- outer EM
def test_abduction_posteriors_are_probabilities():
    X, _ = chain_data()
    f = NodeFitter(standardize(X))
    E = abduction(f, np.zeros((3, 3)))
    assert ((E["Pz"] >= 0) & (E["Pz"] <= 1)).all() and np.allclose(E["Pz"], E["Pz"].T)
    off = ~np.eye(3, dtype=bool)
    assert np.allclose(E["Po"][off] + E["Po"].T[off], 1)
    assert E["Pz"][0, 1] > 0.99 and E["Pz"][1, 2] > 0.99
    assert set(E["U"][0]) == {"e", "r", "eps"}


def test_intervention_never_decreases_the_score():
    X, _ = chain_data()
    f = NodeFitter(standardize(X))
    G0 = np.zeros((3, 3))
    G1, moves = intervention(f, G0, abduction(f, G0))
    assert moves > 0 and total_score(f, G1) > total_score(f, G0) and is_dag(G1)


def test_nested_em_recovers_chain_and_score_is_monotone():
    X, adj = chain_data()
    out = matryoshka_em(X)
    assert (out["adj"] == adj).all() and (out["graphs"][-1] == adj).all()
    sc = [h["score"] for h in out["history"]]
    assert all(b >= a - 1e-9 for a, b in zip(sc, sc[1:]))
    assert out["history"][-1]["moves"] == 0                        # stopped by itself


def test_nested_em_reconstructs_exogenous_noise():
    X, adj, E = simulate_anm(5, 800, np.random.default_rng(3))
    out = matryoshka_em(X)
    assert is_dag(out["adj"])
    for j in range(5):
        rho = abs(np.corrcoef(np.argsort(np.argsort(out["U"][j]["e"])), np.argsort(np.argsort(E[:, j])))[0, 1])
        assert rho > 0.8


# ---------------------------------------------------------------- phase 3, metrics, baselines
def test_ilp_breaks_cycles():
    Pz = np.full((3, 3), 0.9); np.fill_diagonal(Pz, 0)
    Po = np.array([[.5, .9, .1], [.1, .5, .9], [.9, .1, .5]])     # 0→1→2→0 preferred
    G = ilp_dag(Pz, Po)
    assert is_dag(G) and G.sum() == 2


def test_ilp_empty_when_edges_improbable():
    Pz = np.full((4, 4), 0.1); np.fill_diagonal(Pz, 0)
    assert ilp_dag(Pz, np.full((4, 4), 0.5)).sum() == 0


def test_metrics_shd_and_cpdag():
    t = np.zeros((3, 3)); t[0, 1] = t[1, 2] = 1
    assert metrics(t, t)["shd"] == 0 and metrics(t, t)["f1"] == 1
    m = metrics(t.T.copy(), t)
    assert m["shd"] == 2 and m["f1"] == 0 and m["skeleton_f1"] == 1
    assert metrics(t + t.T, t)["shd"] == 1.0                       # undirected edges: ½ each
    assert 0 < random_dag_metrics(t, n_rep=50)["f1"] < 1
    G = np.zeros((2, 2)); G[0, 1], G[1, 0] = -1, 1                 # causal-learn: 0 → 1
    assert cpdag_to_adj(G)[0, 1] == 1 and cpdag_to_adj(G)[1, 0] == 0


def test_notears_linear_chain():
    rng = np.random.default_rng(0)
    x0 = rng.standard_normal(1000)
    x1 = 2 * x0 + rng.standard_normal(1000)
    x2 = -1.5 * x1 + rng.standard_normal(1000)
    G = run_notears(np.column_stack([x0, x1, x2]))
    assert metrics(G, np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]]))["skeleton_f1"] == 1
