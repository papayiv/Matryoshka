"""The matryoshka on every benchmark of the report (observational data).

    python scripts/evaluate.py

* Sachs: 853 observational cells; the sequence of graphs of the outer EM, the final DAG, both references;
* collection: the 30 test models (seed 33) – the same models as in ``scripts/baselines.py``;
* synthetic SCMs with known noise: the graph and the reconstruction of the exogenous variables.

Writes ``results/matryoshka_sachs.pkl``, ``matryoshka_sachs.csv``, ``matryoshka_collection.csv``,
``matryoshka_orientation.csv``, ``reconstruction.csv``.
"""
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from matryoshka.data import load_sachs, sachs_truth, simulate_anm, test_models
from matryoshka.em import matryoshka_em
from matryoshka.metrics import metrics

RES = Path(__file__).resolve().parents[1] / "results"


def stages(out, truth):
    """Metrics of the graph after every outer iteration and of the final ILP DAG."""
    rows = {f"outer t={k}": metrics(G, truth) for k, G in enumerate(out["graphs"]) if k > 0}
    rows["final (ILP)"] = metrics(out["adj"], truth)
    return rows


def orientation(out, truth):
    """For every true edge: does the E-step posterior point the right way?"""
    return [float(out["Po"][i, j] > 0.5) for i, j in np.argwhere(truth > 0.5)]


def main():
    RES.mkdir(exist_ok=True)
    # Sachs
    t = time.time()
    S = matryoshka_em(load_sachs())
    S["time"] = time.time() - t
    tab = {(ref, st): met for ref in ("dag17", "consensus18") for st, met in stages(S, sachs_truth(ref)).items()}
    pd.DataFrame(tab).T.to_csv(RES / "matryoshka_sachs.csv")
    print("Sachs", metrics(S["adj"], sachs_truth()), f"{S['time']:.1f} s", flush=True)
    keep = ("adj", "graphs", "Pz", "Po", "history", "time")
    with open(RES / "matryoshka_sachs.pkl", "wb") as f:
        pickle.dump({k: S[k] for k in keep}, f)

    # collection
    rows, acc = [], []
    for k, m in enumerate(test_models(30, seed=33)):
        t = time.time()
        o = matryoshka_em(m["X"])
        for st, met in stages(o, m["adj"]).items():
            rows.append(dict(sample=k, family=m["family"], n_vars=len(m["names"]), stage=st,
                             time=time.time() - t, outer=len(o["history"]) - 1, **met))
        acc += [(k, m["family"], a) for a in orientation(o, m["adj"])]
    df = pd.DataFrame(rows)
    df.to_csv(RES / "matryoshka_collection.csv", index=False)
    pd.DataFrame(acc, columns=["sample", "family", "ok"]).to_csv(RES / "matryoshka_orientation.csv", index=False)
    fin = df[df.stage == "final (ILP)"]
    print("collection", fin[["shd", "precision", "recall", "f1", "skeleton_f1", "n_edges"]].mean().round(3).to_dict(),
          "orientation", round(float(np.mean([a for *_, a in acc])), 3), flush=True)

    # exogenous variables of synthetic SCMs with known noise
    rng = np.random.default_rng(7)
    rec = []
    for k in range(8):
        X, adj, E = simulate_anm(6, 800, rng)
        o = matryoshka_em(X)
        met = metrics(o["adj"], adj)
        for j in range(6):
            rec.append(dict(model=k, node=j, root=bool(adj[:, j].sum() == 0),
                            rho_resid=abs(spearmanr(o["U"][j]["e"], E[:, j]).statistic),
                            f1=met["f1"], skeleton_f1=met["skeleton_f1"], shd=met["shd"]))
    rec = pd.DataFrame(rec)
    rec.to_csv(RES / "reconstruction.csv", index=False)
    print("reconstruction", rec.groupby("root").rho_resid.mean().round(3).to_dict())


if __name__ == "__main__":
    main()
