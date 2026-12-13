"""Alternative methods on Sachs and on the 30 test models of the collection (observational data).

    python scripts/baselines.py

PC, GES (causal-learn), linear NOTEARS, random DAG and the loop transformer of lab 4 (``results/lab4_loop_v3.pt``,
an amortized method trained on the lab-4 families; needs the package ``scmformer`` of lab 4 – skipped if it is
not installed).  Writes ``results/baselines_sachs.json``, ``results/baselines_collection.csv``.
"""
import json
import time
from pathlib import Path

import pandas as pd

from matryoshka.data import SACHS_VARS, load_sachs, sachs_truth, standardize, test_models
from matryoshka.metrics import metrics, random_dag_metrics, run_ges, run_notears, run_pc

ROOT = Path(__file__).resolve().parents[1]


def loop_transformer(path=ROOT / "results" / "lab4_loop_v3.pt"):
    """``f(X, names) → adj`` with the lab-4 loop transformer (last loop, ILP); observational regime only."""
    import torch
    from rlcfreq.structure import OBS
    from scmformer.graphs import matrix_from_edges
    from scmformer.pipeline import forecast
    from scmformer.sources import Case
    from scmformer.train import load
    torch.set_num_threads(1)
    model, _ = load(path)

    def run(X, names):
        names = [str(v).replace("/", "_") for v in names]
        case = Case("data", "real", names, set(), {OBS: pd.DataFrame(X, columns=names)})
        return matrix_from_edges(forecast(model, case, fit=False).final, names).T.astype(int)
    return run


def methods():
    out = {
        "PC": lambda X, names: run_pc(standardize(X)),
        "GES": lambda X, names: run_ges(standardize(X)),
        "NOTEARS": lambda X, names: run_notears(standardize(X)),
    }
    try:
        out["loop transformer (lab 4)"] = loop_transformer()
    except ImportError as e:
        print("loop transformer skipped:", e)
    return out


def main():
    M = methods()
    X = load_sachs()
    res = {}
    for name, f in M.items():
        t = time.time()
        G = f(X, SACHS_VARS)
        res[name] = dict(adj=G.tolist(), time=time.time() - t,
                         dag17=metrics(G, sachs_truth()), consensus18=metrics(G, sachs_truth("consensus18")))
        print("Sachs", name, res[name]["dag17"], flush=True)
    res["random DAG"] = dict(dag17=random_dag_metrics(sachs_truth()),
                             consensus18=random_dag_metrics(sachs_truth("consensus18")))
    (ROOT / "results" / "baselines_sachs.json").write_text(json.dumps(res, indent=1, default=float))
    rows = []
    for k, m in enumerate(test_models(30, seed=33)):
        for name, f in M.items():
            try:
                G = f(m["X"], m["names"])
            except Exception as e:                    # noqa: BLE001 – a failed baseline is reported, not fatal
                print("fail", name, k, e)
                continue
            rows.append(dict(sample=k, family=m["family"], method=name, n_vars=len(m["names"]), **metrics(G, m["adj"])))
        rows.append(dict(sample=k, family=m["family"], method="random DAG", n_vars=len(m["names"]),
                         **random_dag_metrics(m["adj"], n_rep=50)))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "baselines_collection.csv", index=False)
    print(df.groupby("method")[["shd", "f1", "skeleton_f1"]].mean())


if __name__ == "__main__":
    main()
