"""Tables and numbers of the report from ``results/``: ``report/tab_*.tex``, ``report/numbers.tex``.

    python tools/report_tables.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, REP = ROOT / "results", ROOT / "report"
COLS = ["shd", "precision", "recall", "f1", "skeleton_f1", "n_edges"]
HEAD = r"\toprule метод & SHD$\downarrow$ & точность & полнота & F1 & F1 скелета & рёбер \\ \midrule"
NAMES = {"PC": "PC (Fisher-$z$)", "GES": "GES (BIC)", "NOTEARS": "NOTEARS (линейный)",
         "loop transformer (lab 4)": "петлевой трансформер ЛР~4 (обучен)", "random DAG": "случайный DAG"}
ORDER = ["PC", "GES", "NOTEARS", "loop transformer (lab 4)", "random DAG"]
OURS = "\\textbf{матрёшка (без обучения)}"


def row(name, r):
    cells = [f"{r[c]:.1f}" if c in ("shd", "n_edges") else f"{r[c]:.2f}" for c in COLS]
    return f"{name} & " + " & ".join(cells) + r" \\"


def table(rows):
    return "\\begin{tabular}{lrrrrrr}\n" + HEAD + "\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"


def main():
    bs = json.loads((RES / "baselines_sachs.json").read_text())
    ms = pd.read_csv(RES / "matryoshka_sachs.csv", index_col=[0, 1])
    for ref, fn in (("dag17", "tab_sachs.tex"), ("consensus18", "tab_sachs18.tex")):
        rows = [row(OURS, ms.loc[(ref, "final (ILP)")]), r"\midrule"] + [row(NAMES[k], bs[k][ref]) for k in ORDER]
        (REP / fn).write_text(table(rows))

    mc = pd.read_csv(RES / "matryoshka_collection.csv")
    fin = mc[mc.stage == "final (ILP)"]
    b = pd.read_csv(RES / "baselines_collection.csv")
    bm = b.groupby("method")[COLS].mean()
    (REP / "tab_collection.tex").write_text(table([row(OURS, fin[COLS].mean()), r"\midrule"] +
                                                  [row(NAMES[k], bm.loc[k]) for k in ORDER]))
    grp = lambda df: df.groupby(df.family == "bio")[["shd", "f1"]].mean()
    g = {"m": grp(fin), "l": grp(b[b.method == "loop transformer (lab 4)"]), "p": grp(b[b.method == "PC"]),
         "g": grp(b[b.method == "GES"])}
    t = [r"\begin{tabular}{lrrrrrrrr}\toprule & \multicolumn{2}{c}{матрёшка} & \multicolumn{2}{c}{петлевой ЛР~4} & "
         r"\multicolumn{2}{c}{PC} & \multicolumn{2}{c}{GES} \\",
         r"семейства & SHD & F1 & SHD & F1 & SHD & F1 & SHD & F1 \\ \midrule"]
    for key, name in ((False, "физика и случайные DAG"), (True, "биологоподобное \\texttt{bio}")):
        t.append(name + "".join(f" & {g[k].loc[key, 'shd']:.1f} & {g[k].loc[key, 'f1']:.2f}" for k in "mlpg") + r" \\")
    (REP / "tab_family.tex").write_text("\n".join(t) + "\n\\bottomrule\\end{tabular}\n")

    rec = pd.read_csv(RES / "reconstruction.csv")
    gm = rec.groupby("model")[["f1", "skeleton_f1", "shd"]].mean().mean()
    orient = pd.read_csv(RES / "matryoshka_orientation.csv")
    (REP / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in {
        "FCol": f"{fin.f1.mean():.2f}", "ShdCol": f"{fin.shd.mean():.1f}", "EdgesCol": f"{fin.n_edges.mean():.0f}",
        "OrCol": f"{orient.ok.mean():.2f}", "StopCol": f"{(fin.outer < 10).sum()}", "OuterCol": f"{fin.outer.mean():.1f}",
        "FSyn": f"{gm.f1:.2f}", "RhoPa": f"{rec[~rec.root].rho_resid.mean():.2f}", "RhoRoot": f"{rec[rec.root].rho_resid.mean():.2f}",
    }.items()))
    print("ok")


if __name__ == "__main__":
    main()
