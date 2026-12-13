"""Assemble ``notebooks/matryoshka_sachs.ipynb``; execute with

    jupyter nbconvert --to notebook --execute --inplace notebooks/matryoshka_sachs.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md(r"""
# «Матрёшка»: EM внутри EM
### Восстановление причинной модели по наблюдениям без обучения; проверка на Sachs et al. (2005)

**Модель выборки.** $X_j = f_j(X_{\mathrm{pa}(j)}) + E_j$, шум $E_j$ – смесь $K=3$ гауссиан, экзогенная переменная
$U_j = (C_j, \varepsilon_j)$ – компонента смеси и стандартизованный шум; $f_j$ – гребневая регрессия на линейных членах и
случайных признаках Фурье родителей.

**Один функционал** – штрафованное правдоподобие (BIC с *точным* числом эффективных степеней свободы гребневой регрессии,
цену ребра подбирать не нужно):
$$S(G,\theta)=\sum_j\Big[\sum_{t}\log p(x_{tj}\mid x_{t,\mathrm{pa}(j)};\theta_j)-\tfrac12\big(\mathrm{df}_j+3K-1\big)\log n\Big].$$

**Матрёшка – EM внутри EM:**

| уровень | E-шаг | M-шаг |
|:--|:--|:--|
| внешний (граф) | **фаза 1, абдукция**: экзогенные $U$ текущего графа и апостериор каждой пары $q(\text{нет}, i\to j, j\to i)\propto e^{S}$ | **фаза 2, интервенция**: граф → мода $q$ по парам, только если $S$ растёт и без циклов; переподгонка механизмов |
| внутренний (узел) | ответственности компонент смеси (апостериор $C_j$) | $\pi, \mu, \sigma$ смеси |

Внутренний EM работает внутри *обоих* внешних шагов: каждая конфигурация пары требует подогнать механизмы узлов.
**Фаза 3** – ЦЛП: наиболее вероятный DAG по $q$. Ничего не обучается. $S$ не убывает, DAG конечное число – процедура
останавливается (доказательство – в отчёте `report/matryoshka.pdf`).
""")

md(r"""
## 0. Цели, альтернативы, данные, критерии
**Цель** – восстановить граф, механизмы и экзогенные переменные SCM по выборке наблюдений без обучения на внешней коллекции
и превзойти известные методы на реальных данных Sachs et al. (2005).

| подход | преимущества | недостатки |
|:--|:--|:--|
| PC (Spirtes et al., 2000) | без модели механизмов, быстрый | только класс эквивалентности; ошибки тестов накапливаются |
| GES (Chickering, 2002) | состоятельность, BIC | линейно-гауссова модель; направления только из v-структур |
| NOTEARS (Zheng et al., 2018) | непрерывная оптимизация | зависит от масштаба; линейность |
| LiNGAM (Shimizu et al., 2006) | полная идентифицируемость | линейность |
| ANM / RESIT (Peters et al., 2014), CAM (Bühlmann et al., 2014) | нелинейные механизмы | перебор порядков; гауссов шум (CAM) |
| амортизированный вывод (AVICI; петлевой трансформер ЛР 4) | быстрый вывод | нужна коллекция; переносится только на похожие семейства |
| **матрёшка** | без обучения; нелинейность и негауссов шум; монотонность и конечность | локальный максимум; аддитивный шум |

**Данные.** Sachs et al. (2005): 11 фосфобелков, 853 клетки без ингибиторов (стимуляция anti-CD3/CD28); интенсивности
записаны с 3 значащими цифрами – значения возвращаются в интервал округления и логарифмируются. Коллекция ЛР 4 (30
тестовых моделей): RLC-цепь $v=Ri+L\dot\imath+q/C$ и уравнения Эйлера ($p=(\gamma-1)(E-K)$) из ЛР 1–3, случайные SCM,
семь физических семейств команды (цепи Максвелла, дисперсия Селлмейера, гиперупругость Йео, волны и диффузия, акустика,
Бюргерс, Навье–Стокс, четверть автомобиля) и биологоподобное семейство `bio`
$x_j=(b_j+s_j\sum_i h_{ij}(x_i))\,e^{\sigma_j\varepsilon_j}$ (функции Хилла, негауссов $\varepsilon$, порог детекции).
Уравнения всех семейств – в отчёте.

**Критерии.** SHD (добавления + удаления + развороты дуг до эталона), точность / полнота / F1 направленных дуг, F1 скелета,
доля верных направлений; для абдукции – ранговая корреляция $|\rho_s|(\hat e_j,E_j)$ с истинным шумом.
""")

code(r"""
import json, pickle, sys, time, warnings, subprocess
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
pd.set_option("display.precision", 3)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
from matryoshka.data import SACHS_VARS, sachs_truth, load_sachs, simulate_anm
from matryoshka.em import matryoshka_em, gmm_em
from matryoshka.metrics import metrics
from matryoshka.plotting import COLORS, SACHS_POS, draw_graph
RECOMPUTE = False      # True – пересчитать коллекцию (≈ 10 мин) и базовые методы (≈ 35 мин)
RES, FIG = ROOT / "results", ROOT / "figures"; FIG.mkdir(exist_ok=True)
C = ["shd", "precision", "recall", "f1", "skeleton_f1", "n_edges"]
r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], capture_output=True, text=True, cwd=ROOT)
print("тесты:", r.stdout.strip().splitlines()[-1])
""")

md(r"""
## 1. Внутренний EM: шум как смесь гауссиан
Пример: остаток с двумя модами (гауссовой и лапласовой). Каждая итерация EM не уменьшает правдоподобие; ответственности –
апостериор компоненты $C_j$, т.е. дискретная часть восстановленной экзогенной переменной.
""")
code(r"""
rng = np.random.default_rng(0)
e = np.concatenate([rng.normal(-2, 0.5, 600), rng.laplace(1.5, 0.6, 400)])
lls = [gmm_em(e, K=3, iters=k)["ll"].mean() for k in range(1, 31)]
g = gmm_em(e)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
ax[0].plot(range(1, 31), lls, "o-", ms=3); ax[0].set_xlabel("итерация"); ax[0].set_title("log-правдоподобие на строку", fontsize=10)
grid = np.linspace(-4, 5, 400)
dens = sum(p * np.exp(-0.5 * ((grid - m) / s) ** 2) / (s * np.sqrt(2 * np.pi)) for p, m, s in zip(g["pi"], g["mu"], g["sd"]))
ax[1].hist(e, 60, density=True, alpha=0.4); ax[1].plot(grid, dens, "k"); ax[1].set_title("смесь K=3 по EM", fontsize=10)
plt.tight_layout(); plt.savefig(FIG / "inner_em.png", bbox_inches="tight"); plt.show()
""")
md(r"""
Слева – log-правдоподобие растёт с каждой итерацией и выходит на плато (свойство EM). Справа – смесь трёх гауссиан повторяет
обе моды остатка, в том числе несимметричную лапласову: шум модели не обязан быть гауссовым, и именно негауссов шум делает
направление причинной связи различимым по одним наблюдениям.
""")

md(r"""
## 2. Синтетические SCM с известным шумом: граф и абдукция экзогенных
Нелинейные механизмы (tanh, sin, квадрат, softplus), негауссов шум (равномерный, Лапласа, Стьюдента), 6 узлов, 800 строк,
8 моделей. Истинный шум $E_j$ известен, поэтому качество абдукции меряется напрямую.
""")
code(r"""
rec = pd.read_csv(RES / "reconstruction.csv")
print("8 моделей, граф:", rec.groupby("model")[["f1", "skeleton_f1", "shd"]].mean().mean().round(3).to_dict())
display(rec.groupby("root").rho_resid.mean().rename(index={False: "узлы с родителями", True: "корни"}).to_frame("|ρ_s|(ê, E)"))
Xa, adj, E = simulate_anm(6, 800, np.random.default_rng(7))
o = matryoshka_em(Xa)
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
draw_graph(adj, [f"x{k}" for k in range(6)], None, axes[0], "истина")
draw_graph(o["adj"], [f"x{k}" for k in range(6)], adj, axes[1], "матрёшка (без обучения)")
j = int(np.argmax(adj.sum(0)))
axes[2].scatter(E[:, j], o["U"][j]["e"], s=4, alpha=0.5); axes[2].set_xlabel("истинный шум E_j"); axes[2].set_ylabel("абдукция ê_j")
axes[2].set_title(f"узел x{j}: ρ_s = {pd.Series(E[:, j]).corr(pd.Series(o['U'][j]['e']), method='spearman'):.2f}", fontsize=10)
plt.tight_layout(); plt.savefig(FIG / "synthetic.png", bbox_inches="tight"); plt.show()
""")
md(r"""
Слева – истинный граф, в центре – граф матрёшки (зелёные – верные дуги, оранжевые – перевёрнутые, красные – лишние, серые
пунктирные – пропущенные). Справа – абдукция: восстановленный шум узла с наибольшим числом родителей против истинного;
точки лежат на монотонной кривой – экзогенная переменная восстановлена с точностью до монотонного преобразования.
""")

md(r"""
## 3. Sachs: процесс внешнего EM
853 клетки. Граф меняется на M-шаге только если $S$ растёт; если ходов нет – остановка.
""")
code(r"""
T17 = sachs_truth("dag17")
t0 = time.time(); So = matryoshka_em(load_sachs()); print(f"{time.time() - t0:.1f} с, внешних итераций: {len(So['history']) - 1}")
h = pd.DataFrame([{k: v for k, v in r.items() if k != "G"} for r in So["history"]])
display(h)
G = So["graphs"][1:]
fig, axes = plt.subplots(1, len(G) + 1, figsize=(4.2 * (len(G) + 1), 4.4))
axes[0].plot(h.outer, h.score_per_row, "o-"); axes[0].set_xlabel("внешняя итерация"); axes[0].set_title("S на строку", fontsize=10)
for k, (ax, g) in enumerate(zip(axes[1:], G)):
    draw_graph(g, SACHS_VARS, T17, ax, f"после M-шага {k + 1}", SACHS_POS)
plt.tight_layout(); plt.savefig(FIG / "sachs_em.png", bbox_inches="tight"); plt.show()
""")
md(r"""
Таблица – история внешнего EM: на первом M-шаге $S$ растёт (10 ходов – все рёбра добавлены за одну итерацию), на втором
ходов нет – остановка. На рисунке – $S$ на строку и граф после каждого M-шага, цвета относительно DAG Sachs из 17 дуг.
""")

md(r"""
## 4. Sachs: апостериор E-шага
Абдукция даёт для каждой пары вероятность связи $q(z_{ij})=q(i\to j)+q(j\to i)$ и вероятность направления
$q(o_{ij})=q(i\to j)/q(z_{ij})$ при остальном графе. По ним фаза 3 (ЦЛП) выбирает наиболее вероятный DAG.
""")
code(r"""
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
for ax, M, t in zip(axes, [So["Pz"], So["Pz"] * So["Po"], T17], ["q(z): связь есть", "q(i → j) = q(z)·q(o)", "эталон: DAG Sachs (17 дуг)"]):
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(11)); ax.set_xticklabels(SACHS_VARS, rotation=90, fontsize=7)
    ax.set_yticks(range(11)); ax.set_yticklabels(SACHS_VARS, fontsize=7); ax.set_title(t, fontsize=10)
plt.colorbar(im, ax=axes, shrink=0.8)
plt.savefig(FIG / "sachs_posterior.png", bbox_inches="tight"); plt.show()
""")
md(r"""
Строка – родитель, столбец – ребёнок. Апостериор почти бинарен: при 853 строках BIC-апостериор концентрируется на моде,
поэтому ЦЛП выбирает те же 10 дуг, что и последний M-шаг. Найдены блок plcg–PIP2–PIP3 и связи PKC → p38, pjnk и PKA → p44/42, akt;
каскад Raf → Mek → Erk виден слабее всего – его связи на наблюдениях Sachs почти не проявляются.
""")

md(r"""
## 5. Sachs: сравнение с альтернативными методами
Все методы получают одни и те же 853 клетки. Эталон – DAG Sachs et al. из 17 дуг (рис. 3 статьи, форма bnlearn) и, для
проверки, консенсусный граф из 18 рёбер (CausalDiscoveryToolbox, содержит цикл).
""")
code(r"""
if RECOMPUTE:
    subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py")], check=True, cwd=ROOT)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "baselines.py")], check=True, cwd=ROOT)
bs = json.loads((RES / "baselines_sachs.json").read_text())
ms = pd.read_csv(RES / "matryoshka_sachs.csv", index_col=[0, 1])
sachs = {}
for ref in ("dag17", "consensus18"):
    t = pd.DataFrame({k: v[ref] for k, v in bs.items()}).T[C]
    t.loc["матрёшка (без обучения)"] = ms.loc[(ref, "final (ILP)"), C]
    sachs[ref] = t.astype(float).sort_values("shd")
display(sachs["dag17"])
print("эталон – консенсус из 18 рёбер:"); display(sachs["consensus18"])
fig, axes = plt.subplots(1, 4, figsize=(19, 5))
draw_graph(T17, SACHS_VARS, None, axes[0], "эталон: DAG Sachs et al. (17 дуг)", SACHS_POS)
draw_graph(So["adj"], SACHS_VARS, T17, axes[1], "матрёшка", SACHS_POS)
draw_graph(np.array(bs["GES"]["adj"]), SACHS_VARS, T17, axes[2], "GES", SACHS_POS)
draw_graph(np.array(bs["NOTEARS"]["adj"]), SACHS_VARS, T17, axes[3], "NOTEARS", SACHS_POS)
plt.tight_layout(); plt.savefig(FIG / "sachs_graphs.png", bbox_inches="tight"); plt.show()
""")
md(r"""
Матрёшка – лучший метод на Sachs по обоим эталонам: SHD 12 против 13.5 у GES и 14–15 у остальных, F1 0.44 против
0.17–0.29, полнота вдвое выше при той же точности (0.60). Из 10 найденных рёбер 6 верны, 3 перевёрнуты, лишнее одно.
GES и NOTEARS осторожнее (5–7 рёбер) и почти не ориентируют: у GES часть рёбер неориентирована (класс эквивалентности),
NOTEARS линеен. Петлевой трансформер ЛР 4 обучен на физических семействах и на Sachs не переносится.
""")

md(r"""
## 6. Коллекция: 30 тестовых моделей
Те же модели для всех методов; матрёшка не обучена ни на одной модели коллекции, петлевой трансформер ЛР 4 обучен на
семействах коллекции (кроме `bio`).
""")
code(r"""
mc = pd.read_csv(RES / "matryoshka_collection.csv"); fin = mc[mc.stage == "final (ILP)"]
b = pd.read_csv(RES / "baselines_collection.csv")
col = pd.concat([fin[C].mean().rename("матрёшка (без обучения)").to_frame().T, b.groupby("method")[C].mean()]).sort_values("f1", ascending=False)
display(col)
orient = pd.read_csv(RES / "matryoshka_orientation.csv")
print(f"доля верных направлений на истинных рёбрах: {orient.ok.mean():.2f}; "
      f"внешний EM остановился сам на {(fin.outer < 10).sum()} из {len(fin)} моделей, итераций в среднем {fin.outer.mean():.1f}")
grp = lambda df: df.groupby(np.where(df.family == "bio", "bio", "физика и случайные"))[["shd", "f1"]].mean()
fam = pd.concat({"матрёшка": grp(fin), **{m: grp(b[b.method == m]) for m in ["loop transformer (lab 4)", "PC", "GES"]}}, axis=1)
display(fam)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
for a, m in zip(ax, ["f1", "shd"]):
    col[m].plot.barh(ax=a, color=[COLORS["blue"] if "матрёшка" in i else COLORS["gray"] for i in col.index]); a.invert_yaxis(); a.set_title(m.upper(), fontsize=10)
plt.tight_layout(); plt.savefig(FIG / "collection.png", bbox_inches="tight"); plt.show()
""")
md(r"""
По F1 матрёшка лучше всех, включая обученный на этих семействах петлевой трансформер. По SHD – нет: на почти
детерминированных физических семействах модель «аддитивный шум» нарушена, и метод ставит лишние рёбра (≈ 17 рёбер на
модель). На биологоподобном семействе `bio`, ближайшем к Sachs, – F1 ≈ 0.78 при SHD 4, лучше всех методов.
""")

md(r"""
## 7. Graphical highlights
""")
code(r"""
fig = plt.figure(figsize=(17, 4.6))
gs = fig.add_gridspec(1, 4, width_ratios=[0.8, 1.1, 1.1, 1.1])
ax0 = fig.add_subplot(gs[0]); ax0.plot(h.outer, h.score_per_row, "o-", color=COLORS["blue"])
ax0.set_title("абдукция ↔ интервенция:\nS (на строку) по итерациям EM", fontsize=9); ax0.set_xlabel("итерация")
ax1 = fig.add_subplot(gs[1]); draw_graph(So["adj"], SACHS_VARS, T17, ax1, "Sachs: матрёшка, SHD 12", SACHS_POS)
ax2 = fig.add_subplot(gs[2]); s17 = sachs["dag17"].drop("random DAG")
s17["shd"].plot.barh(ax=ax2, color=[COLORS["blue"] if "матрёшка" in i else COLORS["gray"] for i in s17.index]); ax2.invert_yaxis()
ax2.set_title("Sachs: SHD до DAG из 17 дуг (меньше – лучше)", fontsize=9)
ax3 = fig.add_subplot(gs[3]); c2 = col.drop("random DAG")
c2["f1"].plot.barh(ax=ax3, color=[COLORS["blue"] if "матрёшка" in i else COLORS["gray"] for i in c2.index]); ax3.invert_yaxis()
ax3.set_title("коллекция, 30 тестовых моделей: F1", fontsize=9)
plt.tight_layout(); plt.savefig(FIG / "highlight.png", dpi=160, bbox_inches="tight"); plt.show()
""")
md(r"""
Слева – функционал внешнего EM на Sachs растёт и останавливается; затем граф Sachs (зелёные – верные дуги); SHD всех
методов на Sachs – матрёшка лучшая; справа – F1 на коллекции: матрёшка без обучения лучше всех.
""")

md(r"""
## 8. Выводы
""")
code(r"""
m17 = sachs["dag17"]
print(f"Sachs: SHD {m17.loc['матрёшка (без обучения)', 'shd']:.0f}, F1 {m17.loc['матрёшка (без обучения)', 'f1']:.2f} – лучший метод "
      f"(GES: SHD {m17.loc['GES', 'shd']:.1f}, F1 {m17.loc['GES', 'f1']:.2f}; NOTEARS: {m17.loc['NOTEARS', 'shd']:.0f}; PC: {m17.loc['PC', 'shd']:.0f}).")
print(f"Коллекция: F1 {fin.f1.mean():.2f} (лучший), SHD {fin.shd.mean():.1f}, направления {orient.ok.mean():.2f}; "
      f"петлевой трансформер ЛР 4: F1 {col.loc['loop transformer (lab 4)', 'f1']:.2f}, SHD {col.loc['loop transformer (lab 4)', 'shd']:.1f}.")
print(f"Абдукция экзогенных на синтетике: |ρ_s| = {rec[~rec.root].rho_resid.mean():.2f} (узлы с родителями), {rec[rec.root].rho_resid.mean():.2f} (корни).")
print("Ничего не обучалось; S монотонен, внешний EM останавливается сам.")
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "matryoshka_sachs.ipynb"
nbf.write(nb, out)
print("written", out)
