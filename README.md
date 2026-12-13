# «Матрёшка»: EM внутри EM — восстановление причинной модели по наблюдениям без обучения

Восстановление структурной причинной модели $X_j = f_j(X_{\mathrm{pa}(j)}) + E_j$ по выборке наблюдений: граф, механизмы
$f_j$ и экзогенные переменные. Метод **не обучается** — всё оценивается по самой выборке, как в обычном EM-алгоритме.

| уровень | E-шаг | M-шаг |
|:--|:--|:--|
| внешний (граф) | **фаза 1, абдукция**: экзогенные $\hat U$ и апостериор пары $q(\text{нет}, i\to j, j\to i)\propto e^{S}$ | **фаза 2, интервенция**: смена конфигурации пары, только если $S$ растёт и без циклов |
| внутренний (узел) | ответственности компонент смеси шума | $\pi,\mu,\sigma$ смеси |

**Фаза 3** — ЦЛП по $q$: наиболее вероятный DAG. $S$ — BIC с точным числом степеней свободы гребневой регрессии на
случайных признаках Фурье; шум — смесь трёх гауссиан. $S$ монотонен, процедура конечна.

## Результаты

Sachs et al. (2005), 853 наблюдения, эталон — DAG из 17 дуг:

| метод | SHD ↓ | F1 | рёбер |
|:--|--:|--:|--:|
| **матрёшка (без обучения)** | **12** | **0.44** | 10 |
| GES | 13.5 | 0.29 | 7 |
| NOTEARS | 14 | 0.27 | 5 |
| PC | 15 | 0.17 | 6 |
| петлевой трансформер ЛР 4 (обучен) | 15 | 0.18 | 5 |

Коллекция ЛР 4, 30 тестовых моделей: F1 0.55 (лучший; петлевой трансформер 0.46, PC и GES 0.36), SHD 12.4.
Синтетические SCM с известным шумом: граф без ошибок, восстановленный шум коррелирует с истинным на 0.96–1.00.

```python
from matryoshka.data import load_sachs
from matryoshka.em import matryoshka_em
out = matryoshka_em(load_sachs())      # ≈ 1 с
out["adj"]                              # DAG, adj[i, j] = 1 ⇔ i → j
out["U"]                                # восстановленные экзогенные переменные
```

Основные файлы:

* **`report/matryoshka.pdf`** (исходник `report/matryoshka.tex`, `xelatex`) — постановка, альтернативы, функционал, три
  фазы, сходимость, эксперимент;
* **`notebooks/matryoshka_sachs.ipynb`** — внутренний EM, синтетика, процесс EM и сравнение на Sachs, коллекция.

## Структура

| путь | содержимое |
|:--|:--|
| `matryoshka/em.py` | метод: внутренний EM смеси (`gmm_em`), механизмы (`NodeFitter`), абдукция, интервенция, `nested_em`, `matryoshka_em` |
| `matryoshka/prediction.py` | фаза 3: ЦЛП с ленивыми ограничениями на циклы |
| `matryoshka/data.py` | данные Sachs и эталоны, тестовые модели коллекции ЛР 4 и семейство `bio`, синтетика с известным шумом |
| `matryoshka/metrics.py` | SHD, F1; PC, GES, NOTEARS, случайный DAG |
| `matryoshka/plotting.py` | рисование графов |
| `scripts/evaluate.py` | матрёшка на Sachs, коллекции и синтетике → `results/matryoshka_*.csv`, `reconstruction.csv` |
| `scripts/baselines.py` | альтернативные методы на Sachs и коллекции → `results/baselines_*` |
| `tools/build_notebook.py`, `tools/report_tables.py` | сборка ноутбука, таблицы отчёта |
| `tests/test_matryoshka.py` | 15 тестов (`python -m pytest -q`, ≈ 1 с) |
| `data/sachs/` | Sachs et al. (2005), файлы CausalDiscoveryToolbox |
| `results/` | результаты; `lab4_loop_v3.pt` — петлевой трансформер ЛР 4 (базовый метод) |
| `ai/AI_USAGE.md` | промпты, контекст и решения, принятые ИИ |

## Запуск

```bash
pip install numpy scipy pandas networkx matplotlib causal-learn nbformat jupyter pytest
pip install -e .
python -m pytest -q
python scripts/evaluate.py                     # ≈ 10 мин
python scripts/baselines.py                    # ≈ 35 мин
python tools/build_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/matryoshka_sachs.ipynb
python tools/report_tables.py && cd report && xelatex matryoshka.tex && xelatex matryoshka.tex
```

Метод и Sachs работают без других пакетов. Тестовые модели коллекции и петлевой трансформер требуют пакетов
лабораторных работ (соседние папки в `~/fad`): `fourth lab` (`scmformer`), `rlc_project/RLC.lab` (`rlcfreq`),
`euler-quadrants-lab` (`euler_lab`): `pip install -e "../fourth lab" -e ../rlc_project/RLC.lab -e ../euler-quadrants-lab`.
