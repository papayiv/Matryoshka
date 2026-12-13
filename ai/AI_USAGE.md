# Использование ИИ

Требование 5 задания: фрагменты, сформированные с помощью ИИ, приводятся с описанием промптов, скиллов и контекста.

## Инструмент и контекст

* Модель: Claude (Anthropic), сеанс в приложении Claude с облачной рабочей средой (Linux, 2 ядра CPU, без GPU),
  доступ к папкам `~/fad/calc_experiment` и `~/fad/fourth lab` компьютера автора через мост настольного приложения.
* Контекст проекта: документ проекта `lab4_plan.md` (история лабораторной работы 4), файлы
  `calc_experiment/plan_model.txt` (идея метода, текст автора) и `calc_experiment/Вычислительный_эксперимент_2026_FDA.pdf`
  (требования к эксперименту), код `scmformer` из `fourth lab`.
* Скиллы: не использовались (чтение/запись файлов, оболочка, веб-поиск).
* Веб-поиск: один запрос — список дуг 17-дугового DAG Sachs et al. в bnlearn (слайды M. Scutari, useR! 2013).
* Данные Sachs: `cyto_full_data.csv`, `cyto_full_target.csv` из колеса `cdt-0.6.0` (PyPI, CausalDiscoveryToolbox, MIT).

## Ход работы

Метод получен за несколько итераций диалога (промпты ниже). Промежуточные варианты — сеть внимания (Perceiver), обученная на
коллекции ЛР 4, вариационный VAE-SCM, аналитические тесты с априором внимания, версия с данными вмешательств — уступили
итоговому вложенному EM и в эту папку не вошли (они сохранены в `~/fad/calc_experiment`). Итоговая версия — без обучения,
по наблюдениям: на Sachs она лучше всех рассмотренных методов; данные вмешательств на Sachs её результат не улучшили.

## Промпт (дословно)

> We have only one step left. See the folder calc_experiment. It contain the plan.txt and pdf file with requirements. I am
> trying to adapt my Perceiver idea, which has shown itself as good method for adversarial topic from possible. Use our
> collection and make calculus experiment. I have created good architecture, which will converge due to properties of
> EM-algorithm. It will be good. Just keep in mind: 1) we need VAE for recreating X_i=f(pa(X_i), U-exogeus parts) connections
> from exogennus variables 2) minimize exogennus recreating difference(wasserstein distance maybe) and maximizing graph
> likelihood. This "matreshka" will do it through three parts: Abduction -> Intervention -> Prediction of SCM with ILP. And I
> think that it would be better to try without do-statistics.
> You could also bring causal impact from Judea Pearl D_KL(before do intervention || after do intervention) to prove
> correctness of VAE in the M-step of Intervention phase. I hope, that you understand.
>
> In the end I guess we should test our model on the Sahs dataset(download it). And get two main files aside of others
> neccessary for module.
>
> 1) pdf in tex-format just about three phases of training on the same language as plan and task_description
> 2) notebook with training process and testing on sahs dataset

## Уточнение автора (второй промпт, дословно)

> I see the problem. You misunderstood me. Phase 1 give expected probabilities of existence NOT oriented edge between nodes.
> Only after that Phase 2 through EM algorithm revisits both latent variables. Maybe you could use variational EM algorithm
> instead of classic one. Just fix "matryoshka"

## Третий промпт (дословно)

> Maybe we could measure quality of exogennus reconstruction with SUM-PRODUCT algorithm? Also you should know that in
> Variational AutoEncoder Encoder and Decoder networks should be consisted from multiple linear layers with activation
> function between them - otherwise we won't be able to emulate nonlinear parent dependencies. Do you think, that you
> could repair model?
>
> Take your best and make final effort. If you won't be able to increase gain after this - I will rearrange my
> theoretical assumptions list

## Четвёртый и пятый промпты (дословно)

> Which are the weakest parts in architecture?

> Ok, maybe we really should more rely on analitical methods rather than attention mask here. Bring it in and realise all improvements.

## Шестой и седьмой промпты (дословно)

> So we can't do really anything

> Ok, do the first. So we ought to add do-statistics...

## Последние промпты (дословно)

> make final version with do-statistics and, maybe, analytical variation of abduction phase(with replacement of attention mask). I guess the ideal method doesn't need to be trained at all! Like native EM-algorithm, which is unsupervised. And think about EM algorithm from 2 parts: E-step and M-step from E and M steps. Matryoshka is because there is EM-algorithm inside of other EM algorithm. Make the best

> Which one is the best on Sachs?

> Oh yeah! We did it! Final version of matryoshka is the best on Sachs dataset! This was the main goal. Add final pdf about architecture and notebook according to task_description. Congratulations. I guess this is the time, when we can call the job done

> Create folder calc_experiment_final and fill it with files only mentioning matryoshka with observations(no do-interventions, cause it shown itself not as the best method), comparing with other algorithms on Sahs. No need of previous versions of this architecture. Just remove extra files and change remaining to concentrate only on useful architecture

## Что сделано ИИ

Весь код пакета `matryoshka/`, тесты, скрипты, сборщик ноутбука и текст отчёта написаны ИИ по идее автора
(`plan_model.txt`: три фазы — абдукция, интервенция, предсказание ЦЛП; EM внутри EM). Решения, принятые ИИ, а не автором
(обоснование — в отчёте):

* шум механизма — смесь $K=3$ гауссиан (внутренний EM), экзогенная переменная — компонента смеси и стандартизованный шум;
* механизм — гребневая регрессия на линейных членах и 50 случайных признаках Фурье, $\lambda=10^{-2}n$;
* единый функционал — BIC с точным числом эффективных степеней свободы гребневой регрессии (без подбираемой цены ребра);
* внешний E-шаг — апостериор трёх конфигураций каждой пары $q\propto e^S$ (лапласово приближение); внешний M-шаг — жадные
  ходы по парам, принимаемые только при росте $S$ (вместо полного перебора графов);
* фаза 3 — ЦЛП с ленивыми ограничениями на циклы (как `edge_ilp_graph` ЛР 4);
* данные Sachs возвращаются в интервал округления до 3 значащих цифр (иначе совпадающие значения дают пики в остатках);
* 17-дуговой DAG Sachs как основной эталон (консенсус CDT из 18 рёбер содержит цикл).

Переиспользуется без изменений: генераторы коллекции `scmformer` (ЛР 4) и пакеты ЛР 1–3 (`rlcfreq`, `euler_lab`) — для
тестовых моделей; обученный петлевой трансформер ЛР 4 (`results/lab4_loop_v3.pt`) — как базовый метод сравнения.
