"""matryoshka – causal discovery from observational data by a nested EM; nothing is trained.

em          the method: outer EM over the graph (abduction = E-step, intervention = M-step),
            inner EM for the mixture noise of every mechanism
prediction  phase 3: ILP – the most probable DAG given the pair posteriors of the E-step
data        Sachs et al. (2005), test models of the lab-4 collection, synthetic SCMs with known noise
metrics     SHD, precision / recall / F1; baselines PC, GES, NOTEARS, random DAG
plotting    graph drawing
"""
__version__ = "1.0.0"
