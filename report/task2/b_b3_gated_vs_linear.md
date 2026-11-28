# Part B3: gated linear attention vs ELU+1 linear comparator

Intervention: selective write-gated ELU+1 linear attention. Prediction stated before evaluation: "write gating reduces interference from filler tokens, so K=16 mixed accuracy should exceed the ungated ELU+1 linear model at matched state". Comparator: linear (ELU+1) at K=16 mixed, same seeds. Extra parameters: 1032 (0.22% of baseline). Persistent state bytes per layer: 16896 (comparator 16896). Selection rule: none: fixed design, no hyperparameter search; any choice would use the development file only. Bootstrap CI (K=16 only, the training load) resamples test sequences (seed-averaged per-sequence accuracy) with common.stats.paired_bootstrap.

| test set   | linear (comparator)   | gated (B3)    | gated − linear (per-seed paired)   |   seeds paired | bootstrap diff [95% CI] over sequences   |
|:-----------|:----------------------|:--------------|:-----------------------------------|---------------:|:-----------------------------------------|
| K4 near    | 0.251 ± 0.003         | 0.250 ± 0.007 | -0.000 ± 0.010                     |              3 | -                                        |
| K4 far     | 0.248 ± 0.001         | 0.250 ± 0.003 | 0.002 ± 0.004                      |              3 | -                                        |
| K4 mixed   | 0.250 ± 0.001         | 0.249 ± 0.002 | -0.000 ± 0.002                     |              3 | -                                        |
| K8 near    | 0.129 ± 0.003         | 0.125 ± 0.001 | -0.004 ± 0.003                     |              3 | -                                        |
| K8 far     | 0.125 ± 0.000         | 0.125 ± 0.001 | -0.000 ± 0.001                     |              3 | -                                        |
| K8 mixed   | 0.125 ± 0.000         | 0.126 ± 0.001 | 0.001 ± 0.001                      |              3 | -                                        |
| K16 near   | 0.066 ± 0.001         | 0.063 ± 0.002 | -0.002 ± 0.001                     |              3 | -0.002 [-0.005, 0.000] (n=1024)          |
| K16 far    | 0.063 ± 0.003         | 0.064 ± 0.002 | 0.001 ± 0.003                      |              3 | 0.001 [-0.002, 0.004] (n=1024)           |
| K16 mixed  | 0.063 ± 0.001         | 0.062 ± 0.001 | -0.001 ± 0.001                     |              3 | -0.001 [-0.003, 0.002] (n=1024)          |
