# Part B: mask control, paired bootstrap over test sequences

Difference in accuracy (b − a as written); per-sequence accuracy averaged over the seeds both models share, then sequences resampled 2,000× with common.stats.paired_bootstrap.

| comparison                                                    | test set   |       diff |    n |   resamples |   seeds |    ci95_lo |   ci95_hi |
|:--------------------------------------------------------------|:-----------|-----------:|-----:|------------:|--------:|-----------:|----------:|
| [dense K4 mixed + W=64 at test] − [trained window K4 near]    | K4 near    | -0.0001628 | 1024 |        2000 |       3 | -0.0004069 | 0         |
| [dense K4 mixed + W=64 at test] − [trained window K4 near]    | K4 far     |  0.000651  | 1024 |        2000 |       3 | -0.002116  | 0.003499  |
| [dense K4 mixed + W=64 at test] − [trained window K4 near]    | K4 mixed   |  0.001872  | 1024 |        2000 |       3 | -0.0008952 | 0.004722  |
| [dense K8 mixed + W=64 at test] − [trained window K8 near]    | K8 near    |  0         | 1024 |        2000 |       3 |  0         | 0         |
| [dense K8 mixed + W=64 at test] − [trained window K8 near]    | K8 far     |  0.001261  | 1024 |        2000 |       3 | -0.000651  | 0.003296  |
| [dense K8 mixed + W=64 at test] − [trained window K8 near]    | K8 mixed   |  4.069e-05 | 1024 |        2000 |       3 | -0.001831  | 0.001912  |
| [dense K16 mixed + W=64 at test] − [trained window K16 mixed] | K16 near   |  0.3124    | 1024 |        2000 |       3 |  0.3102    | 0.3146    |
| [dense K16 mixed + W=64 at test] − [trained window K16 mixed] | K16 far    |  0.0001424 | 1024 |        2000 |       3 | -0.001343  | 0.001587  |
| [dense K16 mixed + W=64 at test] − [trained window K16 mixed] | K16 mixed  |  0.05831   | 1024 |        2000 |       3 |  0.05513   | 0.0614    |
| [dense K16 near + W=64 at test] − [trained window K16 near]   | K16 near   |  2.035e-05 | 1024 |        2000 |       3 |  0         | 6.104e-05 |
| [dense K16 near + W=64 at test] − [trained window K16 near]   | K16 far    | -0.0001424 | 1024 |        2000 |       3 | -0.001424  | 0.001099  |
| [dense K16 near + W=64 at test] − [trained window K16 near]   | K16 mixed  | -0.0002035 | 1024 |        2000 |       3 | -0.001363  | 0.0009562 |
