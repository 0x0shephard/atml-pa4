# Part C1: full-precision cache reference validation

| check                                          |     value |
|:-----------------------------------------------|----------:|
| prompts                                        | 180       |
| split vs full: max |Δlogit| (max over prompts) |   0.3203  |
| split vs full: median of max |Δlogit|          |   0.1057  |
| split vs full: argmax agreement (mean)         |   0.9987  |
| within tolerance rate                          |   0.9944  |
| tolerance                                      |   0.25    |
| HF generate() match rate                       |   1       |
| keep-100% eviction path match rate             |   1       |
| keep-100% post-prefill max |Δlogit|            |   0.01562 |
| keep-100% |ΔNLL| max                           |   0       |
| all reference logits finite                    |   1       |
