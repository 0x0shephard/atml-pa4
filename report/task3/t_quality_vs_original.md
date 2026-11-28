# Standalone quality: trained draft − original (paired bootstrap over prompts)

| draft           | workload   | metric                                               |   diff_vs_original |    ci_lo |    ci_hi |   prompts |   resamples | excludes_0   |
|:----------------|:-----------|:-----------------------------------------------------|-------------------:|---------:|---------:|----------:|------------:|:-------------|
| offpolicy_s6304 | math       | accuracy (math) / strict-format correct (extraction) |           -0.04167 | -0.1333  |  0.05833 |        60 |        2000 | False        |
| offpolicy_s6304 | familiar   | accuracy (math) / strict-format correct (extraction) |            0.03333 | -0.03333 |  0.1333  |        30 |        2000 | False        |
| offpolicy_s6304 | heldout    | accuracy (math) / strict-format correct (extraction) |            0       | -0.1     |  0.1     |        30 |        2000 | False        |
| offpolicy_s6305 | math       | accuracy (math) / strict-format correct (extraction) |           -0.05    | -0.1583  |  0.05833 |        60 |        2000 | False        |
| offpolicy_s6305 | familiar   | accuracy (math) / strict-format correct (extraction) |            0.03333 | -0.03333 |  0.1333  |        30 |        2000 | False        |
| offpolicy_s6305 | heldout    | accuracy (math) / strict-format correct (extraction) |            0       | -0.08333 |  0.08333 |        30 |        2000 | False        |
| onpolicy_s6304  | math       | accuracy (math) / strict-format correct (extraction) |           -0.2083  | -0.3083  | -0.1083  |        60 |        2000 | True         |
| onpolicy_s6304  | familiar   | accuracy (math) / strict-format correct (extraction) |            0.03333 | -0.03333 |  0.1333  |        30 |        2000 | False        |
| onpolicy_s6304  | heldout    | accuracy (math) / strict-format correct (extraction) |            0       | -0.08333 |  0.08333 |        30 |        2000 | False        |
| onpolicy_s6305  | math       | accuracy (math) / strict-format correct (extraction) |           -0.1667  | -0.2583  | -0.06667 |        60 |        2000 | True         |
| onpolicy_s6305  | familiar   | accuracy (math) / strict-format correct (extraction) |            0.03333 | -0.03333 |  0.1333  |        30 |        2000 | False        |
| onpolicy_s6305  | heldout    | accuracy (math) / strict-format correct (extraction) |           -0.01667 | -0.1     |  0.06667 |        30 |        2000 | False        |
