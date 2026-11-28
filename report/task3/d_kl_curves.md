# Per-update training KL (forward KL, mean over the update's teacher-scored tokens)

| run             |   updates |   tokens |   first_kl |   last_kl |   mean_kl_last10 |   max_grad_norm |   skipped |
|:----------------|----------:|---------:|-----------:|----------:|-----------------:|----------------:|----------:|
| offpolicy_s6304 |       157 |    40000 |     0.2479 |    0.15   |           0.1113 |           1.082 |         0 |
| offpolicy_s6305 |       157 |    40000 |     0.2479 |    0.1517 |           0.1105 |           1.085 |         0 |
| onpolicy_s6304  |       157 |    40000 |     0.2161 |    0.1207 |           0.1859 |           2.254 |         1 |
| onpolicy_s6305  |       157 |    40000 |     0.2804 |    0.2035 |           0.1903 |           1.717 |         1 |
