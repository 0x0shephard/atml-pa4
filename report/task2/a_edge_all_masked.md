# Part A: all-masked rows behaviour

| case                  | dtype   | variant        | status   | masked_rows_all_zero   | masked_rows_nan   | other_rows_finite   | grads_finite   |   dq_masked_rows_absmax |   max_abs_vs_dense_other_rows |
|:----------------------|:--------|:---------------|:---------|:-----------------------|:------------------|:--------------------|:---------------|------------------------:|------------------------------:|
| all_masked_rows_10_19 | float32 | dense          |          | True                   | False             | True                | True           |                       0 |                   nan         |
| all_masked_rows_10_19 | float32 | tiled          |          | True                   | False             | True                | True           |                       0 |                     4.768e-07 |
| all_masked_rows_10_19 | float32 | tiled_autograd |          | True                   | False             | True                | True           |                       0 |                     4.768e-07 |
| all_masked_rows_10_19 | float32 | sdpa_default   |          | True                   | False             | True                | True           |                       0 |                     7.153e-07 |
| all_masked_rows_10_19 | float16 | dense          |          | True                   | False             | True                | True           |                       0 |                   nan         |
| all_masked_rows_10_19 | float16 | tiled          |          | True                   | False             | True                | True           |                       0 |                     0.001953  |
| all_masked_rows_10_19 | float16 | tiled_autograd |          | True                   | False             | True                | True           |                       0 |                     0.001953  |
| all_masked_rows_10_19 | float16 | sdpa_default   |          | True                   | False             | True                | True           |                       0 |                     0.001953  |
