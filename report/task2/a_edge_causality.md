# Part A: causality check (perturb K/V after t0)

| dtype   |    L | variant                        |   t0 |   max_abs_change_rows_le_t0 |   max_abs_change_rows_gt_t0 | status      | error                                    |
|:--------|-----:|:-------------------------------|-----:|----------------------------:|----------------------------:|:------------|:-----------------------------------------|
| float32 |  256 | dense                          |  128 |                           0 |                       20.66 | nan         | nan                                      |
| float32 |  256 | tiled                          |  128 |                           0 |                       20.66 | nan         | nan                                      |
| float32 |  256 | tiled_autograd                 |  128 |                           0 |                       20.66 | nan         | nan                                      |
| float32 |  256 | sdpa_default                   |  128 |                           0 |                       20.66 | nan         | nan                                      |
| float32 |  256 | sdpa_force_math                |  128 |                           0 |                       20.66 | nan         | nan                                      |
| float32 |  256 | sdpa_force_flash_attention     |  nan |                         nan |                      nan    | unsupported | No available kernel. Aborting execution. |
| float32 |  256 | sdpa_force_efficient_attention |  128 |                           0 |                       20.66 | nan         | nan                                      |
| float32 |  256 | sdpa_force_cudnn_attention     |  nan |                         nan |                      nan    | unsupported | No available kernel. Aborting execution. |
| float32 | 1024 | dense                          |  512 |                           0 |                       20.88 | nan         | nan                                      |
| float32 | 1024 | tiled                          |  512 |                           0 |                       20.88 | nan         | nan                                      |
| float32 | 1024 | tiled_autograd                 |  512 |                           0 |                       20.88 | nan         | nan                                      |
| float32 | 1024 | sdpa_default                   |  512 |                           0 |                       20.88 | nan         | nan                                      |
| float32 | 1024 | sdpa_force_math                |  512 |                           0 |                       20.88 | nan         | nan                                      |
| float32 | 1024 | sdpa_force_flash_attention     |  nan |                         nan |                      nan    | unsupported | No available kernel. Aborting execution. |
| float32 | 1024 | sdpa_force_efficient_attention |  512 |                           0 |                       20.88 | nan         | nan                                      |
| float32 | 1024 | sdpa_force_cudnn_attention     |  nan |                         nan |                      nan    | unsupported | No available kernel. Aborting execution. |
| float16 |  256 | dense                          |  128 |                           0 |                       20.66 | nan         | nan                                      |
| float16 |  256 | tiled                          |  128 |                           0 |                       20.66 | nan         | nan                                      |
| float16 |  256 | tiled_autograd                 |  128 |                           0 |                       20.66 | nan         | nan                                      |
| float16 |  256 | sdpa_default                   |  128 |                           0 |                       20.66 | nan         | nan                                      |
| float16 |  256 | sdpa_force_math                |  128 |                           0 |                       20.66 | nan         | nan                                      |
| float16 |  256 | sdpa_force_flash_attention     |  nan |                         nan |                      nan    | unsupported | No available kernel. Aborting execution. |
| float16 |  256 | sdpa_force_efficient_attention |  128 |                           0 |                       20.66 | nan         | nan                                      |
| float16 |  256 | sdpa_force_cudnn_attention     |  nan |                         nan |                      nan    | unsupported | No available kernel. Aborting execution. |
| float16 | 1024 | dense                          |  512 |                           0 |                       20.86 | nan         | nan                                      |
| float16 | 1024 | tiled                          |  512 |                           0 |                       20.86 | nan         | nan                                      |
| float16 | 1024 | tiled_autograd                 |  512 |                           0 |                       20.86 | nan         | nan                                      |
| float16 | 1024 | sdpa_default                   |  512 |                           0 |                       20.86 | nan         | nan                                      |
| float16 | 1024 | sdpa_force_math                |  512 |                           0 |                       20.86 | nan         | nan                                      |
| float16 | 1024 | sdpa_force_flash_attention     |  nan |                         nan |                      nan    | unsupported | No available kernel. Aborting execution. |
| float16 | 1024 | sdpa_force_efficient_attention |  512 |                           0 |                       20.86 | nan         | nan                                      |
| float16 | 1024 | sdpa_force_cudnn_attention     |  nan |                         nan |                      nan    | unsupported | No available kernel. Aborting execution. |
