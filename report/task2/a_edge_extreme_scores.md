# Part A: extreme-score stability (float64 reference)

| case                      | dtype   | variant                        |   max_abs_true_score | naive_softmax_finite   | status      |   out_max_abs | out_finite   | grads_finite   |
|:--------------------------|:--------|:-------------------------------|---------------------:|:-----------------------|:------------|--------------:|:-------------|:---------------|
| extreme_scores_c30        | float32 | dense                          |         4463         | False                  | ok          |     0.0005639 | True         | True           |
| extreme_scores_c30        | float32 | tiled                          |         4463         | False                  | ok          |     0.0005639 | True         | True           |
| extreme_scores_c30        | float32 | tiled_autograd                 |         4463         | False                  | ok          |     0.0005639 | True         | True           |
| extreme_scores_c30        | float32 | sdpa_default                   |         4463         | False                  | ok          |     0.0006062 | True         | True           |
| extreme_scores_c30        | float32 | sdpa_force_math                |         4463         | False                  | ok          |     0.0005639 | True         | True           |
| extreme_scores_c30        | float32 | sdpa_force_flash_attention     |         4463         | False                  | unsupported |   nan         |              |                |
| extreme_scores_c30        | float32 | sdpa_force_efficient_attention |         4463         | False                  | ok          |     0.0006062 | True         | True           |
| extreme_scores_c30        | float32 | sdpa_force_cudnn_attention     |         4463         | False                  | unsupported |   nan         |              |                |
| extreme_scores_c30        | float32 | dense_fp32scores               |         4463         | False                  | ok          |     0.0005639 | True         | True           |
| extreme_scores_c30        | float32 | tiled_fp32scores               |         4463         | False                  | ok          |     0.0005639 | True         | True           |
| extreme_scores_c30        | float16 | dense                          |         4463         | False                  | ok          |     1.296     | True         | True           |
| extreme_scores_c30        | float16 | tiled                          |         4463         | False                  | ok          |     1.297     | True         | True           |
| extreme_scores_c30        | float16 | tiled_autograd                 |         4463         | False                  | ok          |     1.297     | True         | True           |
| extreme_scores_c30        | float16 | sdpa_default                   |         4463         | False                  | ok          |     0.001002  | True         | True           |
| extreme_scores_c30        | float16 | sdpa_force_math                |         4463         | False                  | ok          |     0.0009665 | True         | True           |
| extreme_scores_c30        | float16 | sdpa_force_flash_attention     |         4463         | False                  | unsupported |   nan         |              |                |
| extreme_scores_c30        | float16 | sdpa_force_efficient_attention |         4463         | False                  | ok          |     0.001002  | True         | True           |
| extreme_scores_c30        | float16 | sdpa_force_cudnn_attention     |         4463         | False                  | unsupported |   nan         |              |                |
| extreme_scores_c30        | float16 | dense_fp32scores               |         4463         | False                  | ok          |     0.001712  | True         | True           |
| extreme_scores_c30        | float16 | tiled_fp32scores               |         4463         | False                  | ok          |     0.001767  | True         | True           |
| scores_near_fp16_max_c100 | float32 | dense                          |            4.958e+04 | False                  | ok          |     0.002738  | True         | True           |
| scores_near_fp16_max_c100 | float32 | tiled                          |            4.958e+04 | False                  | ok          |     0.002738  | True         | True           |
| scores_near_fp16_max_c100 | float32 | tiled_autograd                 |            4.958e+04 | False                  | ok          |     0.002738  | True         | True           |
| scores_near_fp16_max_c100 | float32 | sdpa_default                   |            4.958e+04 | False                  | ok          |     0.002254  | True         | True           |
| scores_near_fp16_max_c100 | float32 | sdpa_force_math                |            4.958e+04 | False                  | ok          |     0.002738  | True         | True           |
| scores_near_fp16_max_c100 | float32 | sdpa_force_flash_attention     |            4.958e+04 | False                  | unsupported |   nan         |              |                |
| scores_near_fp16_max_c100 | float32 | sdpa_force_efficient_attention |            4.958e+04 | False                  | ok          |     0.002254  | True         | True           |
| scores_near_fp16_max_c100 | float32 | sdpa_force_cudnn_attention     |            4.958e+04 | False                  | unsupported |   nan         |              |                |
| scores_near_fp16_max_c100 | float32 | dense_fp32scores               |            4.958e+04 | False                  | ok          |     0.002738  | True         | True           |
| scores_near_fp16_max_c100 | float32 | tiled_fp32scores               |            4.958e+04 | False                  | ok          |     0.002738  | True         | True           |
| scores_near_fp16_max_c100 | float16 | dense                          |            4.958e+04 | False                  | ok          |     1.889     | True         | True           |
| scores_near_fp16_max_c100 | float16 | tiled                          |            4.958e+04 | False                  | ok          |     1.889     | True         | True           |
| scores_near_fp16_max_c100 | float16 | tiled_autograd                 |            4.958e+04 | False                  | ok          |     1.889     | True         | True           |
| scores_near_fp16_max_c100 | float16 | sdpa_default                   |            4.958e+04 | False                  | ok          |     0.001488  | True         | True           |
| scores_near_fp16_max_c100 | float16 | sdpa_force_math                |            4.958e+04 | False                  | ok          |     0.001766  | True         | True           |
| scores_near_fp16_max_c100 | float16 | sdpa_force_flash_attention     |            4.958e+04 | False                  | unsupported |   nan         |              |                |
| scores_near_fp16_max_c100 | float16 | sdpa_force_efficient_attention |            4.958e+04 | False                  | ok          |     0.001488  | True         | True           |
| scores_near_fp16_max_c100 | float16 | sdpa_force_cudnn_attention     |            4.958e+04 | False                  | unsupported |   nan         |              |                |
| scores_near_fp16_max_c100 | float16 | dense_fp32scores               |            4.958e+04 | False                  | ok          |     0.001534  | True         | True           |
| scores_near_fp16_max_c100 | float16 | tiled_fp32scores               |            4.958e+04 | False                  | ok          |     0.001769  | True         | True           |
