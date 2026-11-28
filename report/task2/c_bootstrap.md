# Part C: paired bootstrap 95% CIs for principal method differences

Difference = mean(b) − mean(a) over prompts, resampling prompts 2000× (paired: both methods on the same prompts). exact_given_ref_correct restricts to prompts the FP16 reference answered correctly. KL pairs against FP16 are omitted because the FP16 KL is 0 by definition.

| metric                           | a                                  | b                                  |   n_prompts | diff [95% CI]                       | ci_excludes_0   |
|:---------------------------------|:-----------------------------------|:-----------------------------------|------------:|:------------------------------------|:----------------|
| exact                            | FP16 reference                     | Sink+recent (FP16 eviction)        |         180 | -0.6667 [-0.7333, -0.5944]          | True            |
| exact_given_ref_correct          | FP16 reference                     | Sink+recent (FP16 eviction)        |         180 | -0.6667 [-0.7333, -0.5944]          | True            |
| nll_sum                          | FP16 reference                     | Sink+recent (FP16 eviction)        |         180 | 9.159 [8.147, 10.15]                | True            |
| exact                            | FP16 reference                     | Question-aware (FP16 eviction)     |         180 | 0 [0, 0]                            | False           |
| exact_given_ref_correct          | FP16 reference                     | Question-aware (FP16 eviction)     |         180 | 0 [0, 0]                            | False           |
| nll_sum                          | FP16 reference                     | Question-aware (FP16 eviction)     |         180 | -0.0001266 [-0.0009856, 0.0008872]  | False           |
| exact                            | FP16 reference                     | INT4 token-wise K/V                |         180 | -1 [-1, -1]                         | True            |
| exact_given_ref_correct          | FP16 reference                     | INT4 token-wise K/V                |         180 | -1 [-1, -1]                         | True            |
| nll_sum                          | FP16 reference                     | INT4 token-wise K/V                |         180 | 21.79 [21.14, 22.44]                | True            |
| exact                            | FP16 reference                     | INT4 channel-wise K / token-wise V |         180 | 0 [0, 0]                            | False           |
| exact_given_ref_correct          | FP16 reference                     | INT4 channel-wise K / token-wise V |         180 | 0 [0, 0]                            | False           |
| nll_sum                          | FP16 reference                     | INT4 channel-wise K / token-wise V |         180 | 0.003256 [0.002041, 0.004681]       | True            |
| exact                            | FP16 reference                     | Hybrid: q-aware FP16 + INT2        |         180 | -0.005556 [-0.01667, 0]             | False           |
| exact_given_ref_correct          | FP16 reference                     | Hybrid: q-aware FP16 + INT2        |         180 | -0.005556 [-0.01667, 0]             | False           |
| nll_sum                          | FP16 reference                     | Hybrid: q-aware FP16 + INT2        |         180 | 0.02289 [0.002312, 0.06097]         | True            |
| exact                            | Sink+recent (FP16 eviction)        | Question-aware (FP16 eviction)     |         180 | 0.6667 [0.5944, 0.7333]             | True            |
| exact_given_ref_correct          | Sink+recent (FP16 eviction)        | Question-aware (FP16 eviction)     |         180 | 0.6667 [0.5944, 0.7333]             | True            |
| nll_sum                          | Sink+recent (FP16 eviction)        | Question-aware (FP16 eviction)     |         180 | -9.159 [-10.15, -8.147]             | True            |
| kl_post_prefill_from_fp16        | Sink+recent (FP16 eviction)        | Question-aware (FP16 eviction)     |         180 | -2.097 [-2.368, -1.824]             | True            |
| kl_teacher_forced_mean_from_fp16 | Sink+recent (FP16 eviction)        | Question-aware (FP16 eviction)     |         180 | -1.526 [-1.691, -1.357]             | True            |
| exact                            | INT4 token-wise K/V                | INT4 channel-wise K / token-wise V |         180 | 1 [1, 1]                            | True            |
| exact_given_ref_correct          | INT4 token-wise K/V                | INT4 channel-wise K / token-wise V |         180 | 1 [1, 1]                            | True            |
| nll_sum                          | INT4 token-wise K/V                | INT4 channel-wise K / token-wise V |         180 | -21.79 [-22.44, -21.14]             | True            |
| kl_post_prefill_from_fp16        | INT4 token-wise K/V                | INT4 channel-wise K / token-wise V |         180 | -5.588 [-5.825, -5.337]             | True            |
| kl_teacher_forced_mean_from_fp16 | INT4 token-wise K/V                | INT4 channel-wise K / token-wise V |         180 | -6.637 [-6.766, -6.499]             | True            |
| exact                            | Question-aware (FP16 eviction)     | Hybrid: q-aware FP16 + INT2        |         180 | -0.005556 [-0.01667, 0]             | False           |
| exact_given_ref_correct          | Question-aware (FP16 eviction)     | Hybrid: q-aware FP16 + INT2        |         180 | -0.005556 [-0.01667, 0]             | False           |
| nll_sum                          | Question-aware (FP16 eviction)     | Hybrid: q-aware FP16 + INT2        |         180 | 0.02302 [0.002307, 0.06146]         | True            |
| kl_post_prefill_from_fp16        | Question-aware (FP16 eviction)     | Hybrid: q-aware FP16 + INT2        |         180 | 0.003729 [0.0008291, 0.007871]      | True            |
| kl_teacher_forced_mean_from_fp16 | Question-aware (FP16 eviction)     | Hybrid: q-aware FP16 + INT2        |         180 | 0.003377 [0.0001887, 0.00942]       | True            |
| exact                            | INT4 channel-wise K / token-wise V | Hybrid: q-aware FP16 + INT2        |         180 | -0.005556 [-0.01667, 0]             | False           |
| exact_given_ref_correct          | INT4 channel-wise K / token-wise V | Hybrid: q-aware FP16 + INT2        |         180 | -0.005556 [-0.01667, 0]             | False           |
| nll_sum                          | INT4 channel-wise K / token-wise V | Hybrid: q-aware FP16 + INT2        |         180 | 0.01964 [-0.0008552, 0.05744]       | False           |
| kl_post_prefill_from_fp16        | INT4 channel-wise K / token-wise V | Hybrid: q-aware FP16 + INT2        |         180 | 0.002057 [-0.001031, 0.006508]      | False           |
| kl_teacher_forced_mean_from_fp16 | INT4 channel-wise K / token-wise V | Hybrid: q-aware FP16 + INT2        |         180 | 0.003169 [-6.946e-05, 0.009282]     | False           |
| exact                            | INT4 channel-wise K / token-wise V | Question-aware (FP16 eviction)     |         180 | 0 [0, 0]                            | False           |
| exact_given_ref_correct          | INT4 channel-wise K / token-wise V | Question-aware (FP16 eviction)     |         180 | 0 [0, 0]                            | False           |
| nll_sum                          | INT4 channel-wise K / token-wise V | Question-aware (FP16 eviction)     |         180 | -0.003382 [-0.004532, -0.002208]    | True            |
| kl_post_prefill_from_fp16        | INT4 channel-wise K / token-wise V | Question-aware (FP16 eviction)     |         180 | -0.001672 [-0.002571, -0.0008844]   | True            |
| kl_teacher_forced_mean_from_fp16 | INT4 channel-wise K / token-wise V | Question-aware (FP16 eviction)     |         180 | -0.0002071 [-0.0003461, -7.664e-05] | True            |
