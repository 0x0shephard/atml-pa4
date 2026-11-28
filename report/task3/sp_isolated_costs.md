# Isolated decode costs at several context lengths

| setup                                |   context_tokens |   target_step_ms |   target_verify_g2_ms |   target_verify_g4_ms | draft           |   draft_step_ms |      c |   v_g2 |   v_g4 |
|:-------------------------------------|-----------------:|-----------------:|----------------------:|----------------------:|:----------------|----------------:|-------:|-------:|-------:|
| setup_offpolicy_s6305+onpolicy_s6304 |               47 |            33.57 |                 33.17 |                 33.06 | offpolicy_s6305 |           28.19 | 0.8397 | 0.9881 | 0.985  |
| setup_offpolicy_s6305+onpolicy_s6304 |               47 |            33.57 |                 33.17 |                 33.06 | onpolicy_s6304  |           28.06 | 0.8359 | 0.9881 | 0.985  |
| setup_offpolicy_s6305+onpolicy_s6304 |               57 |            35.69 |                 32.4  |                 32.76 | offpolicy_s6305 |           27.72 | 0.7767 | 0.9079 | 0.9179 |
| setup_offpolicy_s6305+onpolicy_s6304 |               57 |            35.69 |                 32.4  |                 32.76 | onpolicy_s6304  |           27.79 | 0.7788 | 0.9079 | 0.9179 |
| setup_offpolicy_s6305+onpolicy_s6304 |              151 |            33.85 |                 32.5  |                 31.48 | offpolicy_s6305 |           27.03 | 0.7986 | 0.9602 | 0.93   |
| setup_offpolicy_s6305+onpolicy_s6304 |              151 |            33.85 |                 32.5  |                 31.48 | onpolicy_s6304  |           27.84 | 0.8224 | 0.9602 | 0.93   |
| setup_offpolicy_s6305+onpolicy_s6304 |              256 |            33.09 |                 32.12 |                 32.19 | offpolicy_s6305 |           28.54 | 0.8625 | 0.9705 | 0.9727 |
| setup_offpolicy_s6305+onpolicy_s6304 |              256 |            33.09 |                 32.12 |                 32.19 | onpolicy_s6304  |           29.01 | 0.8766 | 0.9705 | 0.9727 |
| setup_offpolicy_s6305+onpolicy_s6304 |              512 |            34.76 |                 32.49 |                 33    | offpolicy_s6305 |           28.95 | 0.8328 | 0.9347 | 0.9494 |
| setup_offpolicy_s6305+onpolicy_s6304 |              512 |            34.76 |                 32.49 |                 33    | onpolicy_s6304  |           29.08 | 0.8366 | 0.9347 | 0.9494 |
| setup_onpolicy_s6305                 |               47 |            33.97 |                 32.92 |                 34.89 | onpolicy_s6305  |           28.52 | 0.8396 | 0.969  | 1.027  |
| setup_onpolicy_s6305                 |               57 |            34.02 |                 32.65 |                 32.22 | onpolicy_s6305  |           28.52 | 0.8384 | 0.9597 | 0.9471 |
| setup_onpolicy_s6305                 |              151 |            33.4  |                 32.52 |                 32    | onpolicy_s6305  |           30.31 | 0.9075 | 0.9734 | 0.9579 |
| setup_onpolicy_s6305                 |              256 |            35.09 |                 34.01 |                 34.15 | onpolicy_s6305  |           29.18 | 0.8314 | 0.9692 | 0.9733 |
| setup_onpolicy_s6305                 |              512 |            35.36 |                 33.57 |                 33.25 | onpolicy_s6305  |           29.81 | 0.8429 | 0.9494 | 0.9402 |
| setup_original+offpolicy_s6304       |               47 |            32.42 |                 30.53 |                 31.17 | original        |           27.96 | 0.8625 | 0.9419 | 0.9617 |
| setup_original+offpolicy_s6304       |               47 |            32.42 |                 30.53 |                 31.17 | offpolicy_s6304 |           27.72 | 0.8551 | 0.9419 | 0.9617 |
| setup_original+offpolicy_s6304       |               57 |            31.96 |                 31.42 |                 31.72 | original        |           28.36 | 0.8873 | 0.9829 | 0.9924 |
| setup_original+offpolicy_s6304       |               57 |            31.96 |                 31.42 |                 31.72 | offpolicy_s6304 |           29.48 | 0.9225 | 0.9829 | 0.9924 |
| setup_original+offpolicy_s6304       |              151 |            33.63 |                 31.54 |                 31.39 | original        |           29.22 | 0.8687 | 0.9379 | 0.9333 |
| setup_original+offpolicy_s6304       |              151 |            33.63 |                 31.54 |                 31.39 | offpolicy_s6304 |           27.94 | 0.8309 | 0.9379 | 0.9333 |
| setup_original+offpolicy_s6304       |              256 |            31.76 |                 30.79 |                 30.68 | original        |           26.94 | 0.8482 | 0.9696 | 0.9662 |
| setup_original+offpolicy_s6304       |              256 |            31.76 |                 30.79 |                 30.68 | offpolicy_s6304 |           26.77 | 0.8428 | 0.9696 | 0.9662 |
| setup_original+offpolicy_s6304       |              512 |            31.56 |                 32.7  |                 32.25 | original        |           28.03 | 0.8879 | 1.036  | 1.022  |
| setup_original+offpolicy_s6304       |              512 |            31.56 |                 32.7  |                 32.25 | offpolicy_s6304 |           27.78 | 0.8801 | 1.036  | 1.022  |
