# Part C: results by context length

|   target_tokens | policy             |   n |   exact |   exact_given_ref_correct |   nll_sum_mean |   kl_post_prefill_mean |   evidence_retained_mean_layers |
|----------------:|:-------------------|----:|--------:|--------------------------:|---------------:|-----------------------:|--------------------------------:|
|            2048 | fp16_full          |  90 |  1      |                    1      |         0.0053 |                 0      |                        nan      |
|            2048 | evict_sink_recent  |  90 |  0.3333 |                    0.3333 |         9.135  |                 2.079  |                          0.3333 |
|            2048 | evict_qaware       |  90 |  1      |                    1      |         0.0055 |                 0.0005 |                          0.949  |
|            2048 | int4_tokenwise     |  90 |  0      |                    0      |        22.72   |                 5.638  |                        nan      |
|            2048 | int4_kivi          |  90 |  1      |                    1      |         0.009  |                 0.0018 |                        nan      |
|            2048 | hybrid_qaware_int2 |  90 |  0.9889 |                    0.9889 |         0.0455 |                 0.005  |                          0.8972 |
|            4096 | fp16_full          |  90 |  1      |                    1      |         0.0047 |                 0      |                        nan      |
|            4096 | evict_sink_recent  |  90 |  0.3333 |                    0.3333 |         9.193  |                 2.118  |                          0.3333 |
|            4096 | evict_qaware       |  90 |  1      |                    1      |         0.0042 |                 0.0009 |                          0.9618 |
|            4096 | int4_tokenwise     |  90 |  0      |                    0      |        20.87   |                 5.544  |                        nan      |
|            4096 | int4_kivi          |  90 |  1      |                    1      |         0.0074 |                 0.003  |                        nan      |
|            4096 | hybrid_qaware_int2 |  90 |  1      |                    1      |         0.0102 |                 0.0039 |                          0.9345 |
