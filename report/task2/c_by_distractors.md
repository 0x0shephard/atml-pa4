# Part C: results by distractor count

|   distractors | policy             |   n |   exact |   exact_given_ref_correct |   nll_sum_mean |   kl_post_prefill_mean |   evidence_retained_mean_layers |
|--------------:|:-------------------|----:|--------:|--------------------------:|---------------:|-----------------------:|--------------------------------:|
|             0 | fp16_full          |  60 |  1      |                    1      |         0.0041 |                 0      |                        nan      |
|             0 | evict_sink_recent  |  60 |  0.3333 |                    0.3333 |         8.637  |                 1.732  |                          0.3333 |
|             0 | evict_qaware       |  60 |  1      |                    1      |         0.0043 |                 0.0001 |                          0.9621 |
|             0 | int4_tokenwise     |  60 |  0      |                    0      |        21.94   |                 5.523  |                        nan      |
|             0 | int4_kivi          |  60 |  1      |                    1      |         0.0084 |                 0.0019 |                        nan      |
|             0 | hybrid_qaware_int2 |  60 |  1      |                    1      |         0.0034 |                 0.0002 |                          0.9411 |
|             2 | fp16_full          |  60 |  1      |                    1      |         0.0053 |                 0      |                        nan      |
|             2 | evict_sink_recent  |  60 |  0.3333 |                    0.3333 |         8.618  |                 1.729  |                          0.3333 |
|             2 | evict_qaware       |  60 |  1      |                    1      |         0.0041 |                 0.0014 |                          0.958  |
|             2 | int4_tokenwise     |  60 |  0      |                    0      |        21.46   |                 5.444  |                        nan      |
|             2 | int4_kivi          |  60 |  1      |                    1      |         0.007  |                 0.0033 |                        nan      |
|             2 | hybrid_qaware_int2 |  60 |  1      |                    1      |         0.0142 |                 0.0058 |                          0.9253 |
|             8 | fp16_full          |  60 |  1      |                    1      |         0.0055 |                 0      |                        nan      |
|             8 | evict_sink_recent  |  60 |  0.3333 |                    0.3333 |        10.24   |                 2.834  |                          0.3333 |
|             8 | evict_qaware       |  60 |  1      |                    1      |         0.0061 |                 0.0006 |                          0.9462 |
|             8 | int4_tokenwise     |  60 |  0      |                    0      |        21.98   |                 5.805  |                        nan      |
|             8 | int4_kivi          |  60 |  1      |                    1      |         0.0092 |                 0.0018 |                        nan      |
|             8 | hybrid_qaware_int2 |  60 |  0.9833 |                    0.9833 |         0.0659 |                 0.0073 |                          0.8812 |
