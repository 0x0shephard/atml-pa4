# Part C: results by evidence position

| position   | policy             |   n |   exact |   exact_given_ref_correct |   nll_sum_mean |   kl_post_prefill_mean |   evidence_retained_mean_layers |
|:-----------|:-------------------|----:|--------:|--------------------------:|---------------:|-----------------------:|--------------------------------:|
| end        | fp16_full          |  60 |  1      |                    1      |         0.0039 |                 0      |                        nan      |
| end        | evict_sink_recent  |  60 |  1      |                    1      |         0.0011 |                 0.016  |                          1      |
| end        | evict_qaware       |  60 |  1      |                    1      |         0.0029 |                 0.0008 |                          0.9934 |
| end        | int4_tokenwise     |  60 |  0      |                    0      |        22.21   |                 5.503  |                        nan      |
| end        | int4_kivi          |  60 |  1      |                    1      |         0.0063 |                 0.0016 |                        nan      |
| end        | hybrid_qaware_int2 |  60 |  1      |                    1      |         0.012  |                 0.0058 |                          0.9613 |
| middle     | fp16_full          |  60 |  1      |                    1      |         0.008  |                 0      |                        nan      |
| middle     | evict_sink_recent  |  60 |  0      |                    0      |        13.64   |                 3.155  |                          0      |
| middle     | evict_qaware       |  60 |  1      |                    1      |         0.0086 |                 0.0013 |                          0.9365 |
| middle     | int4_tokenwise     |  60 |  0      |                    0      |        21.23   |                 5.477  |                        nan      |
| middle     | int4_kivi          |  60 |  1      |                    1      |         0.0122 |                 0.0041 |                        nan      |
| middle     | hybrid_qaware_int2 |  60 |  0.9833 |                    0.9833 |         0.0689 |                 0.0074 |                          0.8832 |
| start      | fp16_full          |  60 |  1      |                    1      |         0.003  |                 0      |                        nan      |
| start      | evict_sink_recent  |  60 |  0      |                    0      |        13.85   |                 3.123  |                          0      |
| start      | evict_qaware       |  60 |  1      |                    1      |         0.003  |                 0      |                          0.9364 |
| start      | int4_tokenwise     |  60 |  0      |                    0      |        21.95   |                 5.793  |                        nan      |
| start      | int4_kivi          |  60 |  1      |                    1      |         0.0061 |                 0.0015 |                        nan      |
| start      | hybrid_qaware_int2 |  60 |  1      |                    1      |         0.0027 |                 0.0001 |                          0.9032 |
