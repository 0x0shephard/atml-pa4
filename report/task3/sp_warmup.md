# Warm-up (cold first call vs second call, 16 tokens; excluded from benchmark numbers)

| setup                                | call                          |   total_s |   prefill_s |   draft_s |   verify_s |   target_forward_s |
|:-------------------------------------|:------------------------------|----------:|------------:|----------:|-----------:|-------------------:|
| setup_offpolicy_s6305+onpolicy_s6304 | target_only_call0             |    0.8561 |     0.1984  |  nan      |   nan      |             0.6005 |
| setup_offpolicy_s6305+onpolicy_s6304 | spec|offpolicy_s6305|g2|call0 |    0.6226 |     0.07292 |    0.3204 |     0.2052 |           nan      |
| setup_offpolicy_s6305+onpolicy_s6304 | spec|offpolicy_s6305|g4|call0 |    0.6471 |     0.07197 |    0.4347 |     0.1358 |           nan      |
| setup_offpolicy_s6305+onpolicy_s6304 | spec|onpolicy_s6304|g2|call0  |    0.6397 |     0.07515 |    0.3524 |     0.2055 |           nan      |
| setup_offpolicy_s6305+onpolicy_s6304 | spec|onpolicy_s6304|g4|call0  |    0.6364 |     0.0766  |    0.4207 |     0.1345 |           nan      |
| setup_offpolicy_s6305+onpolicy_s6304 | target_only_call1             |    0.6007 |     0.03962 |  nan      |   nan      |             0.5548 |
| setup_offpolicy_s6305+onpolicy_s6304 | spec|offpolicy_s6305|g2|call1 |    0.5964 |     0.07346 |    0.3128 |     0.204  |           nan      |
| setup_offpolicy_s6305+onpolicy_s6304 | spec|offpolicy_s6305|g4|call1 |    0.6066 |     0.07621 |    0.3867 |     0.1393 |           nan      |
| setup_offpolicy_s6305+onpolicy_s6304 | spec|onpolicy_s6304|g2|call1  |    0.5945 |     0.07349 |    0.3138 |     0.2009 |           nan      |
| setup_offpolicy_s6305+onpolicy_s6304 | spec|onpolicy_s6304|g4|call1  |    0.5758 |     0.07461 |    0.3626 |     0.1344 |           nan      |
| setup_onpolicy_s6305                 | target_only_call0             |    0.8792 |     0.2028  |  nan      |   nan      |             0.6186 |
| setup_onpolicy_s6305                 | spec|onpolicy_s6305|g2|call0  |    0.6214 |     0.07345 |    0.3204 |     0.2045 |           nan      |
| setup_onpolicy_s6305                 | spec|onpolicy_s6305|g4|call0  |    0.6346 |     0.07259 |    0.4212 |     0.1365 |           nan      |
| setup_onpolicy_s6305                 | target_only_call1             |    0.6132 |     0.04032 |  nan      |   nan      |             0.5667 |
| setup_onpolicy_s6305                 | spec|onpolicy_s6305|g2|call1  |    0.5976 |     0.07766 |    0.315  |     0.1986 |           nan      |
| setup_onpolicy_s6305                 | spec|onpolicy_s6305|g4|call1  |    0.5752 |     0.07452 |    0.3621 |     0.1343 |           nan      |
| setup_original+offpolicy_s6304       | target_only_call0             |    0.8798 |     0.1915  |  nan      |   nan      |             0.6253 |
| setup_original+offpolicy_s6304       | spec|original|g2|call0        |    0.5906 |     0.07112 |    0.3022 |     0.1957 |           nan      |
| setup_original+offpolicy_s6304       | spec|original|g4|call0        |    0.7785 |     0.07153 |    0.541  |     0.1605 |           nan      |
| setup_original+offpolicy_s6304       | spec|offpolicy_s6304|g2|call0 |    0.559  |     0.06971 |    0.2947 |     0.1889 |           nan      |
| setup_original+offpolicy_s6304       | spec|offpolicy_s6304|g4|call0 |    0.5484 |     0.0689  |    0.3482 |     0.1276 |           nan      |
| setup_original+offpolicy_s6304       | target_only_call1             |    0.5812 |     0.03868 |  nan      |   nan      |             0.5365 |
| setup_original+offpolicy_s6304       | spec|original|g2|call1        |    0.5643 |     0.0706  |    0.2957 |     0.1918 |           nan      |
| setup_original+offpolicy_s6304       | spec|original|g4|call1        |    0.5466 |     0.07239 |    0.3446 |     0.1257 |           nan      |
| setup_original+offpolicy_s6304       | spec|offpolicy_s6304|g2|call1 |    0.557  |     0.06885 |    0.2943 |     0.1884 |           nan      |
| setup_original+offpolicy_s6304       | spec|offpolicy_s6304|g4|call1 |    0.5464 |     0.06968 |    0.3451 |     0.1278 |           nan      |
