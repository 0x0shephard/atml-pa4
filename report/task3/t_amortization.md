# Amortized training-cost break-even using measured per-request savings

Saving = mean per-prompt latency of the baseline − of the trained draft's speculative run (64-token EOS-aware requests; negative = slowdown). vs_target_only uses the condition's own adjacent target-only runs; vs_original_draft uses the original draft's speculative runs at the same γ. Training seconds = teacher scoring + student rollout + backward/update + merge + the full teacher pool for off-policy runs (CSV adds the pool shared by the two seeds). break-even requests = training seconds / saving per request; none = no positive saving.

| draft           |   gamma | baseline          |   training_seconds |   mean_saving_ms_per_request | break_even_requests   | status                                              |
|:----------------|--------:|:------------------|-------------------:|-----------------------------:|:----------------------|:----------------------------------------------------|
| offpolicy_s6304 |       2 | vs_target_only    |               1616 |                      -50.39  | none                  | slower than baseline: training cost never recovered |
| offpolicy_s6304 |       2 | vs_original_draft |               1616 |                       54.86  | 29,458                | recovered after break_even_requests                 |
| offpolicy_s6304 |       4 | vs_target_only    |               1616 |                     -229.9   | none                  | slower than baseline: training cost never recovered |
| offpolicy_s6304 |       4 | vs_original_draft |               1616 |                       96.28  | 16,784                | recovered after break_even_requests                 |
| offpolicy_s6305 |       2 | vs_target_only    |               1621 |                      -66.82  | none                  | slower than baseline: training cost never recovered |
| offpolicy_s6305 |       2 | vs_original_draft |               1621 |                        5.348 | 303,144               | recovered after break_even_requests                 |
| offpolicy_s6305 |       4 | vs_target_only    |               1621 |                     -258.4   | none                  | slower than baseline: training cost never recovered |
| offpolicy_s6305 |       4 | vs_original_draft |               1621 |                       30.69  | 52,818                | recovered after break_even_requests                 |
| onpolicy_s6304  |       2 | vs_target_only    |               2170 |                      -60.21  | none                  | slower than baseline: training cost never recovered |
| onpolicy_s6304  |       2 | vs_original_draft |               2170 |                        8.267 | 262,562               | recovered after break_even_requests                 |
| onpolicy_s6304  |       4 | vs_target_only    |               2170 |                     -250     | none                  | slower than baseline: training cost never recovered |
| onpolicy_s6304  |       4 | vs_original_draft |               2170 |                       50.7   | 42,807                | recovered after break_even_requests                 |
| onpolicy_s6305  |       2 | vs_target_only    |               2154 |                      -46.83  | none                  | slower than baseline: training cost never recovered |
| onpolicy_s6305  |       2 | vs_original_draft |               2154 |                       -9.161 | none                  | slower than baseline: training cost never recovered |
| onpolicy_s6305  |       4 | vs_target_only    |               2154 |                     -280.7   | none                  | slower than baseline: training cost never recovered |
| onpolicy_s6305  |       4 | vs_original_draft |               2154 |                      -20.95  | none                  | slower than baseline: training cost never recovered |
