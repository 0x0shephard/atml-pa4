# Target-vs-speculative distributional-consistency check (prompt-paired)

Per prompt: mean target entropy and mean original-draft TV over saved positions ≤ 64, and the full sampled response length (cap 192); difference = bank b − bank a, bootstrap over 120 prompts. The provided teacher bank uses repetition_penalty 1.0 (see README), so teacher, target_own and exact_spec_original_gamma4 all sample the target law.

| bank_a     | bank_b                     | statistic                  |   mean_diff_b_minus_a |      ci_lo |      ci_hi |   prompts | ci_covers_0   | role                                  |
|:-----------|:---------------------------|:---------------------------|----------------------:|-----------:|-----------:|----------:|:--------------|:--------------------------------------|
| target_own | exact_spec_original_gamma4 | target_entropy             |              0.002499 |  -0.05094  |   0.05341  |       120 | True          | consistency control (same target law) |
| target_own | exact_spec_original_gamma4 | original_tv                |              0.00194  |  -0.01028  |   0.01516  |       120 | True          | consistency control (same target law) |
| target_own | exact_spec_original_gamma4 | response_length            |              0.6      |  -5.95     |   7.159    |       120 | True          | consistency control (same target law) |
| target_own | exact_spec_original_gamma4 | eos_before_192_rate (a, b) |              0.01667  | nan        | nan        |       120 |               | a=0.617, b=0.633                      |
| teacher    | exact_spec_original_gamma4 | target_entropy             |             -0.009644 |  -0.05511  |   0.03486  |       120 | True          | consistency control (same target law) |
| teacher    | exact_spec_original_gamma4 | original_tv                |             -0.006251 |  -0.01775  |   0.004828 |       120 | True          | consistency control (same target law) |
| teacher    | exact_spec_original_gamma4 | response_length            |              0.475    |  -6.143    |   6.533    |       120 | True          | consistency control (same target law) |
| teacher    | exact_spec_original_gamma4 | eos_before_192_rate (a, b) |              0.025    | nan        | nan        |       120 |               | a=0.608, b=0.633                      |
| teacher    | target_own                 | target_entropy             |             -0.01214  |  -0.07004  |   0.04527  |       120 | True          | consistency control (same target law) |
| teacher    | target_own                 | original_tv                |             -0.008191 |  -0.02118  |   0.00463  |       120 | True          | consistency control (same target law) |
| teacher    | target_own                 | response_length            |             -0.125    |  -7.558    |   7.377    |       120 | True          | consistency control (same target law) |
| teacher    | target_own                 | eos_before_192_rate (a, b) |              0.008333 | nan        | nan        |       120 |               | a=0.608, b=0.617                      |
| teacher    | original_draft             | target_entropy             |              0.1035   |   0.03526  |   0.1825   |       120 | False         | positive control (should differ)      |
| teacher    | original_draft             | original_tv                |              0.01175  |  -0.000705 |   0.02437  |       120 | True          | positive control (should differ)      |
| teacher    | original_draft             | response_length            |              7.9      |  -0.659    |  17.4      |       120 | True          | positive control (should differ)      |
| teacher    | original_draft             | eos_before_192_rate (a, b) |             -0.05833  | nan        | nan        |       120 |               | a=0.608, b=0.550                      |
