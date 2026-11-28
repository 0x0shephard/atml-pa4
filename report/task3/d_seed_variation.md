# Training-seed variation (6304 vs 6305) per method

| measure                                                   | method    |   s6304 |   s6305 |   seed_mean |   half_range | source                         |
|:----------------------------------------------------------|:----------|--------:|--------:|------------:|-------------:|:-------------------------------|
| training KL, mean of last 10 updates [nats]               | offpolicy |  0.1113 |  0.1105 |      0.1109 |    0.0003799 | distill curve                  |
| training KL, mean of last 10 updates [nats]               | onpolicy  |  0.1859 |  0.1903 |      0.1881 |    0.00219   | distill curve                  |
| teacher bank: forward KL(p‖q) [nats]                      | offpolicy |  0.1486 |  0.1497 |      0.1492 |    0.0005323 | align/summary.json tables.bank |
| teacher bank: forward KL(p‖q) [nats]                      | onpolicy  |  0.1556 |  0.1525 |      0.1541 |    0.001598  | align/summary.json tables.bank |
| teacher bank: expected acceptance 1−TV                    | offpolicy |  0.8874 |  0.887  |      0.8872 |    0.0001876 | align/summary.json tables.bank |
| teacher bank: expected acceptance 1−TV                    | onpolicy  |  0.8788 |  0.882  |      0.8804 |    0.001606  | align/summary.json tables.bank |
| target_own bank: forward KL(p‖q) [nats]                   | offpolicy |  0.1594 |  0.1582 |      0.1588 |    0.0006049 | align/summary.json tables.bank |
| target_own bank: forward KL(p‖q) [nats]                   | onpolicy  |  0.1639 |  0.1616 |      0.1628 |    0.00113   | align/summary.json tables.bank |
| target_own bank: expected acceptance 1−TV                 | offpolicy |  0.8881 |  0.8881 |      0.8881 |    1.707e-06 | align/summary.json tables.bank |
| target_own bank: expected acceptance 1−TV                 | onpolicy  |  0.8789 |  0.8814 |      0.8801 |    0.001272  | align/summary.json tables.bank |
| exact_spec_original_gamma4 bank: forward KL(p‖q) [nats]   | offpolicy |  0.1479 |  0.147  |      0.1474 |    0.0004506 | align/summary.json tables.bank |
| exact_spec_original_gamma4 bank: forward KL(p‖q) [nats]   | onpolicy  |  0.1523 |  0.1512 |      0.1517 |    0.0005964 | align/summary.json tables.bank |
| exact_spec_original_gamma4 bank: expected acceptance 1−TV | offpolicy |  0.8939 |  0.8935 |      0.8937 |    0.0001909 | align/summary.json tables.bank |
| exact_spec_original_gamma4 bank: expected acceptance 1−TV | onpolicy  |  0.8862 |  0.8882 |      0.8872 |    0.0009971 | align/summary.json tables.bank |
| speculative γ=2: accepted/examined                        | offpolicy |  0.883  |  0.8776 |      0.8803 |    0.002697  | spec_final conditions          |
| speculative γ=2: accepted/examined                        | onpolicy  |  0.8681 |  0.8704 |      0.8692 |    0.001119  | spec_final conditions          |
| speculative γ=2: measured speedup                         | offpolicy |  0.9859 |  0.9723 |      0.9791 |    0.006791  | spec_final conditions          |
| speculative γ=2: measured speedup                         | onpolicy  |  0.9596 |  0.9676 |      0.9636 |    0.004026  | spec_final conditions          |
| speculative γ=4: accepted/examined                        | offpolicy |  0.877  |  0.8718 |      0.8744 |    0.002601  | spec_final conditions          |
| speculative γ=4: accepted/examined                        | onpolicy  |  0.8694 |  0.8716 |      0.8705 |    0.001059  | spec_final conditions          |
| speculative γ=4: measured speedup                         | offpolicy |  0.8802 |  0.8664 |      0.8733 |    0.006912  | spec_final conditions          |
| speculative γ=4: measured speedup                         | onpolicy  |  0.8632 |  0.8627 |      0.8629 |    0.0002576 | spec_final conditions          |
| standalone GSM8K math: accuracy                           | offpolicy |  0.3417 |  0.3333 |      0.3375 |    0.004167  | quality                        |
| standalone GSM8K math: accuracy                           | onpolicy  |  0.175  |  0.2167 |      0.1958 |    0.02083   | quality                        |
| standalone familiar extraction: format_compliance         | offpolicy |  0.3333 |  0.3333 |      0.3333 |    0         | quality                        |
| standalone familiar extraction: format_compliance         | onpolicy  |  0.3333 |  0.3333 |      0.3333 |    0         | quality                        |
| standalone held-out extraction: format_compliance         | offpolicy |  0.85   |  0.85   |      0.85   |    0         | quality                        |
| standalone held-out extraction: format_compliance         | onpolicy  |  0.8333 |  0.85   |      0.8417 |    0.008333  | quality                        |
