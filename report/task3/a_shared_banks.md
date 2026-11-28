# Common-prefix alignment on the shared prefix banks (token-weighted means)

Every draft is evaluated on the same saved prefix IDs of each bank (positions 1-192, course position rule); p = target at temperature 1, full 151,936-token vocabulary, FP32.

| bank                       | draft           |   n_prefixes |    fkl |    rkl |     tv |   greedy_agree |   accept | bank_type   |
|:---------------------------|:----------------|-------------:|-------:|-------:|-------:|---------------:|---------:|:------------|
| exact_spec_original_gamma4 | original        |         3487 | 0.1805 | 0.1989 | 0.1128 |         0.8973 |   0.8872 | shared      |
| exact_spec_original_gamma4 | offpolicy_s6304 |         3487 | 0.1479 | 0.1901 | 0.1061 |         0.9019 |   0.8939 | shared      |
| exact_spec_original_gamma4 | offpolicy_s6305 |         3487 | 0.147  | 0.1912 | 0.1065 |         0.9022 |   0.8935 | shared      |
| exact_spec_original_gamma4 | onpolicy_s6304  |         3487 | 0.1523 | 0.2222 | 0.1138 |         0.8988 |   0.8862 | shared      |
| exact_spec_original_gamma4 | onpolicy_s6305  |         3487 | 0.1512 | 0.2126 | 0.1118 |         0.9008 |   0.8882 | shared      |
| original_draft             | original        |         3599 | 0.2215 | 0.2183 | 0.1319 |         0.8708 |   0.8681 | shared      |
| original_draft             | offpolicy_s6304 |         3599 | 0.1836 | 0.205  | 0.1242 |         0.8808 |   0.8758 | shared      |
| original_draft             | offpolicy_s6305 |         3599 | 0.1827 | 0.2074 | 0.1245 |         0.8758 |   0.8755 | shared      |
| original_draft             | onpolicy_s6304  |         3599 | 0.1772 | 0.2283 | 0.1305 |         0.8769 |   0.8695 | shared      |
| original_draft             | onpolicy_s6305  |         3599 | 0.177  | 0.2192 | 0.1278 |         0.8819 |   0.8722 | shared      |
| target_own                 | original        |         3499 | 0.1873 | 0.2183 | 0.1186 |         0.886  |   0.8814 | shared      |
| target_own                 | offpolicy_s6304 |         3499 | 0.1594 | 0.2058 | 0.1119 |         0.8977 |   0.8881 | shared      |
| target_own                 | offpolicy_s6305 |         3499 | 0.1582 | 0.2069 | 0.1119 |         0.898  |   0.8881 | shared      |
| target_own                 | onpolicy_s6304  |         3499 | 0.1639 | 0.2388 | 0.1211 |         0.8948 |   0.8789 | shared      |
| target_own                 | onpolicy_s6305  |         3499 | 0.1616 | 0.2289 | 0.1186 |         0.894  |   0.8814 | shared      |
| teacher                    | original        |         3438 | 0.1783 | 0.2164 | 0.1193 |         0.8871 |   0.8807 | shared      |
| teacher                    | offpolicy_s6304 |         3438 | 0.1486 | 0.2058 | 0.1126 |         0.8959 |   0.8874 | shared      |
| teacher                    | offpolicy_s6305 |         3438 | 0.1497 | 0.2093 | 0.113  |         0.8985 |   0.887  | shared      |
| teacher                    | onpolicy_s6304  |         3438 | 0.1556 | 0.2401 | 0.1212 |         0.8918 |   0.8788 | shared      |
| teacher                    | onpolicy_s6305  |         3438 | 0.1525 | 0.2275 | 0.118  |         0.897  |   0.882  | shared      |
