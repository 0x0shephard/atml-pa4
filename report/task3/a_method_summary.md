# Original vs off-policy vs on-policy per bank (seed mean ± half-range)

| bank                       | metric       |   n_prefixes |   original | offpolicy       | onpolicy        |
|:---------------------------|:-------------|-------------:|-----------:|:----------------|:----------------|
| teacher                    | fkl          |         3438 |     0.1783 | 0.1492 ± 0.0005 | 0.1541 ± 0.0016 |
| teacher                    | rkl          |         3438 |     0.2164 | 0.2076 ± 0.0018 | 0.2338 ± 0.0063 |
| teacher                    | tv           |         3438 |     0.1193 | 0.1128 ± 0.0002 | 0.1196 ± 0.0016 |
| teacher                    | greedy_agree |         3438 |     0.8871 | 0.8972 ± 0.0013 | 0.8944 ± 0.0026 |
| teacher                    | accept       |         3438 |     0.8807 | 0.8872 ± 0.0002 | 0.8804 ± 0.0016 |
| original_draft             | fkl          |         3599 |     0.2215 | 0.1832 ± 0.0004 | 0.1771 ± 0.0001 |
| original_draft             | rkl          |         3599 |     0.2183 | 0.2062 ± 0.0012 | 0.2237 ± 0.0046 |
| original_draft             | tv           |         3599 |     0.1319 | 0.1244 ± 0.0002 | 0.1292 ± 0.0013 |
| original_draft             | greedy_agree |         3599 |     0.8708 | 0.8783 ± 0.0025 | 0.8794 ± 0.0025 |
| original_draft             | accept       |         3599 |     0.8681 | 0.8756 ± 0.0002 | 0.8708 ± 0.0013 |
| exact_spec_original_gamma4 | fkl          |         3487 |     0.1805 | 0.1474 ± 0.0005 | 0.1517 ± 0.0006 |
| exact_spec_original_gamma4 | rkl          |         3487 |     0.1989 | 0.1907 ± 0.0005 | 0.2174 ± 0.0048 |
| exact_spec_original_gamma4 | tv           |         3487 |     0.1128 | 0.1063 ± 0.0002 | 0.1128 ± 0.0010 |
| exact_spec_original_gamma4 | greedy_agree |         3487 |     0.8973 | 0.9021 ± 0.0001 | 0.8998 ± 0.0010 |
| exact_spec_original_gamma4 | accept       |         3487 |     0.8872 | 0.8937 ± 0.0002 | 0.8872 ± 0.0010 |
| target_own                 | fkl          |         3499 |     0.1873 | 0.1588 ± 0.0006 | 0.1628 ± 0.0011 |
| target_own                 | rkl          |         3499 |     0.2183 | 0.2063 ± 0.0005 | 0.2339 ± 0.0049 |
| target_own                 | tv           |         3499 |     0.1186 | 0.1119 ± 0.0000 | 0.1199 ± 0.0013 |
| target_own                 | greedy_agree |         3499 |     0.886  | 0.8978 ± 0.0001 | 0.8944 ± 0.0004 |
| target_own                 | accept       |         3499 |     0.8814 | 0.8881 ± 0.0000 | 0.8801 ± 0.0013 |
| student_offpolicy_s6304    | fkl          |         3476 |     0.2393 | 0.2039 ± 0.0011 | 0.1968 ± 0.0016 |
| student_offpolicy_s6304    | rkl          |         3476 |     0.2465 | 0.2277 ± 0.0002 | 0.2446 ± 0.0016 |
| student_offpolicy_s6304    | tv           |         3476 |     0.1385 | 0.1318 ± 0.0001 | 0.1353 ± 0.0002 |
| student_offpolicy_s6304    | greedy_agree |         3476 |     0.8619 | 0.8736 ± 0.0004 | 0.8715 ± 0.0010 |
| student_offpolicy_s6304    | accept       |         3476 |     0.8615 | 0.8682 ± 0.0001 | 0.8647 ± 0.0002 |
| student_offpolicy_s6305    | fkl          |         3425 |     0.2457 | 0.2047 ± 0.0005 | 0.1993 ± 0.0005 |
| student_offpolicy_s6305    | rkl          |         3425 |     0.2647 | 0.2479 ± 0.0017 | 0.2682 ± 0.0054 |
| student_offpolicy_s6305    | tv           |         3425 |     0.1477 | 0.1395 ± 0.0003 | 0.1443 ± 0.0013 |
| student_offpolicy_s6305    | greedy_agree |         3425 |     0.8572 | 0.8688 ± 0.0019 | 0.8699 ± 0.0025 |
| student_offpolicy_s6305    | accept       |         3425 |     0.8523 | 0.8605 ± 0.0003 | 0.8557 ± 0.0013 |
| student_onpolicy_s6304     | fkl          |         3532 |     0.2685 | 0.2238 ± 0.0004 | 0.2145 ± 0.0008 |
| student_onpolicy_s6304     | rkl          |         3532 |     0.2722 | 0.2550 ± 0.0004 | 0.2683 ± 0.0038 |
| student_onpolicy_s6304     | tv           |         3532 |     0.1599 | 0.1508 ± 0.0000 | 0.1539 ± 0.0003 |
| student_onpolicy_s6304     | greedy_agree |         3532 |     0.8412 | 0.8538 ± 0.0013 | 0.8499 ± 0.0000 |
| student_onpolicy_s6304     | accept       |         3532 |     0.8401 | 0.8492 ± 0.0000 | 0.8461 ± 0.0003 |
| student_onpolicy_s6305     | fkl          |         3456 |     0.2715 | 0.2226 ± 0.0004 | 0.2133 ± 0.0012 |
| student_onpolicy_s6305     | rkl          |         3456 |     0.2721 | 0.2468 ± 0.0016 | 0.2607 ± 0.0020 |
| student_onpolicy_s6305     | tv           |         3456 |     0.1567 | 0.1471 ± 0.0002 | 0.1500 ± 0.0005 |
| student_onpolicy_s6305     | greedy_agree |         3456 |     0.8504 | 0.8607 ± 0.0007 | 0.8602 ± 0.0012 |
| student_onpolicy_s6305     | accept       |         3456 |     0.8433 | 0.8529 ± 0.0002 | 0.8500 ± 0.0005 |
