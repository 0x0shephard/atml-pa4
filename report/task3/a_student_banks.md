# Cross-evaluation on each trained student's own frozen rollout bank

Bank student_<run> holds prefixes sampled from that merged student (seed offset 1001-1004); every draft, including the other trained students, is scored on the same prefixes.

| bank                    | draft           |   n_prefixes |    fkl |    rkl |     tv |   greedy_agree |   accept | bank_type           |
|:------------------------|:----------------|-------------:|-------:|-------:|-------:|---------------:|---------:|:--------------------|
| student_offpolicy_s6304 | original        |         3476 | 0.2393 | 0.2465 | 0.1385 |         0.8619 |   0.8615 | student own-rollout |
| student_offpolicy_s6304 | offpolicy_s6304 |         3476 | 0.205  | 0.2275 | 0.1319 |         0.874  |   0.8681 | student own-rollout |
| student_offpolicy_s6304 | offpolicy_s6305 |         3476 | 0.2028 | 0.2279 | 0.1317 |         0.8731 |   0.8683 | student own-rollout |
| student_offpolicy_s6304 | onpolicy_s6304  |         3476 | 0.1952 | 0.2462 | 0.1355 |         0.8726 |   0.8645 | student own-rollout |
| student_offpolicy_s6304 | onpolicy_s6305  |         3476 | 0.1985 | 0.2429 | 0.1352 |         0.8705 |   0.8648 | student own-rollout |
| student_offpolicy_s6305 | original        |         3425 | 0.2457 | 0.2647 | 0.1477 |         0.8572 |   0.8523 | student own-rollout |
| student_offpolicy_s6305 | offpolicy_s6304 |         3425 | 0.2042 | 0.2462 | 0.1392 |         0.8707 |   0.8608 | student own-rollout |
| student_offpolicy_s6305 | offpolicy_s6305 |         3425 | 0.2052 | 0.2496 | 0.1399 |         0.8669 |   0.8601 | student own-rollout |
| student_offpolicy_s6305 | onpolicy_s6304  |         3425 | 0.1998 | 0.2735 | 0.1456 |         0.8674 |   0.8544 | student own-rollout |
| student_offpolicy_s6305 | onpolicy_s6305  |         3425 | 0.1989 | 0.2628 | 0.143  |         0.8724 |   0.857  | student own-rollout |
| student_onpolicy_s6304  | original        |         3532 | 0.2685 | 0.2722 | 0.1599 |         0.8412 |   0.8401 | student own-rollout |
| student_onpolicy_s6304  | offpolicy_s6304 |         3532 | 0.2242 | 0.2554 | 0.1508 |         0.8525 |   0.8492 | student own-rollout |
| student_onpolicy_s6304  | offpolicy_s6305 |         3532 | 0.2234 | 0.2546 | 0.1509 |         0.855  |   0.8491 | student own-rollout |
| student_onpolicy_s6304  | onpolicy_s6304  |         3532 | 0.2136 | 0.272  | 0.1541 |         0.8499 |   0.8459 | student own-rollout |
| student_onpolicy_s6304  | onpolicy_s6305  |         3532 | 0.2153 | 0.2645 | 0.1536 |         0.8499 |   0.8464 | student own-rollout |
| student_onpolicy_s6305  | original        |         3456 | 0.2715 | 0.2721 | 0.1567 |         0.8504 |   0.8433 | student own-rollout |
| student_onpolicy_s6305  | offpolicy_s6304 |         3456 | 0.2222 | 0.2452 | 0.1469 |         0.8614 |   0.8531 | student own-rollout |
| student_onpolicy_s6305  | offpolicy_s6305 |         3456 | 0.2229 | 0.2484 | 0.1473 |         0.86   |   0.8527 | student own-rollout |
| student_onpolicy_s6305  | onpolicy_s6304  |         3456 | 0.212  | 0.2627 | 0.1506 |         0.8614 |   0.8494 | student own-rollout |
| student_onpolicy_s6305  | onpolicy_s6305  |         3456 | 0.2145 | 0.2587 | 0.1495 |         0.8591 |   0.8505 | student own-rollout |
