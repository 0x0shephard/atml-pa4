# Paired bootstrap (over prompts) of throughput and acceptance differences between drafts

Per-prompt means over the 2 repetitions (same seeds across drafts), b − a, 2000 resamples. tokens_per_s is the per-run rate (output tokens / latency) averaged per prompt. Markdown shows tokens_per_s and accept_per_examined; the CSV also has latency_s and target_passes_per_token. Trained-vs-original rows reproduce spec_final trained_vs_original.

| comparison                                         | gamma   | field               |   mean_a |   mean_b | diff_ci                    |   prompts | excludes_0   |
|:---------------------------------------------------|:--------|:--------------------|---------:|---------:|:---------------------------|----------:|:-------------|
| offpolicy_s6304 − original                         | 2       | tokens_per_s        |  23.89   |  24.86   | +0.9658 [+0.5768, +1.3506] |       120 | True         |
| offpolicy_s6304 − original                         | 2       | accept_per_examined |   0.8797 |   0.9036 | +0.0240 [+0.0130, +0.0358] |       120 | True         |
| offpolicy_s6304 − original                         | 4       | tokens_per_s        |  21.39   |  22.58   | +1.1894 [+0.6829, +1.7097] |       120 | True         |
| offpolicy_s6304 − original                         | 4       | accept_per_examined |   0.878  |   0.9045 | +0.0264 [+0.0150, +0.0386] |       120 | True         |
| offpolicy_s6305 − original                         | 2       | tokens_per_s        |  23.89   |  23.97   | +0.0770 [-0.3038, +0.4441] |       120 | False        |
| offpolicy_s6305 − original                         | 2       | accept_per_examined |   0.8797 |   0.9017 | +0.0220 [+0.0111, +0.0337] |       120 | True         |
| offpolicy_s6305 − original                         | 4       | tokens_per_s        |  21.39   |  21.68   | +0.2853 [-0.1921, +0.7276] |       120 | False        |
| offpolicy_s6305 − original                         | 4       | accept_per_examined |   0.878  |   0.9016 | +0.0236 [+0.0115, +0.0359] |       120 | True         |
| onpolicy_s6304 − original                          | 2       | tokens_per_s        |  23.89   |  23.67   | -0.2214 [-0.5991, +0.1670] |       120 | False        |
| onpolicy_s6304 − original                          | 2       | accept_per_examined |   0.8797 |   0.8892 | +0.0095 [-0.0040, +0.0231] |       120 | False        |
| onpolicy_s6304 − original                          | 4       | tokens_per_s        |  21.39   |  21.67   | +0.2746 [-0.1699, +0.7123] |       120 | False        |
| onpolicy_s6304 − original                          | 4       | accept_per_examined |   0.878  |   0.8945 | +0.0164 [+0.0053, +0.0281] |       120 | True         |
| onpolicy_s6305 − original                          | 2       | tokens_per_s        |  23.89   |  23.3    | -0.5961 [-0.9948, -0.1960] |       120 | True         |
| onpolicy_s6305 − original                          | 2       | accept_per_examined |   0.8797 |   0.8965 | +0.0168 [+0.0040, +0.0303] |       120 | True         |
| onpolicy_s6305 − original                          | 4       | tokens_per_s        |  21.39   |  21.07   | -0.3280 [-0.8333, +0.1702] |       120 | False        |
| onpolicy_s6305 − original                          | 4       | accept_per_examined |   0.878  |   0.9018 | +0.0238 [+0.0125, +0.0357] |       120 | True         |
| onpolicy_s6304 − offpolicy_s6304                   | 2       | tokens_per_s        |  24.86   |  23.67   | -1.1872 [-1.5031, -0.8920] |       120 | True         |
| onpolicy_s6304 − offpolicy_s6304                   | 2       | accept_per_examined |   0.9036 |   0.8892 | -0.0145 [-0.0265, -0.0029] |       120 | True         |
| onpolicy_s6304 − offpolicy_s6304                   | 4       | tokens_per_s        |  22.58   |  21.67   | -0.9148 [-1.3474, -0.5061] |       120 | True         |
| onpolicy_s6304 − offpolicy_s6304                   | 4       | accept_per_examined |   0.9045 |   0.8945 | -0.0100 [-0.0192, -0.0014] |       120 | True         |
| onpolicy_s6305 − offpolicy_s6305                   | 2       | tokens_per_s        |  23.97   |  23.3    | -0.6731 [-0.9070, -0.4120] |       120 | True         |
| onpolicy_s6305 − offpolicy_s6305                   | 2       | accept_per_examined |   0.9017 |   0.8965 | -0.0052 [-0.0145, +0.0049] |       120 | False        |
| onpolicy_s6305 − offpolicy_s6305                   | 4       | tokens_per_s        |  21.68   |  21.07   | -0.6133 [-0.9736, -0.2528] |       120 | True         |
| onpolicy_s6305 − offpolicy_s6305                   | 4       | accept_per_examined |   0.9016 |   0.9018 | +0.0002 [-0.0069, +0.0073] |       120 | False        |
| on-policy − off-policy (seed means)                | 2       | tokens_per_s        |  24.41   |  23.48   | -0.9301 [-1.1189, -0.7502] |       120 | True         |
| on-policy − off-policy (seed means)                | 2       | accept_per_examined |   0.9027 |   0.8929 | -0.0098 [-0.0174, -0.0015] |       120 | True         |
| on-policy − off-policy (seed means)                | 4       | tokens_per_s        |  22.13   |  21.37   | -0.7641 [-1.0527, -0.4832] |       120 | True         |
| on-policy − off-policy (seed means)                | 4       | accept_per_examined |   0.9031 |   0.8982 | -0.0049 [-0.0106, +0.0008] |       120 | False        |
| offpolicy_s6305 − offpolicy_s6304 (seed variation) | 2       | tokens_per_s        |  24.86   |  23.97   | -0.8888 [-1.1153, -0.6788] |       120 | True         |
| offpolicy_s6305 − offpolicy_s6304 (seed variation) | 2       | accept_per_examined |   0.9036 |   0.9017 | -0.0019 [-0.0071, +0.0030] |       120 | False        |
| offpolicy_s6305 − offpolicy_s6304 (seed variation) | 4       | tokens_per_s        |  22.58   |  21.68   | -0.9041 [-1.2214, -0.6041] |       120 | True         |
| offpolicy_s6305 − offpolicy_s6304 (seed variation) | 4       | accept_per_examined |   0.9045 |   0.9016 | -0.0029 [-0.0088, +0.0027] |       120 | False        |
| onpolicy_s6305 − onpolicy_s6304 (seed variation)   | 2       | tokens_per_s        |  23.67   |  23.3    | -0.3747 [-0.6996, -0.0488] |       120 | True         |
| onpolicy_s6305 − onpolicy_s6304 (seed variation)   | 2       | accept_per_examined |   0.8892 |   0.8965 | +0.0074 [-0.0061, +0.0215] |       120 | False        |
| onpolicy_s6305 − onpolicy_s6304 (seed variation)   | 4       | tokens_per_s        |  21.67   |  21.07   | -0.6026 [-1.0241, -0.1743] |       120 | True         |
| onpolicy_s6305 − onpolicy_s6304 (seed variation)   | 4       | accept_per_examined |   0.8945 |   0.9018 | +0.0074 [-0.0018, +0.0167] |       120 | False        |
| original: γ=4 − γ=2                                | 2→4     | tokens_per_s        |  23.89   |  21.39   | -2.5000 [-2.9868, -1.9870] |       120 | True         |
| original: γ=4 − γ=2                                | 2→4     | accept_per_examined |   0.8797 |   0.878  | -0.0016 [-0.0130, +0.0095] |       120 | False        |
| offpolicy_s6304: γ=4 − γ=2                         | 2→4     | tokens_per_s        |  24.86   |  22.58   | -2.2764 [-2.7615, -1.7760] |       120 | True         |
| offpolicy_s6304: γ=4 − γ=2                         | 2→4     | accept_per_examined |   0.9036 |   0.9045 | +0.0008 [-0.0104, +0.0138] |       120 | False        |
| offpolicy_s6305: γ=4 − γ=2                         | 2→4     | tokens_per_s        |  23.97   |  21.68   | -2.2917 [-2.7256, -1.8057] |       120 | True         |
| offpolicy_s6305: γ=4 − γ=2                         | 2→4     | accept_per_examined |   0.9017 |   0.9016 | -0.0001 [-0.0111, +0.0116] |       120 | False        |
| onpolicy_s6304: γ=4 − γ=2                          | 2→4     | tokens_per_s        |  23.67   |  21.67   | -2.0040 [-2.5172, -1.4729] |       120 | True         |
| onpolicy_s6304: γ=4 − γ=2                          | 2→4     | accept_per_examined |   0.8892 |   0.8945 | +0.0053 [-0.0054, +0.0164] |       120 | False        |
| onpolicy_s6305: γ=4 − γ=2                          | 2→4     | tokens_per_s        |  23.3    |  21.07   | -2.2320 [-2.6829, -1.7730] |       120 | True         |
| onpolicy_s6305: γ=4 − γ=2                          | 2→4     | accept_per_examined |   0.8965 |   0.9018 | +0.0053 [-0.0062, +0.0172] |       120 | False        |
