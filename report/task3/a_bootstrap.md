# Prompt-cluster bootstrap of token-weighted alignment differences

Resampling unit: prompt (all saved prefixes of a prompt move together); token-weighted means; 2000 resamples for recomputed rows. accept = 1 − TV (higher is better); fkl = forward KL (lower is better).

| bank                       | comparison                          | metric   | diff_ci                    |   prompts | excludes_0   |
|:---------------------------|:------------------------------------|:---------|:---------------------------|----------:|:-------------|
| exact_spec_original_gamma4 | offpolicy_s6304 − original          | accept   | +0.0067 [+0.0034, +0.0103] |       120 | True         |
| exact_spec_original_gamma4 | offpolicy_s6304 − original          | fkl      | -0.0326 [-0.0437, -0.0221] |       120 | True         |
| exact_spec_original_gamma4 | offpolicy_s6305 − original          | accept   | +0.0063 [+0.0030, +0.0101] |       120 | True         |
| exact_spec_original_gamma4 | offpolicy_s6305 − original          | fkl      | -0.0335 [-0.0451, -0.0231] |       120 | True         |
| exact_spec_original_gamma4 | onpolicy_s6304 − original           | accept   | -0.0010 [-0.0048, +0.0030] |       120 | False        |
| exact_spec_original_gamma4 | onpolicy_s6304 − original           | fkl      | -0.0281 [-0.0405, -0.0169] |       120 | True         |
| exact_spec_original_gamma4 | onpolicy_s6305 − original           | accept   | +0.0010 [-0.0027, +0.0050] |       120 | False        |
| exact_spec_original_gamma4 | onpolicy_s6305 − original           | fkl      | -0.0293 [-0.0413, -0.0189] |       120 | True         |
| original_draft             | offpolicy_s6304 − original          | accept   | +0.0077 [+0.0046, +0.0112] |       120 | True         |
| original_draft             | offpolicy_s6304 − original          | fkl      | -0.0379 [-0.0482, -0.0289] |       120 | True         |
| original_draft             | offpolicy_s6305 − original          | accept   | +0.0074 [+0.0041, +0.0111] |       120 | True         |
| original_draft             | offpolicy_s6305 − original          | fkl      | -0.0388 [-0.0493, -0.0292] |       120 | True         |
| original_draft             | onpolicy_s6304 − original           | accept   | +0.0014 [-0.0027, +0.0057] |       120 | False        |
| original_draft             | onpolicy_s6304 − original           | fkl      | -0.0443 [-0.0565, -0.0333] |       120 | True         |
| original_draft             | onpolicy_s6305 − original           | accept   | +0.0041 [+0.0003, +0.0082] |       120 | True         |
| original_draft             | onpolicy_s6305 − original           | fkl      | -0.0445 [-0.0565, -0.0336] |       120 | True         |
| student_offpolicy_s6304    | offpolicy_s6304 − original          | accept   | +0.0067 [+0.0031, +0.0110] |       120 | True         |
| student_offpolicy_s6304    | offpolicy_s6304 − original          | fkl      | -0.0343 [-0.0445, -0.0252] |       120 | True         |
| student_offpolicy_s6304    | offpolicy_s6305 − original          | accept   | +0.0068 [+0.0031, +0.0111] |       120 | True         |
| student_offpolicy_s6304    | offpolicy_s6305 − original          | fkl      | -0.0366 [-0.0470, -0.0274] |       120 | True         |
| student_offpolicy_s6304    | onpolicy_s6304 − original           | accept   | +0.0030 [-0.0008, +0.0078] |       120 | False        |
| student_offpolicy_s6304    | onpolicy_s6304 − original           | fkl      | -0.0441 [-0.0543, -0.0349] |       120 | True         |
| student_offpolicy_s6304    | onpolicy_s6305 − original           | accept   | +0.0033 [-0.0004, +0.0078] |       120 | False        |
| student_offpolicy_s6304    | onpolicy_s6305 − original           | fkl      | -0.0409 [-0.0509, -0.0316] |       120 | True         |
| student_offpolicy_s6305    | offpolicy_s6304 − original          | accept   | +0.0085 [+0.0046, +0.0130] |       120 | True         |
| student_offpolicy_s6305    | offpolicy_s6304 − original          | fkl      | -0.0415 [-0.0531, -0.0313] |       120 | True         |
| student_offpolicy_s6305    | offpolicy_s6305 − original          | accept   | +0.0079 [+0.0038, +0.0124] |       120 | True         |
| student_offpolicy_s6305    | offpolicy_s6305 − original          | fkl      | -0.0405 [-0.0525, -0.0307] |       120 | True         |
| student_offpolicy_s6305    | onpolicy_s6304 − original           | accept   | +0.0022 [-0.0020, +0.0072] |       120 | False        |
| student_offpolicy_s6305    | onpolicy_s6304 − original           | fkl      | -0.0459 [-0.0595, -0.0342] |       120 | True         |
| student_offpolicy_s6305    | onpolicy_s6305 − original           | accept   | +0.0047 [+0.0005, +0.0097] |       120 | True         |
| student_offpolicy_s6305    | onpolicy_s6305 − original           | fkl      | -0.0469 [-0.0606, -0.0350] |       120 | True         |
| student_onpolicy_s6304     | offpolicy_s6304 − original          | accept   | +0.0092 [+0.0053, +0.0137] |       120 | True         |
| student_onpolicy_s6304     | offpolicy_s6304 − original          | fkl      | -0.0443 [-0.0558, -0.0342] |       120 | True         |
| student_onpolicy_s6304     | offpolicy_s6305 − original          | accept   | +0.0091 [+0.0054, +0.0134] |       120 | True         |
| student_onpolicy_s6304     | offpolicy_s6305 − original          | fkl      | -0.0451 [-0.0561, -0.0356] |       120 | True         |
| student_onpolicy_s6304     | onpolicy_s6304 − original           | accept   | +0.0058 [+0.0016, +0.0108] |       120 | True         |
| student_onpolicy_s6304     | onpolicy_s6304 − original           | fkl      | -0.0548 [-0.0670, -0.0441] |       120 | True         |
| student_onpolicy_s6304     | onpolicy_s6305 − original           | accept   | +0.0063 [+0.0023, +0.0111] |       120 | True         |
| student_onpolicy_s6304     | onpolicy_s6305 − original           | fkl      | -0.0532 [-0.0647, -0.0429] |       120 | True         |
| student_onpolicy_s6305     | offpolicy_s6304 − original          | accept   | +0.0098 [+0.0061, +0.0142] |       120 | True         |
| student_onpolicy_s6305     | offpolicy_s6304 − original          | fkl      | -0.0492 [-0.0638, -0.0373] |       120 | True         |
| student_onpolicy_s6305     | offpolicy_s6305 − original          | accept   | +0.0094 [+0.0056, +0.0139] |       120 | True         |
| student_onpolicy_s6305     | offpolicy_s6305 − original          | fkl      | -0.0485 [-0.0625, -0.0367] |       120 | True         |
| student_onpolicy_s6305     | onpolicy_s6304 − original           | accept   | +0.0061 [+0.0019, +0.0108] |       120 | True         |
| student_onpolicy_s6305     | onpolicy_s6304 − original           | fkl      | -0.0594 [-0.0732, -0.0472] |       120 | True         |
| student_onpolicy_s6305     | onpolicy_s6305 − original           | accept   | +0.0072 [+0.0033, +0.0118] |       120 | True         |
| student_onpolicy_s6305     | onpolicy_s6305 − original           | fkl      | -0.0570 [-0.0702, -0.0449] |       120 | True         |
| target_own                 | offpolicy_s6304 − original          | accept   | +0.0067 [+0.0033, +0.0105] |       120 | True         |
| target_own                 | offpolicy_s6304 − original          | fkl      | -0.0279 [-0.0373, -0.0200] |       120 | True         |
| target_own                 | offpolicy_s6305 − original          | accept   | +0.0067 [+0.0033, +0.0107] |       120 | True         |
| target_own                 | offpolicy_s6305 − original          | fkl      | -0.0291 [-0.0384, -0.0211] |       120 | True         |
| target_own                 | onpolicy_s6304 − original           | accept   | -0.0025 [-0.0065, +0.0019] |       120 | False        |
| target_own                 | onpolicy_s6304 − original           | fkl      | -0.0234 [-0.0327, -0.0146] |       120 | True         |
| target_own                 | onpolicy_s6305 − original           | accept   | +0.0000 [-0.0034, +0.0042] |       120 | False        |
| target_own                 | onpolicy_s6305 − original           | fkl      | -0.0256 [-0.0351, -0.0173] |       120 | True         |
| teacher                    | offpolicy_s6304 − original          | accept   | +0.0067 [+0.0027, +0.0117] |       120 | True         |
| teacher                    | offpolicy_s6304 − original          | fkl      | -0.0297 [-0.0411, -0.0205] |       120 | True         |
| teacher                    | offpolicy_s6305 − original          | accept   | +0.0063 [+0.0022, +0.0113] |       120 | True         |
| teacher                    | offpolicy_s6305 − original          | fkl      | -0.0286 [-0.0398, -0.0190] |       120 | True         |
| teacher                    | onpolicy_s6304 − original           | accept   | -0.0018 [-0.0060, +0.0032] |       120 | False        |
| teacher                    | onpolicy_s6304 − original           | fkl      | -0.0227 [-0.0344, -0.0130] |       120 | True         |
| teacher                    | onpolicy_s6305 − original           | accept   | +0.0014 [-0.0028, +0.0066] |       120 | False        |
| teacher                    | onpolicy_s6305 − original           | fkl      | -0.0259 [-0.0374, -0.0160] |       120 | True         |
| exact_spec_original_gamma4 | onpolicy_s6304 − offpolicy_s6304    | accept   | -0.0077 [-0.0094, -0.0061] |       120 | True         |
| exact_spec_original_gamma4 | onpolicy_s6304 − offpolicy_s6304    | fkl      | +0.0044 [+0.0012, +0.0078] |       120 | True         |
| exact_spec_original_gamma4 | onpolicy_s6305 − offpolicy_s6305    | accept   | -0.0053 [-0.0071, -0.0035] |       120 | True         |
| exact_spec_original_gamma4 | onpolicy_s6305 − offpolicy_s6305    | fkl      | +0.0042 [+0.0008, +0.0078] |       120 | True         |
| exact_spec_original_gamma4 | on-policy − off-policy (seed means) | accept   | -0.0065 [-0.0080, -0.0051] |       120 | True         |
| exact_spec_original_gamma4 | on-policy − off-policy (seed means) | fkl      | +0.0043 [+0.0015, +0.0073] |       120 | True         |
| original_draft             | onpolicy_s6304 − offpolicy_s6304    | accept   | -0.0064 [-0.0083, -0.0045] |       120 | True         |
| original_draft             | onpolicy_s6304 − offpolicy_s6304    | fkl      | -0.0063 [-0.0114, -0.0014] |       120 | True         |
| original_draft             | onpolicy_s6305 − offpolicy_s6305    | accept   | -0.0033 [-0.0049, -0.0016] |       120 | True         |
| original_draft             | onpolicy_s6305 − offpolicy_s6305    | fkl      | -0.0057 [-0.0098, -0.0015] |       120 | True         |
| original_draft             | on-policy − off-policy (seed means) | accept   | -0.0048 [-0.0063, -0.0033] |       120 | True         |
| original_draft             | on-policy − off-policy (seed means) | fkl      | -0.0060 [-0.0102, -0.0020] |       120 | True         |
| student_offpolicy_s6304    | onpolicy_s6304 − offpolicy_s6304    | accept   | -0.0036 [-0.0053, -0.0020] |       120 | True         |
| student_offpolicy_s6304    | onpolicy_s6304 − offpolicy_s6304    | fkl      | -0.0098 [-0.0135, -0.0059] |       120 | True         |
| student_offpolicy_s6304    | onpolicy_s6305 − offpolicy_s6305    | accept   | -0.0035 [-0.0051, -0.0017] |       120 | True         |
| student_offpolicy_s6304    | onpolicy_s6305 − offpolicy_s6305    | fkl      | -0.0043 [-0.0086, +0.0001] |       120 | False        |
| student_offpolicy_s6304    | on-policy − off-policy (seed means) | accept   | -0.0035 [-0.0050, -0.0020] |       120 | True         |
| student_offpolicy_s6304    | on-policy − off-policy (seed means) | fkl      | -0.0071 [-0.0106, -0.0034] |       120 | True         |
| student_offpolicy_s6305    | onpolicy_s6304 − offpolicy_s6304    | accept   | -0.0064 [-0.0084, -0.0043] |       120 | True         |
| student_offpolicy_s6305    | onpolicy_s6304 − offpolicy_s6304    | fkl      | -0.0044 [-0.0110, +0.0009] |       120 | False        |
| student_offpolicy_s6305    | onpolicy_s6305 − offpolicy_s6305    | accept   | -0.0031 [-0.0048, -0.0014] |       120 | True         |
| student_offpolicy_s6305    | onpolicy_s6305 − offpolicy_s6305    | fkl      | -0.0063 [-0.0125, -0.0010] |       120 | True         |
| student_offpolicy_s6305    | on-policy − off-policy (seed means) | accept   | -0.0048 [-0.0064, -0.0031] |       120 | True         |
| student_offpolicy_s6305    | on-policy − off-policy (seed means) | fkl      | -0.0054 [-0.0111, -0.0005] |       120 | True         |
| student_onpolicy_s6304     | onpolicy_s6304 − offpolicy_s6304    | accept   | -0.0034 [-0.0054, -0.0012] |       120 | True         |
| student_onpolicy_s6304     | onpolicy_s6304 − offpolicy_s6304    | fkl      | -0.0105 [-0.0159, -0.0051] |       120 | True         |
| student_onpolicy_s6304     | onpolicy_s6305 − offpolicy_s6305    | accept   | -0.0027 [-0.0045, -0.0008] |       120 | True         |
| student_onpolicy_s6304     | onpolicy_s6305 − offpolicy_s6305    | fkl      | -0.0081 [-0.0134, -0.0029] |       120 | True         |
| student_onpolicy_s6304     | on-policy − off-policy (seed means) | accept   | -0.0031 [-0.0047, -0.0013] |       120 | True         |
| student_onpolicy_s6304     | on-policy − off-policy (seed means) | fkl      | -0.0093 [-0.0141, -0.0044] |       120 | True         |
| student_onpolicy_s6305     | onpolicy_s6304 − offpolicy_s6304    | accept   | -0.0037 [-0.0053, -0.0022] |       120 | True         |
| student_onpolicy_s6305     | onpolicy_s6304 − offpolicy_s6304    | fkl      | -0.0102 [-0.0143, -0.0055] |       120 | True         |
| student_onpolicy_s6305     | onpolicy_s6305 − offpolicy_s6305    | accept   | -0.0022 [-0.0039, -0.0007] |       120 | True         |
| student_onpolicy_s6305     | onpolicy_s6305 − offpolicy_s6305    | fkl      | -0.0084 [-0.0132, -0.0035] |       120 | True         |
| student_onpolicy_s6305     | on-policy − off-policy (seed means) | accept   | -0.0030 [-0.0044, -0.0016] |       120 | True         |
| student_onpolicy_s6305     | on-policy − off-policy (seed means) | fkl      | -0.0093 [-0.0134, -0.0049] |       120 | True         |
| target_own                 | onpolicy_s6304 − offpolicy_s6304    | accept   | -0.0092 [-0.0109, -0.0076] |       120 | True         |
| target_own                 | onpolicy_s6304 − offpolicy_s6304    | fkl      | +0.0045 [+0.0008, +0.0082] |       120 | True         |
| target_own                 | onpolicy_s6305 − offpolicy_s6305    | accept   | -0.0067 [-0.0084, -0.0049] |       120 | True         |
| target_own                 | onpolicy_s6305 − offpolicy_s6305    | fkl      | +0.0034 [-0.0011, +0.0077] |       120 | False        |
| target_own                 | on-policy − off-policy (seed means) | accept   | -0.0079 [-0.0093, -0.0066] |       120 | True         |
| target_own                 | on-policy − off-policy (seed means) | fkl      | +0.0040 [+0.0003, +0.0075] |       120 | True         |
| teacher                    | onpolicy_s6304 − offpolicy_s6304    | accept   | -0.0085 [-0.0103, -0.0068] |       120 | True         |
| teacher                    | onpolicy_s6304 − offpolicy_s6304    | fkl      | +0.0070 [+0.0036, +0.0104] |       120 | True         |
| teacher                    | onpolicy_s6305 − offpolicy_s6305    | accept   | -0.0050 [-0.0064, -0.0036] |       120 | True         |
| teacher                    | onpolicy_s6305 − offpolicy_s6305    | fkl      | +0.0027 [-0.0005, +0.0063] |       120 | False        |
| teacher                    | on-policy − off-policy (seed means) | accept   | -0.0067 [-0.0081, -0.0055] |       120 | True         |
| teacher                    | on-policy − off-policy (seed means) | fkl      | +0.0049 [+0.0021, +0.0078] |       120 | True         |
