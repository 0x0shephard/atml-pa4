# Real-model cache, bonus-token, EOS and split-prefill checks

Models: target Qwen/Qwen2.5-1.5B-Instruct, draft Qwen/Qwen2.5-0.5B-Instruct (FP16 on T4; probability tolerance 0.02). cache.all_pass = True.

| check                                                         | measured                                                                       | criterion                                                                | pass   |
|:--------------------------------------------------------------|:-------------------------------------------------------------------------------|:-------------------------------------------------------------------------|:-------|
| split prefill (target)                                        | max |Δp| = 0.0173; argmax agree = True; cache len 84 / 84                      | max |Δp| < 0.02 vs one full forward (prefill, then chunks 1, 3, rest)    | True   |
| split prefill (draft)                                         | max |Δp| = 0.00146; argmax agree = True; cache len 84 / 84                     | max |Δp| < 0.02 vs one full forward (prefill, then chunks 1, 3, rest)    | True   |
| cache rollback (target)                                       | len 73 → crop 70 (exp. 70) → 73 (exp. 73); max |Δp| = 0.00131                  | lengths exact and max |Δp| < 0.02 vs fresh forward on corrected sequence | True   |
| cache rollback (draft)                                        | len 73 → crop 70 (exp. 70) → 73 (exp. 73); max |Δp| = 0.000939                 | lengths exact and max |Δp| < 0.02 vs fresh forward on corrected sequence | True   |
| sampler-internal target log-probs (γ=2)                       | 24 tokens, 9 rounds; max |Δlog p| = 0.029, median 0.00011                      | max |Δlog p| < 0.15 (FP16) vs fresh full forward                         | True   |
| sampler-internal target log-probs (γ=4)                       | 23 tokens, 5 rounds; max |Δlog p| = 0.00411, median 1.2e-07                    | max |Δlog p| < 0.15 (FP16) vs fresh full forward                         | True   |
| identical draft = target, γ=4 (full acceptance + bonus token) | accept/proposed = 1.000; bonus rounds 4/4; target passes 4 (exp. 4); 20 tokens | every proposal accepted, bonus every round, passes = ceil(max_new/(γ+1)) | True   |
| EOS stopping (every token declared EOS)                       | speculative 1 token(s), stop=eos; target-only 1 token(s), stop=eos             | both stop after exactly one token with reason eos                        | True   |
| toy EOS variant: no token emitted after EOS                   | no_token_after_eos = True                                                      | true over 100,000 sequences                                              | True   |
