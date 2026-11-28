# Joint-sequence Pearson χ² checks of the exact sampler (α = 0.01)

Toy chain: V=3 symbols, length 3, position-dependent first-order Markov target and draft (mean row-wise TV 0.258; joint-law TV 0.429); 100,000 fixed-seed sequences per run; all joint sequences are cells (no pooling). Overall all_pass = True.

| description                                                  |   samples |   cells |   dof |         chi2 | p_value   | expected_outcome   | observed_outcome   |   accept_per_examined |   bonus_tokens |
|:-------------------------------------------------------------|----------:|--------:|------:|-------------:|:----------|:-------------------|:-------------------|----------------------:|---------------:|
| speculative γ=1                                              |    100000 |      27 |    26 |   25.3       | 0.504     | not rejected       | not rejected       |                0.6783 |      1.4e+05   |
| speculative γ=2                                              |    100000 |      27 |    26 |   15.2       | 0.953     | not rejected       | not rejected       |                0.7211 |      8.066e+04 |
| speculative γ=3                                              |    100000 |      27 |    26 |   38.7       | 0.0523    | not rejected       | not rejected       |                0.7034 |      5.898e+04 |
| speculative γ=4 (> length, budget truncation)                |    100000 |      27 |    26 |   31.9       | 0.198     | not rejected       | not rejected       |                0.703  |      5.896e+04 |
| speculative γ=3, EOS variant (symbol 2 = EOS)                |    100000 |      15 |    14 |   12.7       | 0.554     | not rejected       | not rejected       |                0.724  |      4.122e+04 |
| target-only reference sampler                                |    100000 |      27 |    26 |   17.5       | 0.892     | not rejected       | not rejected       |              nan      |    nan         |
| negative control: residual := p, γ=2                         |    100000 |      27 |    26 | 8440         | <1e-300   | rejected           | rejected           |                0.7354 |      8.342e+04 |
| negative control: residual := p, γ=4                         |    100000 |      27 |    26 |    1.453e+04 | <1e-300   | rejected           | rejected           |                0.7136 |      6.154e+04 |
| draft-only samples vs target law                             |    100000 |      27 |    26 |    2.143e+05 | <1e-300   | rejected           | rejected           |              nan      |    nan         |
| HF plumbing: tiny Qwen2 pair, V=6 (EOS=5), γ=2, 2 new tokens |      6000 |      30 |    29 |   21.8       | 0.83      | not rejected       | not rejected       |                0.6584 |    nan         |
