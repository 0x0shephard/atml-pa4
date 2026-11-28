# Part B: train-time vs test-time W=64 mask (isolation control)

'dense + W=64 at test only' = the trained dense weights evaluated with the window-64 mask imposed at test time (train_mqar.evaluate(arch='window', impl='mask')). The comparator is the separately trained window model at the same training K (same regime when one was trained; otherwise flagged). Accuracy mean ± std over seeds.

| dense model     | test set   | dense (as trained)   | dense + W=64 at test only   | trained window comparator   | comparator regime matches   | trained window acc   | seeds dense/window   |
|:----------------|:-----------|:---------------------|:----------------------------|:----------------------------|:----------------------------|:---------------------|:---------------------|
| dense K4 mixed  | K4 near    | 1.000 ± 0.000        | 1.000 ± 0.000               | window K4 near              | False                       | 1.000 ± 0.000        | 3/3                  |
| dense K4 mixed  | K4 far     | 1.000 ± 0.000        | 0.015 ± 0.001               | window K4 near              | False                       | 0.014 ± 0.002        | 3/3                  |
| dense K4 mixed  | K4 mixed   | 1.000 ± 0.000        | 0.263 ± 0.004               | window K4 near              | False                       | 0.261 ± 0.002        | 3/3                  |
| dense K8 mixed  | K8 near    | 1.000 ± 0.000        | 1.000 ± 0.000               | window K8 near              | False                       | 1.000 ± 0.000        | 3/3                  |
| dense K8 mixed  | K8 far     | 1.000 ± 0.000        | 0.016 ± 0.000               | window K8 near              | False                       | 0.015 ± 0.000        | 3/3                  |
| dense K8 mixed  | K8 mixed   | 1.000 ± 0.000        | 0.243 ± 0.001               | window K8 near              | False                       | 0.243 ± 0.000        | 3/3                  |
| dense K16 mixed | K16 near   | 0.377 ± 0.540        | 0.383 ± 0.534               | window K16 mixed            | True                        | 0.070 ± 0.002        | 3/3                  |
| dense K16 mixed | K16 far    | 0.378 ± 0.539        | 0.015 ± 0.001               | window K16 mixed            | True                        | 0.015 ± 0.000        | 3/3                  |
| dense K16 mixed | K16 mixed  | 0.376 ± 0.540        | 0.100 ± 0.108               | window K16 mixed            | True                        | 0.041 ± 0.001        | 3/3                  |
| dense K16 near  | K16 near   | 1.000 ± 0.000        | 1.000 ± 0.000               | window K16 near             | True                        | 1.000 ± 0.000        | 3/3                  |
| dense K16 near  | K16 far    | 0.999 ± 0.001        | 0.016 ± 0.001               | window K16 near             | True                        | 0.016 ± 0.000        | 3/3                  |
| dense K16 near  | K16 mixed  | 1.000 ± 0.000        | 0.225 ± 0.001               | window K16 near             | True                        | 0.225 ± 0.000        | 3/3                  |
