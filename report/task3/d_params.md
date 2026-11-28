# Model and adapter parameter counts

| component                                             |   parameters |   trainable |   fraction_of_student_backbone |
|:------------------------------------------------------|-------------:|------------:|-------------------------------:|
| target / teacher (Qwen2.5-1.5B-Instruct)              |   1543714304 |           0 |                       3.125    |
| student backbone (Qwen2.5-0.5B-Instruct, frozen FP16) |    494032768 |           0 |                       1        |
| LoRA adapter (r=8, α=16, q/k/v/o_proj, FP32)          |      1081344 |     1081344 |                       0.002189 |
