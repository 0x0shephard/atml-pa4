# Part C: fixed qualitative set — aligned generations, evidence spans and FP16 selections

Fixed set = every case id ending in -00. Generations are the raw greedy outputs (special tokens removed). 'FP16 kept' = positions stored in FP16 (eviction: all others dropped; hybrid: all others INT2). Evidence coverage = fraction of gold evidence token positions in the FP16 set, mean over layers.

## KV-2048-end-0-00 (L_ctx = 2638, evidence tokens 2369–2394)

Evidence: `IMPORTANT RECORD: access code for CASE-2048-END-0-00 is 38757.`

Question: `What is the access code for CASE-2048-END-0-00? Reply with only five digits.<|im_end|>`

| Configuration | Generation | FP16 kept / layer | Evidence coverage |
|---|---|---|---|
| FP16 reference | `38757` | all | 1.00 |
| Sink+recent (FP16 eviction) | `38757` | 751 (28.5%) shared | 1.00 |
| Question-aware (FP16 eviction) | `38757` | 749 (28.4%) | 1.00 |
| INT4 token-wise K/V | `   river  river  river river river river river river river river river river` | none (all INT4) | 1.00 (all INT4) |
| INT4 channel-wise K / token-wise V | `38757` | none (all INT4) | 1.00 (all INT4) |
| Hybrid: q-aware FP16 + INT2 | `38757` | 398 (15.1%) | 0.98 |

![selection masks](c_qualitative/KV-2048-end-0-00_selection_masks.png)

## KV-2048-end-2-00 (L_ctx = 2628, evidence tokens 2360–2385)

Evidence: `IMPORTANT RECORD: access code for CASE-2048-END-2-00 is 99331.`

Question: `What is the access code for CASE-2048-END-2-00? Reply with only five digits.<|im_end|>`

| Configuration | Generation | FP16 kept / layer | Evidence coverage |
|---|---|---|---|
| FP16 reference | `99331` | all | 1.00 |
| Sink+recent (FP16 eviction) | `99331` | 741 (28.2%) shared | 1.00 |
| Question-aware (FP16 eviction) | `99331` | 739 (28.1%) | 1.00 |
| INT4 token-wise K/V | `8845 warehouse river river river airport river river river  river airport river` | none (all INT4) | 1.00 (all INT4) |
| INT4 channel-wise K / token-wise V | `99331` | none (all INT4) | 1.00 (all INT4) |
| Hybrid: q-aware FP16 + INT2 | `99331` | 388 (14.8%) | 0.96 |

![selection masks](c_qualitative/KV-2048-end-2-00_selection_masks.png)

## KV-2048-end-8-00 (L_ctx = 2614, evidence tokens 2344–2369)

Evidence: `IMPORTANT RECORD: access code for CASE-2048-END-8-00 is 33634.`

Question: `What is the access code for CASE-2048-END-8-00? Reply with only five digits.<|im_end|>`

| Configuration | Generation | FP16 kept / layer | Evidence coverage |
|---|---|---|---|
| FP16 reference | `33634` | all | 1.00 |
| Sink+recent (FP16 eviction) | `33634` | 773 (29.6%) shared | 1.00 |
| Question-aware (FP16 eviction) | `33634` | 770 (29.5%) | 0.99 |
| INT4 token-wise K/V | `8 parcels  warehouse  warehouse 3 warehouse  warehouse 1 warehouse  warehouse` | none (all INT4) | 1.00 (all INT4) |
| INT4 channel-wise K / token-wise V | `33634` | none (all INT4) | 1.00 (all INT4) |
| Hybrid: q-aware FP16 + INT2 | `33634` | 374 (14.3%) | 0.92 |

![selection masks](c_qualitative/KV-2048-end-8-00_selection_masks.png)

## KV-2048-middle-0-00 (L_ctx = 2642, evidence tokens 1279–1305)

Evidence: `IMPORTANT RECORD: access code for CASE-2048-MIDDLE-0-00 is 32056.`

Question: `What is the access code for CASE-2048-MIDDLE-0-00? Reply with only five digits.<|im_end|>`

| Configuration | Generation | FP16 kept / layer | Evidence coverage |
|---|---|---|---|
| FP16 reference | `32056` | all | 1.00 |
| Sink+recent (FP16 eviction) | `12345` | 755 (28.6%) shared | 0.00 |
| Question-aware (FP16 eviction) | `32056` | 753 (28.5%) | 0.94 |
| INT4 token-wise K/V | ` river airport river river river river river river airport river river river river river river river` | none (all INT4) | 1.00 (all INT4) |
| INT4 channel-wise K / token-wise V | `32056` | none (all INT4) | 1.00 (all INT4) |
| Hybrid: q-aware FP16 + INT2 | `32056` | 402 (15.2%) | 0.92 |

![selection masks](c_qualitative/KV-2048-middle-0-00_selection_masks.png)

## KV-2048-middle-2-00 (L_ctx = 2635, evidence tokens 1282–1308)

Evidence: `IMPORTANT RECORD: access code for CASE-2048-MIDDLE-2-00 is 49115.`

Question: `What is the access code for CASE-2048-MIDDLE-2-00? Reply with only five digits.<|im_end|>`

| Configuration | Generation | FP16 kept / layer | Evidence coverage |
|---|---|---|---|
| FP16 reference | `49115` | all | 1.00 |
| Sink+recent (FP16 eviction) | `12345` | 748 (28.4%) shared | 0.00 |
| Question-aware (FP16 eviction) | `49115` | 746 (28.3%) | 0.92 |
| INT4 token-wise K/V | ` river river     river  river  river  river  river ` | none (all INT4) | 1.00 (all INT4) |
| INT4 channel-wise K / token-wise V | `49115` | none (all INT4) | 1.00 (all INT4) |
| Hybrid: q-aware FP16 + INT2 | `49115` | 395 (15.0%) | 0.88 |

![selection masks](c_qualitative/KV-2048-middle-2-00_selection_masks.png)

## KV-2048-middle-8-00 (L_ctx = 2613, evidence tokens 1271–1297)

Evidence: `IMPORTANT RECORD: access code for CASE-2048-MIDDLE-8-00 is 84561.`

Question: `What is the access code for CASE-2048-MIDDLE-8-00? Reply with only five digits.<|im_end|>`

| Configuration | Generation | FP16 kept / layer | Evidence coverage |
|---|---|---|---|
| FP16 reference | `84561` | all | 1.00 |
| Sink+recent (FP16 eviction) | `20488` | 772 (29.5%) shared | 0.00 |
| Question-aware (FP16 eviction) | `84561` | 769 (29.4%) | 0.88 |
| INT4 token-wise K/V | ` river river river river river river river river river river river river river river river river` | none (all INT4) | 1.00 (all INT4) |
| INT4 channel-wise K / token-wise V | `84561` | none (all INT4) | 1.00 (all INT4) |
| Hybrid: q-aware FP16 + INT2 | `84561` | 373 (14.3%) | 0.73 |

![selection masks](c_qualitative/KV-2048-middle-8-00_selection_masks.png)

## KV-2048-start-0-00 (L_ctx = 2633, evidence tokens 240–266)

Evidence: `IMPORTANT RECORD: access code for CASE-2048-START-0-00 is 26836.`

Question: `What is the access code for CASE-2048-START-0-00? Reply with only five digits.<|im_end|>`

| Configuration | Generation | FP16 kept / layer | Evidence coverage |
|---|---|---|---|
| FP16 reference | `26836` | all | 1.00 |
| Sink+recent (FP16 eviction) | `12345` | 746 (28.3%) shared | 0.00 |
| Question-aware (FP16 eviction) | `26836` | 744 (28.3%) | 0.93 |
| INT4 token-wise K/V | ` warehouse warehouse warehouse warehouse warehouse warehouse warehouse warehouse warehouse airport airport warehouse airport airport warehouse airport` | none (all INT4) | 1.00 (all INT4) |
| INT4 channel-wise K / token-wise V | `26836` | none (all INT4) | 1.00 (all INT4) |
| Hybrid: q-aware FP16 + INT2 | `26836` | 393 (14.9%) | 0.91 |

![selection masks](c_qualitative/KV-2048-start-0-00_selection_masks.png)

## KV-2048-start-2-00 (L_ctx = 2639, evidence tokens 241–267)

Evidence: `IMPORTANT RECORD: access code for CASE-2048-START-2-00 is 68251.`

Question: `What is the access code for CASE-2048-START-2-00? Reply with only five digits.<|im_end|>`

| Configuration | Generation | FP16 kept / layer | Evidence coverage |
|---|---|---|---|
| FP16 reference | `68251` | all | 1.00 |
| Sink+recent (FP16 eviction) | `12345` | 752 (28.5%) shared | 0.00 |
| Question-aware (FP16 eviction) | `68251` | 750 (28.4%) | 0.93 |
| INT4 token-wise K/V | `  warehouse  river river river  warehouse river river airport river river river river river` | none (all INT4) | 1.00 (all INT4) |
| INT4 channel-wise K / token-wise V | `68251` | none (all INT4) | 1.00 (all INT4) |
| Hybrid: q-aware FP16 + INT2 | `68251` | 399 (15.1%) | 0.90 |

![selection masks](c_qualitative/KV-2048-start-2-00_selection_masks.png)

## KV-2048-start-8-00 (L_ctx = 2607, evidence tokens 241–267)

Evidence: `IMPORTANT RECORD: access code for CASE-2048-START-8-00 is 67030.`

Question: `What is the access code for CASE-2048-START-8-00? Reply with only five digits.<|im_end|>`

| Configuration | Generation | FP16 kept / layer | Evidence coverage |
|---|---|---|---|
| FP16 reference | `67030` | all | 1.00 |
| Sink+recent (FP16 eviction) | `74262` | 766 (29.4%) shared | 0.00 |
| Question-aware (FP16 eviction) | `67030` | 764 (29.3%) | 0.93 |
| INT4 token-wise K/V | ` warehouse warehouse warehouse  warehouse  parcel  warehouse parcels 8 warehouse  warehouse ` | none (all INT4) | 1.00 (all INT4) |
| INT4 channel-wise K / token-wise V | `67030` | none (all INT4) | 1.00 (all INT4) |
| Hybrid: q-aware FP16 + INT2 | `67030` | 367 (14.1%) | 0.88 |

![selection masks](c_qualitative/KV-2048-start-8-00_selection_masks.png)

## KV-4096-end-0-00 (L_ctx = 5233, evidence tokens 4722–4747)

Evidence: `IMPORTANT RECORD: access code for CASE-4096-END-0-00 is 68534.`

Question: `What is the access code for CASE-4096-END-0-00? Reply with only five digits.<|im_end|>`

| Configuration | Generation | FP16 kept / layer | Evidence coverage |
|---|---|---|---|
| FP16 reference | `68534` | all | 1.00 |
| Sink+recent (FP16 eviction) | `68534` | 1506 (28.8%) shared | 1.00 |
| Question-aware (FP16 eviction) | `68534` | 1501 (28.7%) | 0.99 |
| INT4 token-wise K/V | `                ` | none (all INT4) | 1.00 (all INT4) |
| INT4 channel-wise K / token-wise V | `68534` | none (all INT4) | 1.00 (all INT4) |
| Hybrid: q-aware FP16 + INT2 | `68534` | 753 (14.4%) | 0.98 |

![selection masks](c_qualitative/KV-4096-end-0-00_selection_masks.png)

## KV-4096-end-2-00 (L_ctx = 5217, evidence tokens 4707–4732)

Evidence: `IMPORTANT RECORD: access code for CASE-4096-END-2-00 is 26084.`

Question: `What is the access code for CASE-4096-END-2-00? Reply with only five digits.<|im_end|>`

| Configuration | Generation | FP16 kept / layer | Evidence coverage |
|---|---|---|---|
| FP16 reference | `26084` | all | 1.00 |
| Sink+recent (FP16 eviction) | `26084` | 1490 (28.6%) shared | 1.00 |
| Question-aware (FP16 eviction) | `26084` | 1485 (28.5%) | 0.99 |
| INT4 token-wise K/V | `     warehouse warehouse river  river884    ` | none (all INT4) | 1.00 (all INT4) |
| INT4 channel-wise K / token-wise V | `26084` | none (all INT4) | 1.00 (all INT4) |
| Hybrid: q-aware FP16 + INT2 | `26084` | 737 (14.1%) | 0.97 |

![selection masks](c_qualitative/KV-4096-end-2-00_selection_masks.png)

## KV-4096-end-8-00 (L_ctx = 5201, evidence tokens 4694–4719)

Evidence: `IMPORTANT RECORD: access code for CASE-4096-END-8-00 is 59145.`

Question: `What is the access code for CASE-4096-END-8-00? Reply with only five digits.<|im_end|>`

| Configuration | Generation | FP16 kept / layer | Evidence coverage |
|---|---|---|---|
| FP16 reference | `59145` | all | 1.00 |
| Sink+recent (FP16 eviction) | `59145` | 1474 (28.3%) shared | 1.00 |
| Question-aware (FP16 eviction) | `59145` | 1469 (28.2%) | 0.99 |
| INT4 token-wise K/V | `                ` | none (all INT4) | 1.00 (all INT4) |
| INT4 channel-wise K / token-wise V | `59145` | none (all INT4) | 1.00 (all INT4) |
| Hybrid: q-aware FP16 + INT2 | `59145` | 721 (13.9%) | 0.96 |

![selection masks](c_qualitative/KV-4096-end-8-00_selection_masks.png)

## KV-4096-middle-0-00 (L_ctx = 5212, evidence tokens 2506–2532)

Evidence: `IMPORTANT RECORD: access code for CASE-4096-MIDDLE-0-00 is 30246.`

Question: `What is the access code for CASE-4096-MIDDLE-0-00? Reply with only five digits.<|im_end|>`

| Configuration | Generation | FP16 kept / layer | Evidence coverage |
|---|---|---|---|
| FP16 reference | `30246` | all | 1.00 |
| Sink+recent (FP16 eviction) | `12345` | 1485 (28.5%) shared | 0.00 |
| Question-aware (FP16 eviction) | `30246` | 1480 (28.4%) | 0.96 |
| INT4 token-wise K/V | `                ` | none (all INT4) | 1.00 (all INT4) |
| INT4 channel-wise K / token-wise V | `30246` | none (all INT4) | 1.00 (all INT4) |
| Hybrid: q-aware FP16 + INT2 | `30246` | 732 (14.0%) | 0.94 |

![selection masks](c_qualitative/KV-4096-middle-0-00_selection_masks.png)

## KV-4096-middle-2-00 (L_ctx = 5234, evidence tokens 2520–2546)

Evidence: `IMPORTANT RECORD: access code for CASE-4096-MIDDLE-2-00 is 89891.`

Question: `What is the access code for CASE-4096-MIDDLE-2-00? Reply with only five digits.<|im_end|>`

| Configuration | Generation | FP16 kept / layer | Evidence coverage |
|---|---|---|---|
| FP16 reference | `89891` | all | 1.00 |
| Sink+recent (FP16 eviction) | `12345` | 1507 (28.8%) shared | 0.00 |
| Question-aware (FP16 eviction) | `89891` | 1502 (28.7%) | 0.96 |
| INT4 token-wise K/V | ` warehouse  warehouse warehouse warehouse warehouse warehouse  warehouse warehouse warehouse warehouse warehouse warehouse warehouse warehouse` | none (all INT4) | 1.00 (all INT4) |
| INT4 channel-wise K / token-wise V | `89891` | none (all INT4) | 1.00 (all INT4) |
| Hybrid: q-aware FP16 + INT2 | `89891` | 754 (14.4%) | 0.94 |

![selection masks](c_qualitative/KV-4096-middle-2-00_selection_masks.png)

## KV-4096-middle-8-00 (L_ctx = 5209, evidence tokens 2506–2532)

Evidence: `IMPORTANT RECORD: access code for CASE-4096-MIDDLE-8-00 is 73510.`

Question: `What is the access code for CASE-4096-MIDDLE-8-00? Reply with only five digits.<|im_end|>`

| Configuration | Generation | FP16 kept / layer | Evidence coverage |
|---|---|---|---|
| FP16 reference | `73510` | all | 1.00 |
| Sink+recent (FP16 eviction) | `62526` | 1482 (28.5%) shared | 0.00 |
| Question-aware (FP16 eviction) | `73510` | 1477 (28.4%) | 0.95 |
| INT4 token-wise K/V | `  river  river warehouse  river  river river river river river river river river` | none (all INT4) | 1.00 (all INT4) |
| INT4 channel-wise K / token-wise V | `73510` | none (all INT4) | 1.00 (all INT4) |
| Hybrid: q-aware FP16 + INT2 | `73510` | 729 (14.0%) | 0.90 |

![selection masks](c_qualitative/KV-4096-middle-8-00_selection_masks.png)

## KV-4096-start-0-00 (L_ctx = 5217, evidence tokens 435–461)

Evidence: `IMPORTANT RECORD: access code for CASE-4096-START-0-00 is 45142.`

Question: `What is the access code for CASE-4096-START-0-00? Reply with only five digits.<|im_end|>`

| Configuration | Generation | FP16 kept / layer | Evidence coverage |
|---|---|---|---|
| FP16 reference | `45142` | all | 1.00 |
| Sink+recent (FP16 eviction) | `12345` | 1490 (28.6%) shared | 0.00 |
| Question-aware (FP16 eviction) | `45142` | 1485 (28.5%) | 0.94 |
| INT4 token-wise K/V | `       4        ` | none (all INT4) | 1.00 (all INT4) |
| INT4 channel-wise K / token-wise V | `45142` | none (all INT4) | 1.00 (all INT4) |
| Hybrid: q-aware FP16 + INT2 | `45142` | 737 (14.1%) | 0.92 |

![selection masks](c_qualitative/KV-4096-start-0-00_selection_masks.png)

## KV-4096-start-2-00 (L_ctx = 5214, evidence tokens 435–461)

Evidence: `IMPORTANT RECORD: access code for CASE-4096-START-2-00 is 17679.`

Question: `What is the access code for CASE-4096-START-2-00? Reply with only five digits.<|im_end|>`

| Configuration | Generation | FP16 kept / layer | Evidence coverage |
|---|---|---|---|
| FP16 reference | `17679` | all | 1.00 |
| Sink+recent (FP16 eviction) | `12345` | 1487 (28.5%) shared | 0.00 |
| Question-aware (FP16 eviction) | `17679` | 1482 (28.4%) | 0.94 |
| INT4 token-wise K/V | `    river river  river  river 111111` | none (all INT4) | 1.00 (all INT4) |
| INT4 channel-wise K / token-wise V | `17679` | none (all INT4) | 1.00 (all INT4) |
| Hybrid: q-aware FP16 + INT2 | `17679` | 734 (14.1%) | 0.91 |

![selection masks](c_qualitative/KV-4096-start-2-00_selection_masks.png)

## KV-4096-start-8-00 (L_ctx = 5201, evidence tokens 435–461)

Evidence: `IMPORTANT RECORD: access code for CASE-4096-START-8-00 is 21406.`

Question: `What is the access code for CASE-4096-START-8-00? Reply with only five digits.<|im_end|>`

| Configuration | Generation | FP16 kept / layer | Evidence coverage |
|---|---|---|---|
| FP16 reference | `21406` | all | 1.00 |
| Sink+recent (FP16 eviction) | `15576` | 1474 (28.3%) shared | 0.00 |
| Question-aware (FP16 eviction) | `21406` | 1469 (28.2%) | 0.93 |
| INT4 token-wise K/V | ` 6 river   river river  river   river river river river river` | none (all INT4) | 1.00 (all INT4) |
| INT4 channel-wise K / token-wise V | `21406` | none (all INT4) | 1.00 (all INT4) |
| Hybrid: q-aware FP16 + INT2 | `21406` | 721 (13.9%) | 0.89 |

![selection masks](c_qualitative/KV-4096-start-8-00_selection_masks.png)
