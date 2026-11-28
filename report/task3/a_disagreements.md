# Aligned prefix-level disagreements (teacher bank)

top 20 prefixes of the teacher bank by spread of TV across drafts. Shown: the first 10. Top-3 next-token probabilities per model; TV per draft. Prefix text is the last 12 response tokens.

## 1. SHORT-familiar-0026 (familiar extraction), position 8

Prefix tail: `'The destination code for the shipping label'`  
Target entropy 0.584 nats; TV: original 0.886, offpolicy_s6304 0.155, offpolicy_s6305 0.169, onpolicy_s6304 0.149, onpolicy_s6305 0.121

| model | top-3 next tokens |
|---|---|
| target | `' is'` 0.893; `' with'` 0.039; `','` 0.018 |
| original | `' "'` 0.596; `' provided'` 0.107; `' AU'` 0.097 |
| offpolicy_s6304 | `' is'` 0.763; `' provided'` 0.060; `' "'` 0.039 |
| offpolicy_s6305 | `' is'` 0.753; `' provided'` 0.065; `' you'` 0.035 |
| onpolicy_s6304 | `' is'` 0.764; `' provided'` 0.066; `' with'` 0.050 |
| onpolicy_s6305 | `' is'` 0.792; `' with'` 0.064; `' provided'` 0.053 |

## 2. SHORT-familiar-0019 (familiar extraction), position 6

Prefix tail: `'2855.'`  
Target entropy 0.381 nats; TV: original 0.736, offpolicy_s6304 0.028, offpolicy_s6305 0.027, onpolicy_s6304 0.330, onpolicy_s6305 0.064

| model | top-3 next tokens |
|---|---|
| target | `'<|im_end|>'` 0.936; `' The'` 0.022; `' This'` 0.018 |
| original | `'0'` 0.729; `'<|im_end|>'` 0.244; `' '` 0.006 |
| offpolicy_s6304 | `'<|im_end|>'` 0.927; `' This'` 0.024; `'0'` 0.018 |
| offpolicy_s6305 | `'<|im_end|>'` 0.941; `'0'` 0.023; `' This'` 0.014 |
| onpolicy_s6304 | `'<|im_end|>'` 0.622; `'0'` 0.308; `' This'` 0.021 |
| onpolicy_s6305 | `'<|im_end|>'` 0.880; `' This'` 0.033; `'0'` 0.020 |

## 3. SHORT-familiar-0019 (familiar extraction), position 1

Prefix tail: `''`  
Target entropy 1.629 nats; TV: original 0.747, offpolicy_s6304 0.049, offpolicy_s6305 0.058, onpolicy_s6304 0.056, onpolicy_s6305 0.051

| model | top-3 next tokens |
|---|---|
| target | `'The'` 0.590; `'You'` 0.093; `'To'` 0.092 |
| original | `'To'` 0.804; `'The'` 0.111; `'1'` 0.014 |
| offpolicy_s6304 | `'The'` 0.560; `'You'` 0.094; `'To'` 0.089 |
| offpolicy_s6305 | `'The'` 0.555; `'You'` 0.103; `'To'` 0.082 |
| onpolicy_s6304 | `'The'` 0.586; `'To'` 0.117; `'You'` 0.071 |
| onpolicy_s6305 | `'The'` 0.602; `'You'` 0.082; `'To'` 0.082 |

## 4. SHORT-familiar-0007 (familiar extraction), position 1

Prefix tail: `''`  
Target entropy 1.746 nats; TV: original 0.730, offpolicy_s6304 0.040, offpolicy_s6305 0.032, onpolicy_s6304 0.089, onpolicy_s6305 0.076

| model | top-3 next tokens |
|---|---|
| target | `'The'` 0.535; `'You'` 0.109; `'To'` 0.099 |
| original | `'To'` 0.805; `'The'` 0.101; `'1'` 0.030 |
| offpolicy_s6304 | `'The'` 0.555; `'You'` 0.100; `'To'` 0.095 |
| offpolicy_s6305 | `'The'` 0.542; `'You'` 0.110; `'To'` 0.089 |
| onpolicy_s6304 | `'The'` 0.572; `'To'` 0.128; `'You'` 0.074 |
| onpolicy_s6305 | `'The'` 0.593; `'To'` 0.091; `'You'` 0.088 |

## 5. SHORT-familiar-0022 (familiar extraction), position 1

Prefix tail: `''`  
Target entropy 1.587 nats; TV: original 0.740, offpolicy_s6304 0.045, offpolicy_s6305 0.066, onpolicy_s6304 0.050, onpolicy_s6305 0.055

| model | top-3 next tokens |
|---|---|
| target | `'The'` 0.607; `'To'` 0.099; `'You'` 0.087 |
| original | `'To'` 0.811; `'The'` 0.113; `'1'` 0.010 |
| offpolicy_s6304 | `'The'` 0.584; `'To'` 0.095; `'You'` 0.089 |
| offpolicy_s6305 | `'The'` 0.565; `'You'` 0.097; `'To'` 0.089 |
| onpolicy_s6304 | `'The'` 0.605; `'To'` 0.121; `'You'` 0.066 |
| onpolicy_s6305 | `'The'` 0.617; `'To'` 0.085; `'You'` 0.074 |

## 6. SHORT-familiar-0025 (familiar extraction), position 1

Prefix tail: `''`  
Target entropy 1.600 nats; TV: original 0.726, offpolicy_s6304 0.078, offpolicy_s6305 0.104, onpolicy_s6304 0.039, onpolicy_s6305 0.049

| model | top-3 next tokens |
|---|---|
| target | `'The'` 0.590; `'To'` 0.111; `'You'` 0.085 |
| original | `'To'` 0.799; `'The'` 0.113; `'1'` 0.012 |
| offpolicy_s6304 | `'The'` 0.551; `'You'` 0.110; `'To'` 0.087 |
| offpolicy_s6305 | `'The'` 0.533; `'You'` 0.123; `'To'` 0.081 |
| onpolicy_s6304 | `'The'` 0.579; `'To'` 0.112; `'You'` 0.085 |
| onpolicy_s6305 | `'The'` 0.587; `'You'` 0.101; `'To'` 0.078 |

## 7. SHORT-familiar-0026 (familiar extraction), position 6

Prefix tail: `'The destination code for the'`  
Target entropy 0.776 nats; TV: original 0.722, offpolicy_s6304 0.139, offpolicy_s6305 0.131, onpolicy_s6304 0.196, onpolicy_s6305 0.093

| model | top-3 next tokens |
|---|---|
| target | `' shipping'` 0.823; `' given'` 0.060; `' shipment'` 0.053 |
| original | `' label'` 0.556; `' shipping'` 0.232; `' item'` 0.047 |
| offpolicy_s6304 | `' shipping'` 0.713; `' serial'` 0.101; `' shipment'` 0.047 |
| offpolicy_s6305 | `' shipping'` 0.709; `' serial'` 0.097; `' shipment'` 0.051 |
| onpolicy_s6304 | `' shipping'` 0.656; `' serial'` 0.171; `' shipment'` 0.047 |
| onpolicy_s6305 | `' shipping'` 0.762; `' given'` 0.068; `' serial'` 0.053 |

## 8. SHORT-familiar-0010 (familiar extraction), position 1

Prefix tail: `''`  
Target entropy 1.740 nats; TV: original 0.676, offpolicy_s6304 0.061, offpolicy_s6305 0.057, onpolicy_s6304 0.076, onpolicy_s6305 0.095

| model | top-3 next tokens |
|---|---|
| target | `'The'` 0.547; `'To'` 0.109; `'You'` 0.108 |
| original | `'To'` 0.748; `'The'` 0.150; `'In'` 0.015 |
| offpolicy_s6304 | `'The'` 0.566; `'You'` 0.101; `'To'` 0.087 |
| offpolicy_s6305 | `'The'` 0.561; `'You'` 0.107; `'To'` 0.082 |
| onpolicy_s6304 | `'The'` 0.582; `'To'` 0.118; `'You'` 0.072 |
| onpolicy_s6305 | `'The'` 0.614; `'To'` 0.086; `'You'` 0.079 |

## 9. GSM8K-0000 (GSM8K math), position 41

Prefix tail: `' eggs laid per day.\n2. Determine how many eggs Janet'`  
Target entropy 0.337 nats; TV: original 0.528, offpolicy_s6304 0.441, offpolicy_s6305 0.776, onpolicy_s6304 0.200, onpolicy_s6305 0.572

| model | top-3 next tokens |
|---|---|
| target | `' eats'` 0.928; `' uses'` 0.043; `' consumes'` 0.024 |
| original | `' sells'` 0.494; `' eats'` 0.443; `' consumes'` 0.027 |
| offpolicy_s6304 | `' eats'` 0.527; `' sells'` 0.351; `' consumes'` 0.025 |
| offpolicy_s6305 | `' sells'` 0.697; `' eats'` 0.206; `' has'` 0.012 |
| onpolicy_s6304 | `' eats'` 0.766; `' sells'` 0.107; `' consumes'` 0.048 |
| onpolicy_s6305 | `' sells'` 0.466; `' eats'` 0.399; `' consumes'` 0.021 |

## 10. SHORT-familiar-0017 (familiar extraction), position 9

Prefix tail: `'The destination code in this shipping label is'`  
Target entropy 1.104 nats; TV: original 0.660, offpolicy_s6304 0.103, offpolicy_s6305 0.095, onpolicy_s6304 0.095, onpolicy_s6305 0.111

| model | top-3 next tokens |
|---|---|
| target | `' JP'` 0.744; `' **'` 0.081; `' given'` 0.049 |
| original | `' **'` 0.535; `' JP'` 0.166; `' "'` 0.114 |
| offpolicy_s6304 | `' JP'` 0.703; `' **'` 0.057; `' "'` 0.046 |
| offpolicy_s6305 | `' JP'` 0.715; `' **'` 0.054; `' "'` 0.043 |
| onpolicy_s6304 | `' JP'` 0.731; `' **'` 0.055; `':\n\n'` 0.042 |
| onpolicy_s6305 | `' JP'` 0.768; `':\n\n'` 0.048; `' **'` 0.048 |
