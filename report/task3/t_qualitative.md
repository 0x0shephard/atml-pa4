# Representative matched-prompt continuations (standalone sampled answers)

Same prompt and repetition (rep 0, same sampling seed per batch) across models; outputs truncated to 400 characters. Selected automatically by the rules stated per example.

## GSM8K-0011 — math: original draft correct, both on-policy students wrong

Gold answer: `100`

| model | correct | format | contains | tokens | output (truncated) |
|---|---|---|---|---|---|
| target | True | - | - | 213 | To determine how many barrels of wine Josie's farm produces per year, we need to follow these steps:  1. Calculate the total amount of grapes produced by the farm annually. 2. Determine how many barrels of wine are produced from the total amount of grapes.  First, we know that each acre produces 5 tons of grapes per year. Josie's farm is 10 acres. So, the total amount of grapes produced by the far |
| original | True | - | - | 212 | To determine the number of barrels of wine Josie's farm produces per year, we need to follow these steps:  1. Calculate the total number of tons of grapes生产的toys per year. 2. Use the grapes per ton figure to determine the total number of barrels of wines.  First, we find the total number of tons of grapes produced by her farm. Given that the farm has 10 acres, each acre produces 5 tons of grapes p |
| offpolicy_s6304 | True | - | - | 191 | To determine the number of barrels of wine Josie's farm produces per year, we need to follow these steps:  1. Calculate the total number of tons of grapes生产的toys per year. 2. Use the grapes per ton figure to determine the total number of barrels of wines.  First, we find out how many tons of grapes Josie's farm produces per year by multiplying the number of acres by the grapes per acre: \[ 10 \tex |
| offpolicy_s6305 | False | - | - | 286 | To determine the number of barrels of wine Josie's farm produces per year, we need to follow these steps:  1. Calculate the total number of tons of grapes生产的toys per year. 2. Convert the total tons of grapes to barrels using the provided conversion that 2000.5 tons equals 5 barrels.  First, we need to find out how many tons of grapes Josie's farm sells each year, given that she sells each ton for  |
| onpolicy_s6304 | False | - | - | 412 | To determine the number of barrels of wine Josie's farm produces per year, we can follow these steps:  1. Calculate the total amount of grapes produced by the farm annually. 2. Determine how many barrels of wine are produced from the total amount of grapes.  First, we need to find out how many tons of grapes Josie grows each year. Since each acre produces 5 tons of grapes per year, the total numbe |
| onpolicy_s6305 | False | - | - | 197 | To determine the number of barrels of wine Josie's farm produces per year, we can follow these steps:  1. Calculate the total amount of grapes produced per year. 2. Use that to find the total number of barrels produced per year.  First, we need to calculate the total amount of grapes produced. Each acre produces 5 tons of grapes per year, and Josie has 10 acres of grapes.   Total tons of grapes =  |

## SHORT-familiar-0001 — familiar extraction: answer present but strict format violated (offpolicy_s6304)

Gold answer: `888`

| model | correct | format | contains | tokens | output (truncated) |
|---|---|---|---|---|---|
| target | False | False | True | 32 (cap) | The number of crates purchased is already given in the invoice as 888. Since 888 is an integer, the answer to how many crates |
| original | False | False | True | 32 (cap) | To determine how many crates were purchased given that you made a transfer to collect the full amount of 888 crates and that you had a transfer amount of |
| offpolicy_s6304 | False | False | True | 32 (cap) | The number of crates purchased is already given in the invoice as 888 crates. Since this is a straightforward multiplication problem, the answer is already straightforward: |
| offpolicy_s6305 | False | False | True | 32 (cap) | The number of crates purchased is already given in the invoice as 888 crates. Since this is a straightforward multiplication problem, the answer is already straightforward: |
| onpolicy_s6304 | False | False | True | 32 (cap) | The number of crates purchased is already given in the invoice as 888 crates. Since this number is just a string containing the number of crates, it |
| onpolicy_s6305 | False | False | True | 32 (cap) | The number of crates purchased is already given in the invoice as 888 crates. Since this is a straightforward multiplication and should not require additional verification, the |
