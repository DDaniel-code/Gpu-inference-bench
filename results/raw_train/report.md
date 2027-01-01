Jobs in these records: a40, a100, h200, a40-again, a40-32bit.

## Checked first

| Check | | What the records say |
|---|---|---|
| first loss | ok | a40 9.06123, a100 9.06123, h200 9.06124, a40-again 9.06123, a40-32bit 9.06113; expected 8.9 to 9.2 |
| held-out loss at step 1,000 | ok | a40 2.12803, a100 2.12698, h200 2.12399, a40-again 2.12086, a40-32bit 2.12776; has to be under 4.0 |
| every run ended by itself | ok | a40 ok, a100 ok, h200 ok, a40-again ok, a40-32bit ok |
| the token file is long enough | ok | 458,303,660 tokens; the run reads 393,216,001 |
| the same token file in every job | ok | 1 checksum(s) in 5 jobs: c3e30cfd0f98 |
| the same first weights in every job | ok | 1 checksum(s) in 5 jobs and 18 timed pieces: d04e5ad21eee |
| the same order of the text in every job | ok | 1 checksum(s) in 5 jobs: b372567d8770 |
| number of weights | ok | 29,676,544; the plan counts 29,676,544 |
| the card was busy during the main run (90 % or more) | ok | a40 98.4 %, a100 96.6 %, h200 91.9 %, a40-again 98.4 %, a40-32bit 99.5 % |
| the timed piece with the main run's setting agrees with the main run (within 5 %) | ok | a40 1.015 times the main run's usual step, a100 1.001 times the main run's usual step, h200 1.002 times the main run's usual step |
| the samples are read by a person |  | not something a program can check |

## Against the expectations

33 of 38 ranges hold.

| | Card | Expected | Measured | |
|---|---|---|---|---|
| Tokens in the training file, million | a40 | 440 to 540 | 458.3 | inside |
| Tokens in the training file, million | a100 | 440 to 540 | 458.3 | inside |
| Tokens in the training file, million | h200 | 440 to 540 | 458.3 | inside |
| Loss at the first step (ln 8192 = 9.01) | a40 | 8.9 to 9.2 | 9.06123 | inside |
| Loss at the first step (ln 8192 = 9.01) | a100 | 8.9 to 9.2 | 9.06123 | inside |
| Loss at the first step (ln 8192 = 9.01) | h200 | 8.9 to 9.2 | 9.06124 | inside |
| Training speed in the main run, thousand tokens a second | a40 | 120 to 500 | 280.9 | inside |
| Training speed in the main run, thousand tokens a second | a100 | 200 to 1000 | 632.6 | inside |
| Training speed in the main run, thousand tokens a second | h200 | 250 to 2500 | 1579.4 | inside |
| The same, against the next smaller card | a100 | 1.6 to 2.2 | 2.252 | **outside** |
| The same, against the next smaller card | h200 | 1.2 to 2.6 | 2.497 | inside |
| Card busy during the main run, % of the time | a40 | 90 to 100 | 98.4 | inside |
| Card busy during the main run, % of the time | a100 | 90 to 100 | 96.6 | inside |
| Card busy during the main run, % of the time | h200 | 50 to 100 | 91.9 | inside |
| Peak memory in the main run, GiB | a40 | 3 to 14 | 10.09 | inside |
| Peak memory in the main run, GiB | a100 | 3 to 14 | 10.3 | inside |
| Peak memory in the main run, GiB | h200 | 3 to 14 | 10.64 | inside |
| Mixed precision against 32-bit, both compiled, times as fast | a40 | 1.5 to 3.5 | 3.593 | **outside** |
| Mixed precision against 32-bit, both compiled, times as fast | a100 | 1.5 to 3.5 | 7.345 | **outside** |
| Mixed precision against 32-bit, both compiled, times as fast | h200 | 1.3 to 3.5 | 7.237 | **outside** |
| Compiled against not compiled, mixed precision, times as fast | a40 | 1 to 1.5 | 1.297 | inside |
| Compiled against not compiled, mixed precision, times as fast | a100 | 1 to 1.5 | 1.369 | inside |
| Compiled against not compiled, mixed precision, times as fast | h200 | 1 to 1.5 | 1.526 | **outside** |
| 16 sequences a step against 64, times as fast | a40 | 0.4 to 0.95 | 0.85 | inside |
| 16 sequences a step against 64, times as fast | a100 | 0.4 to 0.95 | 0.779 | inside |
| 16 sequences a step against 64, times as fast | h200 | 0.4 to 0.95 | 0.746 | inside |
| 256 sequences a step against 64, times as fast | a40 | 1 to 1.4 | 1.079 | inside |
| 256 sequences a step against 64, times as fast | a100 | 1 to 1.4 | 1.073 | inside |
| 256 sequences a step against 64, times as fast | h200 | 1.05 to 2.2 | 1.082 | inside |
| Held-out loss after the last step, nats per token | a40 | 1.2 to 1.8 | 1.41597 | inside |
| Held-out loss after the last step, nats per token | a100 | 1.2 to 1.8 | 1.41694 | inside |
| Held-out loss after the last step, nats per token | h200 | 1.2 to 1.8 | 1.41525 | inside |
| Lowest of the five loss levels that is reached | a40 | 1.5 to 2 | 1.5 | inside |
| Lowest of the five loss levels that is reached | a100 | 1.5 to 2 | 1.5 | inside |
| Lowest of the five loss levels that is reached | h200 | 1.5 to 2 | 1.5 | inside |
| Largest difference in that loss between two cards | all | 0 to 0.03 | 0.00169 | inside |
| Part C: difference in that loss between two runs on the A40 | a40 | 0 to 0.02 | 0.00064 | inside |
| Part D: difference in that loss between 32-bit and mixed, A40 | a40 | 0 to 0.03 | 0.00175 | inside |

## The runs

| Job | Ended | Arithmetic | Steps | Minutes of training | Minutes of the job | Tokens/s over the run | Tokens/s, a usual step | First step, s | Card busy, % | Peak memory, MiB | Held-out loss at the end | The same with 32-bit arithmetic | Loss per character |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a40 | ok | mixed | 12,000 | 23.3 | 25.7 | 280,879 | 283,509 | 16.0553 | 98.4 | 10333 | 1.41597 | 1.41576 | 0.34196 |
| a100 | ok | mixed | 12,000 | 10.4 | 11.9 | 632,636 | 650,288 | 16.4578 | 96.6 | 10543 | 1.41694 | 1.41673 | 0.3422 |
| h200 | ok | mixed | 12,000 | 4.1 | 5.0 | 1,579,410 | 1,659,139 | 11.5901 | 91.9 | 10893 | 1.41525 | 1.41503 | 0.34179 |
| a40-again | ok | mixed | 12,000 | 23.4 | 25.7 | 280,347 | 282,678 | 16.0134 | 98.4 | 10333 | 1.41533 | 1.41513 | 0.34181 |
| a40-32bit | ok | 32-bit | 12,000 | 83.8 | 89.0 | 78,228 | 78,138 | 14.1447 | 99.5 | 13933 | 1.41401 | 1.41401 | 0.34149 |

## When each level of held-out loss was first reached

Step of the evaluation, and the minutes of training up to it. An evaluation comes every few hundred steps, so the time cannot be read more finely than that.

| Level | a40 | a100 | h200 | a40-again | a40-32bit |
|---|---|---|---|---|---|
| 3 | step 500, 1.2 min | step 500, 0.7 min | step 500, 0.4 min | step 500, 1.2 min | step 500, 3.6 min |
| 2.5 | step 750, 1.7 min | step 750, 0.9 min | step 750, 0.4 min | step 750, 1.7 min | step 750, 5.3 min |
| 2 | step 1,500, 3.1 min | step 1,500, 1.5 min | step 1,500, 0.7 min | step 1,500, 3.1 min | step 1,500, 10.6 min |
| 1.75 | step 3,250, 6.5 min | step 3,250, 3.0 min | step 3,250, 1.3 min | step 3,250, 6.5 min | step 3,250, 22.8 min |
| 1.5 | step 10,000, 19.5 min | step 10,250, 8.9 min | step 10,000, 3.5 min | step 10,000, 19.5 min | step 10,000, 69.8 min |

## Written samples against those of the A40 run

| Job | Opening | Way | Tokens the same from the start | Tokens the same in place |
|---|---|---|---|---|
| a100 | 1 | greedy | 5 of 200 | 10 of 200 |
| a100 | 1 | temperature 0.8, seed 0 | 17 of 200 | 21 of 200 |
| a100 | 2 | greedy | 4 of 200 | 11 of 200 |
| a100 | 2 | temperature 0.8, seed 0 | 2 of 200 | 7 of 200 |
| a100 | 3 | greedy | 5 of 200 | 16 of 200 |
| a100 | 3 | temperature 0.8, seed 0 | 1 of 200 | 9 of 200 |
| a100 | 4 | greedy | 4 of 200 | 6 of 200 |
| a100 | 4 | temperature 0.8, seed 0 | 1 of 200 | 8 of 200 |
| h200 | 1 | greedy | 7 of 200 | 10 of 200 |
| h200 | 1 | temperature 0.8, seed 0 | 0 of 200 | 6 of 200 |
| h200 | 2 | greedy | 2 of 200 | 10 of 200 |
| h200 | 2 | temperature 0.8, seed 0 | 2 of 200 | 14 of 200 |
| h200 | 3 | greedy | 1 of 200 | 2 of 200 |
| h200 | 3 | temperature 0.8, seed 0 | 1 of 200 | 9 of 200 |
| h200 | 4 | greedy | 4 of 200 | 8 of 200 |
| h200 | 4 | temperature 0.8, seed 0 | 1 of 200 | 10 of 200 |
| a40-again | 1 | greedy | 5 of 200 | 14 of 200 |
| a40-again | 1 | temperature 0.8, seed 0 | 17 of 200 | 21 of 200 |
| a40-again | 2 | greedy | 2 of 200 | 11 of 200 |
| a40-again | 2 | temperature 0.8, seed 0 | 7 of 200 | 12 of 200 |
| a40-again | 3 | greedy | 5 of 200 | 11 of 200 |
| a40-again | 3 | temperature 0.8, seed 0 | 0 of 200 | 1 of 200 |
| a40-again | 4 | greedy | 4 of 200 | 9 of 200 |
| a40-again | 4 | temperature 0.8, seed 0 | 1 of 200 | 21 of 200 |
| a40-32bit | 1 | greedy | 5 of 200 | 43 of 200 |
| a40-32bit | 1 | temperature 0.8, seed 0 | 0 of 200 | 12 of 200 |
| a40-32bit | 2 | greedy | 2 of 200 | 8 of 200 |
| a40-32bit | 2 | temperature 0.8, seed 0 | 7 of 200 | 16 of 200 |
| a40-32bit | 3 | greedy | 5 of 200 | 7 of 200 |
| a40-32bit | 3 | temperature 0.8, seed 0 | 1 of 200 | 6 of 200 |
| a40-32bit | 4 | greedy | 0 of 200 | 5 of 200 |
| a40-32bit | 4 | temperature 0.8, seed 0 | 1 of 200 | 4 of 200 |

## The timed pieces

| Job | Arithmetic | Compiled | Sequences a step | | ms a step | Tokens/s | Peak memory, MiB | Card busy, % | First step, s |
|---|---|---|---|---|---|---|---|---|---|
| a40 | 32-bit | no | 64 | ok | 432.3 | 75,806 | 13,670 | 99.8 | 0.44452 |
| a40 | 32-bit | yes | 64 | ok | 409.2 | 80,079 | 12,648 | 99.8 | 9.66657 |
| a40 | mixed | no | 64 | ok | 147.8 | 221,780 | 9,602 | 100 | 0.14835 |
| a40 | mixed | yes | 64 | ok | 113.9 | 287,716 | 7,553 | 99.9 | 10.135 |
| a40 | mixed | yes | 16 | ok | 33.5 | 244,610 | 2,873 | 98.7 | 11.4108 |
| a40 | mixed | yes | 256 | ok | 422.1 | 310,553 | 26,307 | 99.7 | 12.3685 |
| a100 | 32-bit | no | 64 | ok | 380.1 | 86,209 | 13,675 | 100 | 0.39651 |
| a100 | 32-bit | yes | 64 | ok | 369.6 | 88,658 | 12,649 | 100 | 9.86138 |
| a100 | mixed | no | 64 | ok | 68.9 | 475,657 | 9,603 | 99.1 | 0.08939 |
| a100 | mixed | yes | 64 | ok | 50.3 | 651,192 | 7,555 | 99 | 10.1537 |
| a100 | mixed | yes | 16 | ok | 16.1 | 507,559 | 2,873 | 97 | 11.4864 |
| a100 | mixed | yes | 256 | ok | 187.7 | 698,417 | 26,309 | 99.9 | 12.4311 |
| h200 | 32-bit | no | 64 | ok | 150.2 | 218,148 | 13,719 | 99.6 | 0.16201 |
| h200 | 32-bit | yes | 64 | ok | 142.7 | 229,613 | 12,692 | 99.8 | 6.08563 |
| h200 | mixed | no | 64 | ok | 30.1 | 1,088,638 | 9,648 | 98.3 | 0.03398 |
| h200 | mixed | yes | 64 | ok | 19.7 | 1,661,663 | 7,598 | 97 | 6.60631 |
| h200 | mixed | yes | 16 | ok | 6.6 | 1,239,334 | 2,917 | 89 | 8.0346 |
| h200 | mixed | yes | 256 | ok | 72.9 | 1,797,230 | 26,352 | 98.7 | 7.94751 |
