Jobs in these records: h200.

## Checked first

| Check | | What the records say |
|---|---|---|
| first loss | ok | h200 9.06124; expected 8.9 to 9.2 |
| held-out loss at step 1,000 | ok | h200 2.12399; has to be under 4.0 |
| every run ended by itself | ok | h200 ok |
| the token file is long enough | ok | 458,303,660 tokens; the run reads 393,216,001 |
| the same token file in every job | ok | 1 checksum(s) in 1 jobs: c3e30cfd0f98 |
| the same first weights in every job | ok | 1 checksum(s) in 1 jobs and 6 timed pieces: d04e5ad21eee |
| the same order of the text in every job | ok | 1 checksum(s) in 1 jobs: b372567d8770 |
| number of weights | ok | 29,676,544; the plan counts 29,676,544 |
| the card was busy during the main run (90 % or more) | ok | h200 91.9 % |
| the timed piece with the main run's setting agrees with the main run (within 5 %) | ok | h200 1.002 times the main run's usual step |
| the samples are read by a person |  | not something a program can check |

## Against the expectations

9 of 11 ranges hold. Not measured yet: against_smaller, between_cards, again, full_precision.

| | Card | Expected | Measured | |
|---|---|---|---|---|
| Tokens in the training file, million | h200 | 440 to 540 | 458.3 | inside |
| Loss at the first step (ln 8192 = 9.01) | h200 | 8.9 to 9.2 | 9.06124 | inside |
| Training speed in the main run, thousand tokens a second | h200 | 250 to 2500 | 1579.4 | inside |
| Card busy during the main run, % of the time | h200 | 50 to 100 | 91.9 | inside |
| Peak memory in the main run, GiB | h200 | 3 to 14 | 10.64 | inside |
| Mixed precision against 32-bit, both compiled, times as fast | h200 | 1.3 to 3.5 | 7.237 | **outside** |
| Compiled against not compiled, mixed precision, times as fast | h200 | 1 to 1.5 | 1.526 | **outside** |
| 16 sequences a step against 64, times as fast | h200 | 0.4 to 0.95 | 0.746 | inside |
| 256 sequences a step against 64, times as fast | h200 | 1.05 to 2.2 | 1.082 | inside |
| Held-out loss after the last step, nats per token | h200 | 1.2 to 1.8 | 1.41525 | inside |
| Lowest of the five loss levels that is reached | h200 | 1.5 to 2 | 1.5 | inside |

## The runs

| Job | Ended | Arithmetic | Steps | Minutes of training | Minutes of the job | Tokens/s over the run | Tokens/s, a usual step | First step, s | Card busy, % | Peak memory, MiB | Held-out loss at the end | The same with 32-bit arithmetic | Loss per character |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| h200 | ok | mixed | 12,000 | 4.1 | 5.0 | 1,579,410 | 1,659,139 | 11.5901 | 91.9 | 10893 | 1.41525 | 1.41503 | 0.34179 |

## When each level of held-out loss was first reached

Step of the evaluation, and the minutes of training up to it. An evaluation comes every few hundred steps, so the time cannot be read more finely than that.

| Level | h200 |
|---|---|
| 3 | step 500, 0.4 min |
| 2.5 | step 750, 0.4 min |
| 2 | step 1,500, 0.7 min |
| 1.75 | step 3,250, 1.3 min |
| 1.5 | step 10,000, 3.5 min |

## The timed pieces

| Job | Arithmetic | Compiled | Sequences a step | | ms a step | Tokens/s | Peak memory, MiB | Card busy, % | First step, s |
|---|---|---|---|---|---|---|---|---|---|
| h200 | 32-bit | no | 64 | ok | 150.2 | 218,148 | 13,719 | 99.6 | 0.16201 |
| h200 | 32-bit | yes | 64 | ok | 142.7 | 229,613 | 12,692 | 99.8 | 6.08563 |
| h200 | mixed | no | 64 | ok | 30.1 | 1,088,638 | 9,648 | 98.3 | 0.03398 |
| h200 | mixed | yes | 64 | ok | 19.7 | 1,661,663 | 7,598 | 97 | 6.60631 |
| h200 | mixed | yes | 16 | ok | 6.6 | 1,239,334 | 2,917 | 89 | 8.0346 |
| h200 | mixed | yes | 256 | ok | 72.9 | 1,797,230 | 26,352 | 98.7 | 7.94751 |
