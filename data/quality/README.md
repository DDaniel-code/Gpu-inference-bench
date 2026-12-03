# Quality question set

`questions.jsonl` holds 450 four-option multiple-choice questions with answer keys, in three
difficulty steps of 150 questions each. `scripts/build_quality_set.py` rebuilds the file from the
sources below (pinned revisions, fixed sampling seed 20261202).

| Step | Source | Hub dataset and revision | Licence |
|---|---|---|---|
| easy | ARC-Easy, test split | `allenai/ai2_arc` @ `210d026f` | CC BY-SA 4.0 |
| medium | ARC-Challenge, test split | `allenai/ai2_arc` @ `210d026f` | CC BY-SA 4.0 |
| hard | MMLU, test split, all subjects | `cais/mmlu` @ `c30699e8` | MIT |

ARC: Clark et al., "Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge",
2018. MMLU: Hendrycks et al., "Measuring Massive Multitask Language Understanding", ICLR 2021.
The questions are unchanged apart from trimming whitespace and renaming option labels to A-D; the
ARC rows remain under CC BY-SA 4.0.

SHA-256 of `questions.jsonl`: `4b4db11ce68e3e072ddac2e65bb32d6ab30b596d4e51ad5c53190d8aa6390134`

These are public test sets, so a model may have seen them in training. The numbers are a sanity
check that the three models answer at a comparable level, not a leaderboard.
