# Measurements that were set aside

Records in this directory are complete but are not part of the summary, tables or figures. Both
stages were measured again in a later job; the later measurement is the one in `results/raw/h200/`.

## h200/hermes3-llama3.1-8b__vllm (2026-12-04, 21:02 to 21:08 UTC): disturbed

During this stage the inference server stopped several times in the middle of a timed repeat while
the GPU sat idle. Example: 2k-token prompts with 16 concurrent requests took 3.12 s, 3.12 s and
17.45 s in the three repeats; in the third the GPU reported 0 % utilisation for about 14 s and
vLLM's own ten-second status line is missing for that time. The Qwen2.5/vLLM stage before (20:39 to
20:43) and the Granite/vLLM stage after (21:12 to 21:18) in the same job do not show this.

A stall with an idle GPU is something the host did to the server process, not a property of the GPU,
so the means of these cells would misstate the card. The cause is not established; what the records
support and rule out is in [the review](../../../incidents/2026-12-04-server-stalls.md). The server was
writing its log to a network file system at the time; later jobs keep that log on node-local
storage. In the second measurement (2026-12-05, 18:28 to 18:32 UTC) the three repeats of every cell
agree within 0.8 %.

## h200/qwen2.5-7b__hf (2026-12-04, 20:44 to 20:55 UTC): not disturbed after all

In this stage the first timed repeat of every cell was slower than the other two, which looked like
the same disturbance. The second measurement a day later (2026-12-05, 18:11 to 18:23 UTC) shows the
same pattern, and the two runs agree repeat by repeat (within 3 % in 25 of 36 repeats, within 7 %
in 32, the rest within 26 %). So this is how the Transformers baseline behaves on this card, not a disturbance: it
is slower the first time it sees a prompt. The first run is kept here for that comparison; the
summary uses the second one.
