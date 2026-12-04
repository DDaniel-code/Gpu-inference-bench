# Measurements that were set aside

Records in this directory are complete but are not part of the summary, tables or figures.

## h200/qwen2.5-7b__hf and h200/hermes3-llama3.1-8b__vllm (2026-12-04, 20:44 to 21:08 UTC)

During these two stages of the first complete H200 job the inference server stopped several times
in the middle of a timed repeat while the GPU sat idle. Example: Hermes 3, 2k-token prompts,
16 concurrent requests took 3.12 s, 3.12 s and 17.45 s in the three repeats; in the third the GPU
reported 0 % utilisation for about 14 s (`gpu_samples_*.csv.gz` of the run) and vLLM's own
ten-second status line is missing for that time. In the Transformers stage the first repeat of every
cell was 6 to 40 % slower than the other two. The Qwen2.5/vLLM stage before (20:39 to 20:43) and the
Granite/vLLM stage after (21:12 to 21:18) in the same job do not show this: their repeats agree
within 1.2 %.

A stall with an idle GPU is something the host did to the server process, not a property of the GPU,
so the means of these cells would misstate the card. The cause is not established. The server was
writing its log to a network file system at the time; later jobs keep that log on node-local storage.
Both stages were queued again. Nothing was removed from the records here.
