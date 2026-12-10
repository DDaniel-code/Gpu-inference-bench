Fault drills on the vllm server: 1 repeats per fault, probe every 1.0 s with a timeout of 10.0 s, failed after 2 bad probes in a row, recovered after 3 correct answers in a row.

| Fault | Repeats | Detected | Recovered | Seconds to detect: median (range) | Seconds to recover: median (range) | Restarts that failed | Detected as | Requests failed during the incidents | Requests failed after recovery was declared |
|---|---|---|---|---|---|---|---|---|---|
| memory-held | 1 | 1 | 1 | 3.32 (3.32 to 3.32) | 342.69 (342.69 to 342.69) | 1 | process exited | 337 of 343 | 0 of 137 |

Where the time to recover went, median seconds of each part:

| Fault | Detect | Starts that failed, and pauses | Stop the old processes | Start until ready | First correct answer | Rest of the verification |
|---|---|---|---|---|---|---|
| memory-held | 3.32 | 244.28 | 0.00 | 93.06 | 0.03 | 2.00 |
