Fault drills on the vllm server: 2 repeats per fault, probe every 1.0 s with a timeout of 10.0 s, failed after 2 bad probes in a row, recovered after 3 correct answers in a row.

| Fault | Repeats | Detected | Recovered | Seconds to detect: median (range) | Seconds to recover: median (range) | Restarts that failed | Detected as | Requests failed during the incidents | Requests failed after recovery was declared |
|---|---|---|---|---|---|---|---|---|---|
| kill | 2 | 2 | 2 | 1.02 (0.98 to 1.06) | 97.66 (95.20 to 100.13) | 0 | process exited | 190 of 196 | 0 of 763 |

Where the time to recover went, median seconds of each part:

| Fault | Detect | Starts that failed, and pauses | Stop the old processes | Start until ready | First correct answer | Rest of the verification |
|---|---|---|---|---|---|---|
| kill | 1.02 | 0.00 | 0.02 | 94.55 | 0.07 | 2.00 |
