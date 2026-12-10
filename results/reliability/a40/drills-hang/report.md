Fault drills on the vllm server: 2 repeats per fault, probe every 1.0 s with a timeout of 10.0 s, failed after 2 bad probes in a row, recovered after 3 correct answers in a row.

| Fault | Repeats | Detected | Recovered | Seconds to detect: median (range) | Seconds to recover: median (range) | Restarts that failed | Detected as | Requests failed during the incidents | Requests failed after recovery was declared |
|---|---|---|---|---|---|---|---|---|---|
| hang | 2 | 2 | 2 | 20.48 (20.08 to 20.87) | 117.25 (117.13 to 117.36) | 0 | timeout | 231 of 235 | 0 of 724 |

Where the time to recover went, median seconds of each part:

| Fault | Detect | Starts that failed, and pauses | Stop the old processes | Start until ready | First correct answer | Rest of the verification |
|---|---|---|---|---|---|---|
| hang | 20.48 | 0.00 | 2.16 | 92.55 | 0.04 | 2.02 |
