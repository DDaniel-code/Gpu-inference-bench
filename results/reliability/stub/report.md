Fault drills on the stub server: 5 repeats per fault, probe every 0.5 s with a timeout of 2.0 s, failed after 2 bad probes in a row, recovered after 3 correct answers in a row.

| Fault | Repeats | Detected | Recovered | Seconds to detect: median (range) | Seconds to recover: median (range) | Restarts that failed | Detected as | Requests failed during the incidents | Requests failed after recovery was declared |
|---|---|---|---|---|---|---|---|---|---|
| kill | 5 | 5 | 5 | 0.22 (0.04 to 0.50) | 1.77 (1.66 to 2.07) | 0 | process exited | 35 of 90 | 0 of 507 |
| hang | 5 | 5 | 5 | 4.12 (4.08 to 4.44) | 5.67 (5.58 to 5.95) | 0 | timeout | 234 of 287 | 0 of 311 |
| errors | 5 | 5 | 5 | 0.84 (0.53 to 0.94) | 2.41 (2.09 to 2.50) | 0 | HTTP 500 | 60 of 115 | 0 of 484 |
| slow | 5 | 5 | 5 | 3.47 (3.08 to 3.54) | 4.94 (4.54 to 5.05) | 0 | slow | 95 of 246 | 0 of 352 |
| memory-held | 5 | 5 | 5 | 0.28 (0.17 to 0.32) | 6.35 (6.33 to 7.65) | 16 | process exited | 276 of 329 | 0 of 267 |

Where the time to recover went, median seconds of each part:

| Fault | Detect | Starts that failed, and pauses | Stop the old processes | Start until ready | First correct answer | Rest of the verification |
|---|---|---|---|---|---|---|
| kill | 0.22 | 0.00 | 0.00 | 0.53 | 0.02 | 1.01 |
| hang | 4.12 | 0.00 | 0.00 | 0.52 | 0.02 | 1.01 |
| errors | 0.84 | 0.00 | 0.00 | 0.53 | 0.02 | 1.01 |
| slow | 3.47 | 0.00 | 0.01 | 0.45 | 0.02 | 1.01 |
| memory-held | 0.28 | 4.59 | 0.00 | 0.53 | 0.02 | 1.01 |
