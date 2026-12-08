Fault drills on the stub server: 5 repeats per fault, probe every 0.5 s with a timeout of 2.0 s, failed after 2 bad probes in a row, recovered after 3 correct answers in a row.

| Fault | Repeats | Detected | Recovered | Seconds to detect: median (range) | Seconds to recover: median (range) | Restarts that failed | Detected as | Requests failed during the incidents | Requests failed after recovery was declared |
|---|---|---|---|---|---|---|---|---|---|
| kill | 5 | 5 | 5 | 0.06 (0.01 to 0.40) | 1.55 (1.49 to 1.88) | 0 | process exited | 28 of 83 | 0 of 514 |
| hang | 5 | 5 | 5 | 4.14 (4.07 to 4.44) | 5.62 (5.56 to 5.92) | 0 | timeout | 233 of 288 | 0 of 310 |
| errors | 5 | 5 | 5 | 0.85 (0.56 to 0.97) | 2.35 (2.08 to 2.46) | 0 | HTTP 500 | 60 of 115 | 0 of 484 |
| slow | 5 | 5 | 5 | 3.48 (3.09 to 3.53) | 4.97 (4.54 to 5.01) | 0 | slow | 97 of 244 | 0 of 354 |
| start-failure | 5 | 5 | 5 | 0.16 (0.07 to 0.40) | 6.87 (6.21 to 7.19) | 15 | process exited | 281 of 335 | 0 of 263 |
