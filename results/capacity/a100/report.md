Promise: first token within 2 s and whole answer within 10 s for 95 % of the requests, at most 1 % unanswered.

| Requests a second | Seconds | Requests | Unanswered | First token in time | Answer in time | Answer in time, last third | Answer time, end over start | Promise |
|---|---|---|---|---|---|---|---|---|
| 18.00 | 120 | 2,160 | 0.0 % | 100.0 % | 100.0 % | 100.0 % | 1.03 | kept |
| 21.92 | 120 | 2,630 | 0.0 % | 100.0 % | 100.0 % | 100.0 % | 0.97 | kept |
| 26.12 | 120 | 3,134 | 0.0 % | 100.0 % | 100.0 % | 100.0 % | 0.85 | kept |
| 30.32 | 120 | 3,638 | 0.0 % | 51.1 % | 42.6 % | 0.0 % | 2.83 | broken: first_token (whole run), answer (whole run), first_token (last third), answer (last third), falling behind |
| 34.73 | 120 | 4,168 | 0.0 % | 10.5 % | 9.4 % | 0.0 % | 2.35 | broken: first_token (whole run), answer (whole run), first_token (last third), answer (last third), falling behind |

Kept rate: 26.12 requests a second; broke rate: 30.32.
