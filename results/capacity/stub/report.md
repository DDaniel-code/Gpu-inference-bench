Promise: first token within 2 s and whole answer within 10 s for 95 % of the requests, at most 1 % unanswered.

| Requests a second | Seconds | Requests | Unanswered | First token in time | Answer in time | Answer in time, last third | Answer time, end over start | Promise |
|---|---|---|---|---|---|---|---|---|
| 6.05 | 20 | 121 | 0.0 % | 100.0 % | 100.0 % | 100.0 % | 1.00 | kept |
| 9.80 | 20 | 196 | 0.0 % | 100.0 % | 100.0 % | 100.0 % | 1.00 | kept |
| 13.85 | 20 | 277 | 0.0 % | 100.0 % | 100.0 % | 100.0 % | 1.01 | kept |
| 16.85 | 20 | 337 | 0.0 % | 100.0 % | 100.0 % | 100.0 % | 0.88 | kept |
| 21.30 | 20 | 426 | 0.0 % | 100.0 % | 100.0 % | 100.0 % | 2.57 | broken: falling behind |
| 24.90 | 20 | 498 | 0.0 % | 44.6 % | 100.0 % | 100.0 % | 4.11 | broken: first_token (whole run), first_token (last third), falling behind |

Kept rate: 16.85 requests a second; broke rate: 21.30.
