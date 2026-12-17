Promise: first token within 2 s and whole answer within 10 s for 95 % of the requests, at most 1 % unanswered.

| Requests a second | Seconds | Requests | Unanswered | First token in time | Answer in time | Answer in time, last third | Answer time, end over start | Promise |
|---|---|---|---|---|---|---|---|---|
| 4.02 | 120 | 482 | 0.0 % | 100.0 % | 100.0 % | 100.0 % | 0.99 | kept |
| 7.88 | 120 | 946 | 0.0 % | 100.0 % | 100.0 % | 100.0 % | 0.99 | kept |
| 10.07 | 120 | 1,209 | 0.0 % | 100.0 % | 100.0 % | 100.0 % | 0.86 | kept |
| 11.72 | 120 | 1,407 | 0.0 % | 99.9 % | 69.2 % | 15.2 % | 1.87 | broken: answer (whole run), answer (last third), falling behind |
| 14.62 | 120 | 1,755 | 0.0 % | 27.4 % | 7.8 % | 0.0 % | 1.48 | broken: first_token (whole run), answer (whole run), first_token (last third), answer (last third) |

Kept rate: 10.07 requests a second; broke rate: 11.72.
