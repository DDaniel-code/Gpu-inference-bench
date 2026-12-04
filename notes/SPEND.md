# AWS spend tally

Budget: $30 for the whole project, including failed attempts. On-demand prices, us-east-1:
g6.xlarge $0.8048/h, g5.xlarge $1.006/h, g6e.xlarge $1.861/h. EBS: 150 GB gp3 with 6000 IOPS and
500 MB/s is about $0.045/h per instance. Instance cost = (termination time - launch time) x price.

| Date (UTC) | Run | Instance | Launched | Terminated | Hours | Cost | Note |
|---|---|---|---|---|---|---|---|
| 2026-12-03 | smoke-20261203 | g6.xlarge (L4) | 14:15 | 14:36 | 0.35 | $0.30 | all four stages completed; instance and volume confirmed gone |
| 2026-12-03 | full-20261203 | g5.xlarge (A10G) | 14:56 | 17:53 | 2.95 | $3.10 | all four stages completed ($2.97 instance + $0.13 EBS); instance and volume confirmed gone |
| 2026-12-03 | full-20261203 | g6.xlarge (L4) | 14:53 | 19:09 | 4.27 | $3.63 | all four stages completed ($3.44 instance + $0.19 EBS); instance and volume confirmed gone |
| 2026-12-03 | full-20261203 | g6e.xlarge (L40S) | 23:20 | 00:42 (+1 day) | 1.37 | $2.62 | all four stages completed ($2.55 instance + $0.07 EBS until the volume was deleted at 00:48); instance and volume confirmed gone; launched after 35 attempts without capacity between 14:55 and 23:19 UTC, which cost nothing |

**Total: $9.65** of the $30 budget (target was about $10). Nothing is running: after each run
`describe-instances` showed the instance terminated and `describe-volumes` showed no volume left.

Not included: S3 storage for the code archive and the results (a few MB, well under one cent) and
data transfer (model downloads into AWS are free).
