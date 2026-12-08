# Does Prometheus agree with rules.py?

Written by `python -m observability.promtool_check --write`. Do not edit.

- Checked on 2026-12-08 (UTC) with `promtool, version 3.13.6 (branch: HEAD, revision: 4f35c36be6cf41ae6d414340bc0c40ffb049a909)`, the release pinned in `observability/fetch_prometheus.py`.
- `promtool check rules` accepts the translated rule file (12 rules): yes.
- `promtool test rules`: Prometheus has each alert firing at exactly the ticks at which `rules.py` has it firing, in all 33 cases (1,526 checks): yes.

Controls: translations that are wrong on purpose. promtool must reject each, in the cases named and in no other.

| Control | What is wrong in it | Rejected | Where Prometheus differed | As expected |
|---|---|---|---|---|
| `narrow-range` | a window of W seconds written as the range [W], without the added scrape interval | yes | TokensStopped: running requests and no token from second 10 to 21 (at 13s); StorageSlow: one write of 1.5 seconds (at 15s) | yes |
| `missing-not-stale` | a reading that failed written as `_` (a missing sample) instead of `stale` | yes | GpuHot: hot for twenty seconds and then the GPU cannot be read (at 10 ticks, 35s to 44s) | yes |
| `wrong-expectation` | the right translation, with one expectation turned around (an alert expected at second 0 of the first case) | yes | ServerDown: no answer for ten seconds (at 0s) | yes |

What this does not show: the cases are short, regular series written by hand, one sample per tick. A live
Prometheus scrapes at its own moments and evaluates at its own interval; that has not been compared.
