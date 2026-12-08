# Incident reviews

Two things went wrong while the cluster cards were measured. Both are written up here in the same
form: what happened and when, how it was noticed, which explanations were considered, what the
records support or rule out, what data is missing, and what was changed afterwards.

| Date | Review | In one sentence | Cause |
|---|---|---|---|
| 2026-12-04 | [The job that measured another server](2026-12-04-measured-another-server.md) | A job found its port already answered by somebody else's server, measured nothing, and recorded the stage as done. | Known and fixed |
| 2026-12-04 | [Server stalls with an idle GPU](2026-12-04-server-stalls.md) | During one stage the server stopped for up to 14.5 s at a time while the GPU sat idle. | **Not established**; narrowed down |

## How these are written

- **Every number comes from a table in [`evidence/`](evidence/)**, and those tables are generated
  from the raw records in `results/raw/` by [`scripts/incident_evidence.py`](../scripts/incident_evidence.py).
  `python scripts/incident_evidence.py --check` fails if a table no longer matches the records, and
  `tests/test_incidents.py` checks that the figures quoted in the reviews are the ones in the tables.
- **A cause is named only when the records show it.** Where they do not, the review says what each
  explanation would need to be true, what speaks for and against it, and which measurement would
  decide it.
- **Blameless.** The reviews are about what the tooling let through, not about who ran what. The
  other user of the shared node in the first review did nothing wrong.
- Times are UTC. Names of users, accounts, nodes and paths are left out.

## The check that came out of the second review

```bash
python -m gpubench.stalls
```

lists, for every recorded stage, the spans inside timed repeats during which the GPU sat idle, and
exits with an error if a stage that is part of the summary stalled. It needs only the records every
run already writes, so it also works on runs made before it existed.
