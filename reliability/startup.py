"""Where the start-up time of a vLLM server went, read from its own log.

    python -m reliability.startup                 # table for every recorded vLLM stage in results/raw/
    python -m reliability.startup --write         # write results/reliability/startup-phases.md (--check: is it current?)

How long a restart takes decides how long a recovery takes, so it is worth knowing what a start
consists of. vLLM reports three durations itself (loading the model, of which reading the weights;
initialising the engine, of which compiling), and its log lines carry times. Together with the
total the harness measured (process started -> health check answered) that gives parts that add
up to the whole:

  before_first_line_s   the process was started -> vLLM's front process wrote its first line. Nothing
                        of vLLM runs yet: Python is loading the software (torch, vLLM and what they
                        import) from wherever the environment is stored
  engine_process_s      first line -> the engine process announces itself (it is a second process and
                        loads the software again)
  model_load_s          as reported by vLLM; weights_s is the part spent reading the weights
  engine_init_s         as reported by vLLM (profiling, KV cache, warm-up); compile_s is part of it
  other_s               the rest between the engine's announcement and the server listening

The log has whole seconds, so each part is good to about a second. before_first_line_s also
contains the last poll of the health check (the harness polls once a second).
"""
from __future__ import annotations

import argparse
import datetime
import gzip
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "reliability" / "startup-phases.md"
STAMP = re.compile(r"\b(?:INFO|WARNING|ERROR|DEBUG) (\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)\b")
REPORTED = {
    "weights_s": re.compile(r"Loading weights took ([\d.]+) seconds"),
    "model_load_s": re.compile(r"Model loading took [\d.]+ GiB memory and ([\d.]+) seconds"),
    "compile_s": re.compile(r"torch\.compile took ([\d.]+) s in total"),
    "engine_init_s": re.compile(r"init engine \(.*?\) took ([\d.]+) s"),
}
PARTS = ("before_first_line_s", "engine_process_s", "model_load_s", "engine_init_s", "other_s")
CLOUD = ("l4", "a10g", "l40s")           # measured on rented instances with their own disks; the others on the shared cluster


def stamp(line: str) -> float | None:
    """Seconds of a log line's time (the log has no year; a leap year is assumed so that 02-29 parses)."""
    m = STAMP.search(line)
    if not m:
        return None
    month, day, hour, minute, second = map(int, m.groups())
    return datetime.datetime(2000, month, day, hour, minute, second).timestamp()


def first(lines: list[str], marker: str) -> float | None:
    return next((t for line in lines if marker in line and (t := stamp(line)) is not None), None)


def phases(log_text: str, startup_s: float) -> dict | None:
    """The parts of one start. None when the log is not a vLLM log of a start that completed."""
    lines = log_text.splitlines()
    banner, engine, listening = first(lines, "(APIServer"), first(lines, "Initializing a V1 LLM engine"), first(lines, "Starting vLLM server on")
    reported = {}
    for key, pattern in REPORTED.items():
        m = pattern.search(log_text)
        reported[key] = float(m.group(1)) if m else None
    if None in (banner, engine, listening, reported["model_load_s"], reported["engine_init_s"]):
        return None
    day = 86400.0
    span = lambda a, b: (b - a) % day  # noqa: E731   a start does not take a day; this survives midnight
    out = {
        "startup_s": float(startup_s),
        "before_first_line_s": startup_s - span(banner, listening),
        "engine_process_s": span(banner, engine),
        "model_load_s": reported["model_load_s"], "weights_s": reported["weights_s"],
        "engine_init_s": reported["engine_init_s"], "compile_s": reported["compile_s"],
        "other_s": span(engine, listening) - reported["model_load_s"] - reported["engine_init_s"],
    }
    return {k: None if v is None else round(v, 1) for k, v in out.items()}


def read_log(path: Path) -> str:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", errors="replace") as f:
        return f.read()


def scan(raw: Path = RAW) -> list[dict]:
    """The start of every recorded vLLM stage (those set aside included, marked)."""
    out = []
    for stage in sorted(raw.glob("*/*__vllm")) + sorted(raw.glob("_disturbed/*/*__vllm")):
        log = next((p for p in (stage / "server.log.gz", stage / "server.log") if p.exists()), None)
        meta = json.loads((stage / "stage.json").read_text()) if (stage / "stage.json").exists() else {}
        if log is None or meta.get("startup_s") is None:
            continue
        parts = phases(read_log(log), meta["startup_s"])
        if parts:
            out.append({"gpu": stage.parent.name, "model": stage.name.split("__")[0], "set_aside": "_disturbed" in stage.parts,
                        "where": "cloud" if stage.parent.name in CLOUD else "cluster", **parts})
    return out


def table(rows: list[dict]) -> str:
    def share(rows: list[dict], key: str) -> str:
        values = sorted(100 * r[key] / r["startup_s"] for r in rows)
        return f"{values[0]:.0f} to {values[-1]:.0f} %"

    lines = ["# Where the start-up time of the recorded vLLM servers went", "",
             "Generated by `python -m reliability.startup --write` from the server logs in `results/raw/`. One row per",
             "recorded vLLM stage: the first and only start of that server in its job. Seconds; the five parts add up",
             "to the total. Reading the weights is part of loading the model, compiling is part of initialising the engine.", "",
             "| Where | GPU | Model | Total | Before vLLM's first line | Engine process | Loading the model | of which weights | Initialising the engine | of which compiling | Other |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["where"], r["gpu"], r["model"], r["set_aside"])):
        num = lambda v: "n/a" if v is None else f"{v:.0f}"  # noqa: E731
        name = r["model"] + (" (set aside)" if r["set_aside"] else "")
        lines.append(f"| {r['where']} | {r['gpu']} | {name} | {num(r['startup_s'])} | {num(r['before_first_line_s'])} | {num(r['engine_process_s'])} | "
                     f"{num(r['model_load_s'])} | {num(r['weights_s'])} | {num(r['engine_init_s'])} | {num(r['compile_s'])} | {num(r['other_s'])} |")
    lines += ["", "Share of the total, smallest to largest, by where it ran:", "",
              "| Where | Stages | Total, seconds | Before vLLM's first line | Reading the weights | Loading the model | Initialising the engine |", "|---|---|---|---|---|---|---|"]
    for where in ("cloud", "cluster"):
        mine = [r for r in rows if r["where"] == where]
        if mine:
            totals = sorted(r["startup_s"] for r in mine)
            lines.append(f"| {where} | {len(mine)} | {totals[0]:.0f} to {totals[-1]:.0f} | {share(mine, 'before_first_line_s')} | {share(mine, 'weights_s')} | "
                         f"{share(mine, 'model_load_s')} | {share(mine, 'engine_init_s')} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("raw", nargs="?", type=Path, default=RAW)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = table(scan(args.raw))
    if args.check:
        if not OUT.exists() or OUT.read_text() != text:
            print(f"{OUT.relative_to(ROOT)} is out of date: run python -m reliability.startup --write")
            return 1
        return 0
    if args.write:
        OUT.write_text(text)
        print(f"wrote {OUT.relative_to(ROOT)}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
