"""Hold most of one GPU's memory for a while, so that a server that restarts meanwhile finds it taken.

    python -m reliability.gpu_hog --hold 60 --state-file /tmp/hog.state

Used by the `memory-held` fault (reliability/faults.py). It is started while the server still runs,
waits until the server's memory has been released, takes it, holds it for --hold seconds and exits.
The state file says where it is: `armed` (waiting), `holding`, `released`, or `refused: why`.

It must never outlive the drill or touch a card that is not ours:

  - It only works with exactly one visible card. A Slurm job sees only the cards it was given, so
    with one requested GPU that is the job's own card. With more than one visible it refuses.
  - It ends by itself after --hold seconds of holding, and after --max-life seconds whatever
    state it is in.
  - It ends when the process that started it is gone.
  - The fault kills it when the drill ends, however it ends (reliability/faults.py: clear()).

--dry-run takes no memory and needs no GPU; the tests use it to check that life cycle.
Written and tested in dry-run only: it has not held memory on a real GPU yet.
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from pathlib import Path


def one_card_or_reason(visible: int) -> str | None:
    if visible == 0:
        return "no GPU is visible"
    if visible > 1:
        return f"{visible} GPUs are visible: this would not be limited to the job's own card"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hold", type=float, required=True, help="seconds to hold the memory")
    ap.add_argument("--state-file", type=Path, required=True)
    ap.add_argument("--leave-mib", type=int, default=1024, help="memory to leave free on the card")
    ap.add_argument("--need-free-share", type=float, default=0.8, help="take the memory once this share of the card is free")
    ap.add_argument("--max-life", type=float, default=600.0, help="seconds after which it exits whatever happens")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    born, parent = time.time(), os.getppid()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))      # when it is told to end, it releases and says so

    def say(state: str) -> None:
        args.state_file.write_text(state + "\n")

    def must_stop() -> bool:
        return time.time() - born > args.max_life or os.getppid() != parent

    held = []
    if args.dry_run:
        free_share = lambda: 1.0  # noqa: E731
        take = lambda: held.append(bytearray(1))  # noqa: E731
    else:
        import torch

        reason = one_card_or_reason(torch.cuda.device_count() if torch.cuda.is_available() else 0)
        if reason:
            say(f"refused: {reason}")
            return 2

        def free_share() -> float:
            free, total = torch.cuda.mem_get_info(0)
            return free / total

        def take() -> None:
            free, _ = torch.cuda.mem_get_info(0)
            held.append(torch.empty(max(0, free - args.leave_mib * 2**20), dtype=torch.uint8, device="cuda:0"))

    try:
        say("armed")
        while free_share() < args.need_free_share:
            if must_stop():
                return 1
            time.sleep(0.2)
        take()
        say("holding")
        until = time.time() + args.hold
        while time.time() < until and not must_stop():
            time.sleep(0.2)
        return 0
    finally:
        held.clear()
        say("released")


if __name__ == "__main__":
    raise SystemExit(main())
