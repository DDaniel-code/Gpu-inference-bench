"""The supervisor's decisions, on a clock that the test moves by hand.

No server, no sleeping: time passes only when the supervisor waits, probes, stops or starts, by
amounts the test sets. So every time below is exact, and a wrong rule fails the test instead of
being absorbed by a tolerance.
"""
from pathlib import Path

import pytest

from reliability.supervisor import Policy, Supervisor

T0 = 1000.0
POLICY = dict(interval_s=1.0, probe_timeout_s=5.0, fail_after=2, slow_s=1.0, verify_requests=3, start_timeout_s=600.0, max_restarts=3, backoff_s=2.0)


class World:
    """A clock, and a server whose behaviour the test switches at set times."""

    def __init__(self, starts=(), stop_s: float = 0.5, answer_s: float = 0.05):
        self.t, self.mode, self.running = T0, "ok", True
        self.starts, self.stop_s, self.answer_s = list(starts), stop_s, answer_s    # each start: (seconds, mode after it or None if it fails)
        self.schedule: list[tuple[float, str]] = []
        self.base_url, self.model_name, self.log_path = "http://server", "model", Path("server.log")
        self.probed_at: list[float] = []

    # ----- time -----
    def clock(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        end = self.t + seconds
        for at, mode in sorted(self.schedule):
            if self.t < at <= end:
                self.mode, self.running = mode, mode != "gone"
        self.t = end

    def at(self, t: float, mode: str) -> None:
        self.schedule.append((t, mode))

    # ----- the server, as the supervisor sees it -----
    def alive(self) -> bool:
        return self.running

    def probe(self, base_url: str, model: str, timeout_s: float):
        self.probed_at.append(self.t)
        ok, seconds, reason = {"ok": (True, self.answer_s, None), "frozen": (False, timeout_s, "timeout"), "errors": (False, 0.01, "HTTP 500"),
                               "late": (True, 1.5, None)}[self.mode]
        self.advance(seconds)
        return ok, seconds, reason

    def stop(self, server) -> None:
        self.advance(self.stop_s)
        self.running = False

    def start(self, timeout_s: float) -> None:
        seconds, mode = self.starts.pop(0)
        self.advance(seconds)
        if mode is None:
            raise RuntimeError("no memory for the model")
        self.mode, self.running = mode, True


def supervise(world: World, until: float, **policy) -> Supervisor:
    sup = Supervisor(world, Policy(**{**POLICY, **policy}), Path("."), clock=world.clock, wait=world.advance, probe_fn=world.probe, stop_fn=world.stop)
    while world.t < until:
        pause = sup.step()
        if pause is None:
            break
        world.advance(pause)
    return sup


def test_a_healthy_server_is_probed_once_per_interval_and_left_alone():
    world = World()
    sup = supervise(world, T0 + 10)
    assert world.probed_at == [T0 + i for i in range(10)] and sup.incidents == [] and sup.events == []


def test_a_server_that_is_gone_is_detected_at_the_next_round_without_waiting_for_a_second_one():
    world = World(starts=[(30.0, "ok")])
    world.at(T0 + 0.3, "gone")
    sup = supervise(world, T0 + 60)
    incident, = sup.incidents
    assert incident.reason == "process exited" and incident.detected_at == T0 + 1.0
    # stop 0.5 s, start 30 s, then three answers of 0.05 s, one per second
    assert incident.restarts == [{"started_at": T0 + 1.0, "stop_s": 0.5, "start_s": 30.0, "ok": True, "error": None, "log": "server-restart-1.log"}]
    assert incident.first_answer_at == pytest.approx(T0 + 31.55) and incident.recovered_at == pytest.approx(T0 + 33.55)
    phases = incident.phases(injected_at=T0 + 0.3)
    assert phases == {"detect_s": 0.7, "failed_starts_s": 0.0, "stop_s": 0.5, "start_s": 30.0, "first_answer_s": 0.05, "verify_s": 2.0}
    assert sum(phases.values()) == pytest.approx(incident.recovered_at - (T0 + 0.3))          # the parts are the whole
    assert [e["kind"] for e in sup.events] == ["probe_failed", "detected", "restart_started", "restart_ok", "recovered"]


@pytest.mark.parametrize("fail_after, detected_after", [(1, 5.7), (2, 10.7), (3, 15.7)])
def test_a_frozen_server_costs_one_time_limit_per_required_failure(fail_after, detected_after):
    world = World(starts=[(30.0, "ok")])
    world.at(T0 + 0.3, "frozen")
    sup = supervise(world, T0 + 80, fail_after=fail_after)
    incident, = sup.incidents
    assert incident.reason == "timeout" and incident.detected_at - (T0 + 0.3) == pytest.approx(detected_after)
    assert incident.recovered_at is not None and incident.phases(T0 + 0.3)["detect_s"] == pytest.approx(detected_after)


def test_answers_that_come_too_late_count_as_failures():
    world = World(starts=[(30.0, "ok")])
    world.at(T0 + 0.3, "late")
    sup = supervise(world, T0 + 80)
    incident, = sup.incidents
    assert incident.reason == "slow (1.5 s)" and incident.detected_at == pytest.approx(T0 + 4.0)   # two answers of 1.5 s, back to back
    assert supervise(World(), T0 + 5, slow_s=None).incidents == []


def test_one_bad_answer_is_not_an_incident():
    world = World()
    world.at(T0 + 1.5, "errors")
    world.at(T0 + 2.5, "ok")                                   # exactly one probe, at T0 + 2, falls into the bad second
    sup = supervise(world, T0 + 10)
    assert sup.incidents == [] and [e["kind"] for e in sup.events] == ["probe_failed"]
    world = World(starts=[(30.0, "ok")])
    world.at(T0 + 1.5, "errors")
    world.at(T0 + 3.5, "ok")                                   # two probes in a row: that is one
    assert len(supervise(world, T0 + 60).incidents) == 1


def test_starts_that_fail_are_retried_after_a_pause_and_their_time_is_accounted_for():
    world = World(starts=[(2.0, None), (2.0, None), (30.0, "ok")])
    world.at(T0 + 0.3, "gone")
    sup = supervise(world, T0 + 80)
    incident, = sup.incidents
    assert [r["ok"] for r in incident.restarts] == [False, False, True] and incident.restarts[0]["error"] == "no memory for the model"
    # each failed attempt: stop 0.5, start 2.0, clean up 0.5, pause 2.0
    assert [r["started_at"] for r in incident.restarts] == [T0 + 1.0, T0 + 6.0, T0 + 11.0]
    phases = incident.phases(T0 + 0.3)
    assert phases == {"detect_s": 0.7, "failed_starts_s": 10.0, "stop_s": 0.5, "start_s": 30.0, "first_answer_s": 0.05, "verify_s": 2.0}
    assert sum(phases.values()) == pytest.approx(incident.recovered_at - (T0 + 0.3))


def test_gives_up_after_the_allowed_restarts_and_does_nothing_more():
    world = World(starts=[(2.0, None)] * 5)
    world.at(T0 + 0.3, "gone")
    sup = supervise(world, T0 + 500)
    incident, = sup.incidents
    assert len(incident.restarts) == 3 and incident.recovered_at is None and incident.gave_up_at == T0 + 16.0
    assert sup.done and len(world.starts) == 2                                              # two starts were never tried
    assert incident.phases(T0 + 0.3) is None and sup.events[-1]["kind"] == "gave_up"


def test_a_restart_that_comes_up_but_still_fails_requests_is_never_called_recovered():
    world = World(starts=[(30.0, "errors")] * 3)
    world.at(T0 + 0.3, "errors")
    sup = supervise(world, T0 + 500)
    incident, = sup.incidents
    assert [r["ok"] for r in incident.restarts] == [True, True, True]                       # every start "worked"
    assert incident.recovered_at is None and incident.first_answer_at is None and incident.gave_up_at is not None
    assert world.running and "recovered" not in [e["kind"] for e in sup.events]


def test_recovery_needs_the_answers_in_a_row():
    world = World(starts=[(30.0, "ok")])
    world.at(T0 + 0.3, "gone")
    ready = T0 + 1.0 + 0.5 + 30.0
    world.at(ready + 1.5, "errors")                           # after two good answers, one bad one
    world.at(ready + 2.5, "ok")
    sup = supervise(world, T0 + 80)
    incident, = sup.incidents
    assert len(incident.restarts) == 1 and incident.verified_requests == 3
    assert incident.first_answer_at == pytest.approx(ready + 0.05)                          # the first answer after the restart
    assert incident.recovered_at == pytest.approx(ready + 5.05)                             # good, good, bad, then three in a row
    phases = incident.phases(T0 + 0.3)
    assert phases["verify_s"] == pytest.approx(5.0) and sum(phases.values()) == pytest.approx(incident.recovered_at - (T0 + 0.3))


def test_a_second_fault_after_recovery_is_a_second_incident():
    world = World(starts=[(30.0, "ok"), (30.0, "ok")])
    world.at(T0 + 0.3, "gone")
    world.at(T0 + 50.2, "frozen")
    sup = supervise(world, T0 + 200)
    first, second = sup.incidents
    assert first.recovered_at < second.first_failure_at < second.detected_at < second.recovered_at
    assert (first.reason, second.reason) == ("process exited", "timeout") and len(second.restarts) == 1
