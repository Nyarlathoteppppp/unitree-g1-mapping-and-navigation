"""A supervised navigation session must not silently replace a failed worker."""
import pytest

from realtime.runtime import app


@pytest.mark.parametrize("worker", ["control", "mapping"])
def test_session_reports_failure_before_cleanup(tmp_path, monkeypatch, worker):
    events = []
    class Clock:
        def wait(self, delay):
            return bool(events)
    def cleanup(children, timeouts):
        assert (tmp_path / "child-exit.txt").read_text() == f"{worker} ended with code 1\n"
        events.extend(c.name for c in children)
    monkeypatch.setattr(app, "_stop_event", lambda: Clock())
    monkeypatch.setattr(app, "run", app._run)
    monkeypatch.setattr(app.Child, "start", lambda self: None)
    monkeypatch.setattr(app.Child, "check", lambda self, now:
                        f"{worker} ended with code 1" if self.name == worker else None)
    monkeypatch.setattr(app, "end_all", cleanup)
    assert app.main(["run", "--no-restart", "--log", str(tmp_path)]) == 1
    assert events == ["control", "mapping"]


def test_startup_error_reaps_the_first_child(monkeypatch):
    cleaned = []
    def start(child):
        if child.name == "mapping":
            raise OSError("mapping startup failed")
        child.process = object()
    monkeypatch.setattr(app, "run", app._run)
    monkeypatch.setattr(app, "_stop_event", lambda: None)
    monkeypatch.setattr(app.Child, "start", start)
    monkeypatch.setattr(app, "end_all", lambda children, _: cleaned.extend(
        c.name for c in children if c.process is not None))
    with pytest.raises(OSError, match="startup failed"):
        app.main(["run", "--no-restart"])
    assert cleaned == ["control"]


@pytest.mark.parametrize("args,want_legs", [([], True), (["--no-leg-odometry"], False)])
def test_leg_velocity_can_be_excluded_without_losing_waist_or_remote(monkeypatch, args, want_legs):
    from types import SimpleNamespace
    import numpy as np
    from realtime.runtime import processes
    # Inspect the actual parent -> child arguments.
    children = []
    monkeypatch.setattr(app, "run", app._run)
    monkeypatch.setattr(app, "_stop_event", lambda: SimpleNamespace(wait=lambda _: True))
    monkeypatch.setattr(app, "end_all", lambda children, timeouts: None)
    monkeypatch.setattr(app.Child, "start", lambda self: children.append(self))
    assert app.main(["run", *args]) == 0
    control, mapping = children
    assert ("--no-leg-odometry" in control.args) is not want_legs
    assert "--no-leg-odometry" not in mapping.args

    observations = []
    def start(c):
        assert c.ctl.need_robot and c.ctl.leg_odometry is want_legs
        polls = iter([False, True])
        c.threads.stop.wait = lambda _: next(polls)
        c.robot.read = lambda: (dict(t=1., fsm_id=500, remote_active=True, mode_machine=5), np.zeros(35))
        c.front.on_feet = lambda *_: observations.append("feet")
        c.front.on_waist = lambda *_: observations.append("waist")
        c._sensors()
        assert c.robot_state.remote_active and c.robot_state.fsm_id == 500
        return c
    def link(*args, **kwargs):
        return SimpleNamespace(channel=None, read=lambda: None, close=lambda: None)
    for owner, name in ((processes, 'Link'), (processes, 'Inbox'),
                        (processes.contract, 'ring'), (processes.contract, 'slot')):
        monkeypatch.setattr(owner, name, link)
    monkeypatch.setattr(processes.Control, 'start', start)
    assert app.main(control.args[1:]) == 0
    assert observations == (["feet", "waist"] if want_legs else ["waist"])
