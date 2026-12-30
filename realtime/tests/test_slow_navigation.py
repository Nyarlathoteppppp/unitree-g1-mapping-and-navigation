"""Low-speed navigation with real safety and adapter limits, entirely offline."""
import numpy as np
import pytest

from realtime.config import g1
from realtime.g1_adapter.motion import Limiter
from realtime.safety.supervisor import State

from .test_safety_and_planner import active, among_people, healthy, sway


def slow_gate():
    return active(**vars(g1.limit_speed(g1.core_config(), .20, .30).safety))


def test_slow_tracking_threshold_only_changes_when_the_cap_would_disable_it():
    cfg = g1.core_config()
    assert cfg.safety.tracking_command == .20
    g1.limit_speed(cfg, .25, .30)
    assert cfg.safety.tracking_command == .20
    g1.limit_speed(cfg, .20, .30)
    assert cfg.safety.tracking_command == pytest.approx(.08)
    g1.limit_speed(cfg, .25, .40)
    assert cfg.safety.tracking_command == pytest.approx(.08)
    assert cfg.safety.max_linear == cfg.navigator.local.max_linear == .20
    assert cfg.safety.max_wz == .30


def test_safety_independently_limits_diagonals_switches_and_braking():
    gate, limiter = slow_gate(), Limiter()
    previous, now = np.zeros(3), 1.2
    # Supply an oversized diagonal directly, bypassing the planner's own speed cap.
    for target in ((.20, .20, .40), (.20, -.20, -.40), (-.25, 0., .30), (.20, 0., .30)):
        for _ in range(25):
            now += .02
            out = gate.step(healthy(now, target, velocity=previous))
            assert out.state is State.ACTIVE
            assert np.all(np.abs(out.command) <= np.abs(previous) + np.array([.8, .8, 2.]) * .02 + 1e-12)
            for cmd in (out.command, limiter.step(out.command, now)):
                assert np.hypot(*cmd[:2]) <= .20 + 1e-12 and abs(cmd[2]) <= .30
                assert cmd[0] >= -.10
            previous = out.command
        assert np.hypot(*previous[:2]) == pytest.approx(.10 if target[0] < 0 else .20)
    for target in ((.05, 0., .05), (0., 0., 0.)):
        now += .02
        out = gate.step(healthy(now, target))
        np.testing.assert_allclose(out.command, target)
        np.testing.assert_allclose(limiter.step(out.command, now), target)


@pytest.mark.parametrize("target", [(.20, 0., 0.), (0., .20, 0.), (0., 0., .30), (.12, 0., 0.), (0., -.12, 0.),
                                    (-.10, 0., 0.), (0., 0., .20)])
def test_marching_in_place_does_not_hide_an_ignored_slow_command(target):
    gate = slow_gate()
    for now in np.arange(1.22, 7.22, .02):
        out = gate.step(healthy(now, target, velocity=sway(now)))
        if out.state is State.LATCHED:
            break
    assert out.state is State.LATCHED and out.reasons == ("not_following_commands",)


def test_slow_delayed_following_with_sway_and_changing_targets():
    gate, late, v = slow_gate(), [np.zeros(3)] * 15, np.zeros(3)
    for now in np.arange(1.22, 31.22, .02):
        command = among_people(now)
        command[:2] *= min(1., .20 / max(1e-6, np.hypot(*command[:2])))
        command[2] = np.clip(command[2], -.30, .30)
        out = gate.step(healthy(now, command, velocity=v + sway(now)))
        assert out.state is State.ACTIVE
        late.append(out.command)
        v += (.5 * late.pop(0) - v) * .02 / .30
