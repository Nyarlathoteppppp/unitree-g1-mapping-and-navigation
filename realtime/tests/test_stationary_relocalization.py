"""An occlusion at the start should not require the robot to walk before it knows its place."""
from concurrent.futures import Future
from dataclasses import replace

import numpy as np
import pytest

from realtime.config import g1
from realtime.geometry import make
from realtime.runtime.map_server import MapServer
from realtime.runtime.stored import StoredMap
from .test_search import Oracle, place


BLOCKED = (1.0, place(20., 0.8))
CLEAR = (1.0, place(20., 0.2))


def waiting(retries, others=()):
    oracle = Oracle([BLOCKED, BLOCKED, *retries], others)
    s = StoredMap(None, oracle, None, None, "office")
    s._check = oracle.check
    assert s.look(0., None, np.eye(4)) is None
    assert s.look(1., None, np.eye(4)) is None
    assert s.confirmed and len(s.evidence) == 1
    return s


def test_a_passer_by_leaves_and_the_robot_can_localise_without_walking():
    s = waiting([BLOCKED, CLEAR, CLEAR])
    assert s.look(10., None, np.eye(4)) is None and s.searches == 2
    assert s.look(11., None, np.eye(4)) is None and s.searches == 3
    assert s.look(21., None, np.eye(4)) is None and s.searches == 4
    assert s.look(21., None, np.eye(4)) is None and s.searches == 4
    assert s.look(20., None, np.eye(4)) is None and s.searches == 4
    np.testing.assert_allclose(s.look(22., None, np.eye(4)), make(None, [1., 0, 0]))
    assert s.searches == 5 and len(s.evidence) == 1


@pytest.mark.parametrize("second", [BLOCKED, (1., place(4.9, 0.)), (2., CLEAR[1]), (None, None)])
def test_neither_a_single_clear_view_nor_a_conflicting_pair_suffices(second):
    s = waiting([CLEAR, second, CLEAR, CLEAR])
    for t in (11., 12., 22.):
        assert s.look(t, None, np.eye(4)) is None and len(s.evidence) == 1
    assert s.look(23., None, np.eye(4)) is not None


def test_walking_keeps_distinct_places_even_after_a_stationary_retry():
    s = waiting([CLEAR], [(True, CLEAR[1]), (True, CLEAR[1])])
    assert s.look(11., None, np.eye(4)) is None
    assert s.look(12., None, make(None, [1.5, 0, 0])) is None
    assert s.look(42., None, make(None, [1.5, 0, 0])) is None
    assert len(s.evidence) == 2 and s.searches == 3
    assert s.look(43., None, make(None, [3., 0, 0])) is not None
    assert len(s.evidence) == 3


def test_repolling_the_same_scan_or_an_empty_update_is_not_a_second_view(run):
    server = MapServer(g1.core_config())
    oracle = Oracle([BLOCKED, BLOCKED], [])
    s = StoredMap(None, oracle, None, None, "office")
    s._check = oracle.check
    server.stored = [s]
    p = next(p for p in run[1] if p.trusted and len(p.points))
    server.on_packet(p)
    server._recognise(100.)
    server._recognise(102.)
    assert s.searches == 1 and not s.confirmed
    server.on_packet(replace(p, t=p.t + 1., moving=np.arange(len(p.points))))
    server._recognise(104.)
    assert s.searches == 1
    server.on_packet(replace(p, t=p.t + 2.))
    server._recognise(106.)
    assert s.searches == 2 and s.confirmed


@pytest.mark.parametrize("candidate, next_search", [(True, 102.), (False, 106.)])
def test_slow_async_search_does_not_delay_verification_of_a_single_candidate(candidate, next_search):
    server = MapServer(g1.core_config())
    s = waiting([]) if candidate else StoredMap(None, Oracle([], []), None, None, "office")
    answer = Future()
    server._looking = s, server.backend, 100., answer
    server._recognise(101.)
    assert server._looking is not None
    answer.set_result(None)
    server._recognise(102.)
    assert server._looking is None and server._next_search == next_search
