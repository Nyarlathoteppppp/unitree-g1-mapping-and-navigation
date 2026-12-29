"""Relocalisation against an old 3D scan and an independently updated ground grid."""
import numpy as np
import pytest

from realtime import _core
from realtime.config import g1
from realtime.geometry import make
from realtime.mapping.consistency import ConsistencyCheck
from realtime.mapping.global_grid import FREE, OBSTACLE, UNKNOWN, GlobalGrid


def _surface(x, low=0.4, high=1.9):
    y, z = np.meshgrid(np.arange(0.5, 5.5, 0.02), np.arange(low, high, 0.04))
    return np.column_stack([np.full(y.size, x), y.ravel(), z.ravel()]).astype(np.float32)


def _scene(*surfaces, front=FREE):
    grid = GlobalGrid()
    grid.state = np.full((120, 120), FREE, np.uint8)
    grid.state[:, 38:42] = front
    grid.state[:, 79:82] = OBSTACLE
    cloud = _core.ColorMap(g1.core_config().color)
    for scan in range(4):
        cloud.insert(np.concatenate(surfaces), 0, scan)
    pose = make(None, [0.25, 3.0, 1.2])
    check = ConsistencyCheck(grid, cloud)
    return lambda points: check(pose, points - pose[:3, 3], 0.0)


def test_returns_observed_before_on_free_ground_are_not_new_walls():
    beam, back = _surface(2, 1.8, 2.1), _surface(4)
    check = _scene(beam, back)
    repeated = check(beam)
    assert repeated.ok and repeated.new == 0
    added = check(_surface(2, 0.4, 1.5))
    assert not added.ok and added.new > 3


def test_old_returns_on_cleared_floor_do_not_hide_a_known_wall():
    front, back = _surface(2), _surface(4)
    check = _scene(front, back)
    repeated = check(back)
    assert repeated.ok and repeated.missing == 0 and repeated.common > 3
    moved = check(_surface(4.8))
    assert not moved.ok and moved.missing > 1


@pytest.mark.parametrize("front", [OBSTACLE, UNKNOWN])
def test_rays_through_a_stored_wall_still_contradict_it(front):
    back = _surface(4)
    result = _scene(_surface(2), back, front=front)(back)
    assert not result.ok and result.missing > 1


def test_sparse_wall_returns_at_distinct_heights_still_contradict_a_pose():
    # At this view angle a partition is marked in alternate columns only.
    # Many rays at different heights cross the same column.
    columns = np.where(np.arange(120)[:, None] % 2 == 0, OBSTACLE, FREE)
    back = _surface(4)
    result = _scene(_surface(2), back, front=columns)(back)
    assert not result.ok and result.missing > 0.8
