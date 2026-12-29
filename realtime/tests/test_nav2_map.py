"""Nav2 export using only synthetic cells and a saved keyframe."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from realtime.config import g1
from realtime.mapping.backend import Keyframe
from realtime.mapping.global_grid import DROP, FREE, OBSTACLE, UNKNOWN
from realtime.navigation.nav2_map import export_nav2, load_grid, main
from realtime.runtime.map_files import read_index
from realtime.runtime.map_server import MapServer


def read_map(path):
    """Apply the trinary threshold and row order from Nav2 map_io.cpp."""
    meta = yaml.safe_load(path.read_text())
    assert meta["mode"] == "trinary" and meta["negate"] == 0
    pixels = cv2.imread(str(path.parent / meta["image"]), cv2.IMREAD_UNCHANGED)
    assert pixels.dtype == np.uint8 and pixels.ndim == 2
    occ = 1.0 - pixels[::-1] / 255.0
    return meta, np.where(occ > meta["occupied_thresh"], 100, np.where(occ < meta["free_thresh"], 0, -1))


def test_nav2_trinary_order_and_origin(tmp_path):
    state = np.array([[UNKNOWN, FREE, OBSTACLE], [DROP, UNKNOWN, FREE]], np.uint8)
    path = export_nav2(tmp_path / "nav", state, np.array([-2.625, 0.125]), 0.0625)
    assert path == tmp_path / "nav/map.yaml"
    meta, cells = read_map(path)
    assert meta["image"] == "map.pgm" and meta["resolution"] == 0.0625
    assert meta["origin"] == [-2.625, 0.125, 0.0]
    np.testing.assert_array_equal(cells, [[-1, 0, 100], [100, -1, 0]])


def test_export_saved_home_with_corrected_pose(tmp_path):
    source, output = tmp_path / "saved", tmp_path / "nav"
    server = MapServer(g1.core_config())
    grid = server.grid
    T = np.eye(4)
    T[:2, 3] = [3.0, -1.5]
    server.backend.keyframes.append(Keyframe(0, 1.0, np.eye(4), T, np.empty((0, 3), np.int16), 0.0))
    local = SimpleNamespace(config=grid, state=np.array([[FREE, DROP]], np.uint8),
                            ground=np.zeros((1, 2)), grid_origin=np.array([-0.5, 0.25]))
    grid.add(grid.make_patch(0, local, np.eye(4)), T)
    server.save(source)
    # The new session cannot be localized yet. Its empty map comes first in maps.json.
    MapServer.load(g1.core_config(), source).save(source)
    maps = read_index(source)["maps"]
    assert len(maps) == 2
    restored = load_grid(source / maps[1]["name"])
    np.testing.assert_array_equal(restored.state, grid.state)
    np.testing.assert_allclose(restored.origin, grid.origin)

    subprocess.run([sys.executable, "-m", "realtime.navigation.nav2_map", source, output],
                   cwd=Path(__file__).resolve().parents[2], check=True)
    meta, cells = read_map(output / "map.yaml")
    assert meta["resolution"] == grid.cell
    np.testing.assert_allclose(meta["origin"][:2], grid.origin)
    x, y = np.rint(([2.5, -1.25] - grid.origin) / grid.cell).astype(int)
    np.testing.assert_array_equal(cells[y, x:x + 2], [0, 100])
    assert (cells != -1).sum() == 2

    main([str(source / maps[1]["name"]), str(tmp_path / "one")])
    np.testing.assert_array_equal(read_map(tmp_path / "one/map.yaml")[1], cells)


def test_empty_saved_grid_has_no_pgm(tmp_path):
    with pytest.raises(ValueError, match="no grid cells"):
        export_nav2(tmp_path, np.empty((0, 0), np.uint8), np.zeros(2), 0.05)
    assert not (tmp_path / "map.pgm").exists()


def test_unregistered_session_cannot_stand_in_for_missing_home(tmp_path):
    server = MapServer(g1.core_config())
    server.home = "1234567890abcdef"  # home belongs to an external library
    server.save(tmp_path)
    with pytest.raises(ValueError, match="No home map"):
        load_grid(tmp_path)
