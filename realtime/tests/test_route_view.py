"""Offline route export, including the grid to browser coordinate transform."""
import base64
import json
import re

import cv2
import numpy as np

from realtime.navigation.route_view import write_view


def test_route_and_grid_share_pixel_centres(tmp_path):
    grid = np.array([[1, 1, 0], [2, 1, 3]], np.uint8)
    route = [(-.75, 1.25), (-.25, 1.25), (-.25, 1.75)]
    path = tmp_path / "route.html"
    write_view(path, grid, [-1, 1], 0.5, route)
    html = path.read_text(encoding="utf-8")
    data = json.loads(re.search(r"const data=(.*);", html)[1])
    assert data["route"] == [[0.5, 1.5], [1.5, 1.5], [1.5, 0.5]]
    assert data["origin"] == [-1, 1] and data["cell"] == 0.5
    assert "1.00 m" in html and "离线只读" in html
    assert "connect-src" not in html and "default-src 'none'" in html
    png = base64.b64decode(re.search(r'data:image/png;base64,([^"]+)', html)[1])
    rgb = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    np.testing.assert_equal(rgb, [[[40, 57, 73], [255] * 3, [237, 96, 60]],
                                  [[255] * 3, [255] * 3, [226, 232, 238]]])


def test_map_without_route(tmp_path):
    state = np.zeros((8, 5), np.uint8)
    state[1:3, 2:4] = 1
    html = write_view(tmp_path / "map.html", state, (0, 0), .05).read_text(encoding="utf-8")
    data = json.loads(re.search(r"const data=(.*);", html)[1])
    assert data["bounds"] == [2, 5, 2, 2]
    assert data["route"] == [] and "未规划" in html
