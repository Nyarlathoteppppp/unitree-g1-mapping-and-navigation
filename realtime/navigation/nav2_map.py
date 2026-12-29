"""Export a saved G1 navigation grid for Nav2, offline.

    python -m realtime.navigation.nav2_map SAVED_MAP OUTPUT

Pass a directory with maps.json to export its home frame, or a single map
subdirectory to choose another frame. Only the grid and keyframe poses are read.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from realtime.mapping.global_grid import FREE, UNKNOWN, GlobalGrid
from realtime.runtime.map_files import read_index


def export_nav2(directory: str | Path, state: np.ndarray, origin: np.ndarray, cell: float) -> Path:
    """Write a GlobalGrid.snapshot() as map.pgm and map.yaml. Return the YAML path.

    Obstacles and drops are both occupied in a trinary map. The original grid
    retains the distinction. The origin is the lower left corner in metres.
    """
    height, width = state.shape
    if not state.size:
        raise ValueError("The saved map has no grid cells to export")

    # nav2_map_server/src/map_io.cpp reads PGM row zero as the highest map y.
    pixels = np.zeros(state.shape, np.uint8)
    pixels[state == FREE] = 254
    pixels[state == UNKNOWN] = 205
    x, y = origin
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "map.pgm").open("wb") as image:
        image.write(f"P5\n{width} {height}\n255\n".encode("ascii"))
        image.write(pixels[::-1].tobytes())
    path = directory / "map.yaml"
    path.write_text(
        "image: map.pgm\n"
        "mode: trinary\n"
        f"resolution: {float(cell)}\n"
        f"origin: [{float(x)}, {float(y)}, 0.0]\n"
        "negate: 0\n"
        "occupied_thresh: 0.65\n"
        "free_thresh: 0.196\n",
        encoding="ascii",
    )
    return path


def load_grid(source: Path) -> GlobalGrid:
    """Recompose the home grid or a specific map directory using optimized keyframe poses."""
    index = read_index(source)
    for entry in index["maps"]:
        folder = source / entry["name"]
        with np.load(folder / "grid.npz", allow_pickle=False) as grid:
            # The running map may still be unregistered against the home frame.
            if index["home"] is not None and str(grid["frame"]) != index["home"]:
                continue
            with np.load(folder / "keyframes.npz", allow_pickle=False) as keys:
                # from_arrays indexes each pose and patch. Decompress each array once.
                return GlobalGrid.from_arrays(dict(grid), keys["T_map_imu"])
    raise ValueError(f"No home map in {source}. Select a saved map subdirectory containing grid.npz and keyframes.npz.")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("saved_map", type=Path, help="directory with maps.json or a single map subdirectory")
    parser.add_argument("output", type=Path, help="directory for map.yaml and map.pgm")
    args = parser.parse_args(argv)
    try:
        grid = load_grid(args.saved_map)
        state, _, origin = grid.snapshot()
        print(export_nav2(args.output, state, origin, grid.cell))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
