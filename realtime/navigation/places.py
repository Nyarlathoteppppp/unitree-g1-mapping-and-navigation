"""Named standing poses in the home frame of a saved map. Coordinates are metres, yaw is radians."""
from __future__ import annotations

import json
import math
from pathlib import Path


def _unique(pairs: list[tuple]) -> dict:
    # A repeated place name would otherwise silently replace the first destination.
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate place file key {key!r}")
        obj[key] = value
    return obj


def read_places(path: Path) -> dict:
    """Read the names and poses as a single snapshot."""
    table = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if not isinstance(table, dict) or not isinstance(table.get("places"), dict):
        raise ValueError("expected a JSON object with a places dictionary")
    frame = table.get("frame")
    if not isinstance(frame, str) or not frame.strip():
        raise ValueError("place file needs the home frame from maps.json")

    for label, pose in table["places"].items():
        if not label.strip() or not isinstance(pose, dict):
            raise ValueError(f"invalid place {label!r}")
        aliases = pose.get("aliases", [])
        if not isinstance(aliases, list) or not all(isinstance(a, str) and a.strip() for a in aliases):
            raise ValueError(f"expected a list of aliases for {label!r}")
    return table


def lookup(table: dict, name: str) -> dict:
    matches = [label for label, p in table["places"].items() if name == label or name in p.get("aliases", [])]
    if not matches:
        raise ValueError(f"unknown place {name!r}")
    if len(matches) > 1:
        raise ValueError(f"ambiguous place {name!r}: {matches}")

    label = matches[0]
    pose = table["places"][label]
    x, y, yaw = pose.get("x"), pose.get("y"), pose.get("yaw")
    for value in (x, y, 0 if yaw is None else yaw):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"expected finite x, y and optional yaw for {label!r}")
    return dict(do="goto", frame=table["frame"], x=float(x), y=float(y), yaw=None if yaw is None else float(yaw), label=label)


def resolve_place(path: Path, name: str) -> dict:
    """Resolve an exact name or alias. Only the file supplies the frame and pose."""
    return lookup(read_places(path), name)


def motion_problem(control: dict) -> str:
    """Do not queue a trip in shadow mode that could begin when someone later arms the robot."""
    if control.get("safety") != "active":
        reasons = control.get("reasons") or []
        return "运动未启用或已暂停" + (" · " + ", ".join(reasons) if reasons else "")
    adapter = control.get("adapter") or {}
    if not adapter.get("permitted") or adapter.get("shadow", True):
        reasons = adapter.get("reasons") or []
        return "实机运动接口未启用" + (" · " + ", ".join(reasons) if reasons else "")
    return ""
