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
    if control.get("other_page"):
        return "另一页面正在控制，请在原页面操作。停止导航始终可用"
    if control.get("watch_timeout"):
        return "操作页失联，已解除运动许可。核对现场后在导航终端重新启用"
    if control.get("adapter_fresh") is False:
        return "运动接口状态已过期，请检查机身适配器"
    if control.get("safety") != "active":
        reasons = control.get("reasons") or []
        if control.get("fsm_id") == 802 and "controller_not_walking" in reasons:
            return "走跑 802 的自动速度控制尚未核验，保留定位，未启用导航"
        if control.get("safety") == "ready" and not reasons:
            return "运动已锁定，需在导航终端手动启用"
        return "运动未启用或已暂停" + (" · " + ", ".join(reasons) if reasons else "")
    adapter = control.get("adapter") or {}
    if not adapter.get("permitted") or adapter.get("shadow", True) or adapter.get("reasons"):
        reasons = adapter.get("reasons") or []
        return "实机运动接口未启用" + (" · " + ", ".join(reasons) if reasons else "")
    return ""
