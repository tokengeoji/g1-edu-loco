"""Exercise the compact successor's run isolation and material course contracts."""

import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from compact_continuation import ENV, MODE, geometry, runtime_env


def panel():
    course = {
        "command_protocol": "operator-clock-v1",
        "finish_hold_s": 1.0,
        "loaded_slip_criteria": {"max_contiguous_above_floor_path_m": 0.009},
        "collider_geometry": {"lane_layout": "legacy"},
    }
    lanes = []
    for slot in range(75):
        actual = deepcopy(course)
        actual.update(
            command_protocol="random-speed-entry-v3",
            command_experiment={"mode": "random-speed-entry-v3", "seed": 31001, "rollout": 0},
            collider_geometry={"lane_layout": MODE, "lane_world_z_m": 0.0},
        )
        lanes.append({"slot": slot, "course_geometry": actual})
    return [course] * 75, {"lanes": lanes, "seed": 31001}


def test_verified_only_layout_enters_static_manifest():
    parent, scheduled = panel()
    compact = geometry(parent, scheduled)
    assert len(compact) == 75
    for slot, course in enumerate(compact):
        assert course["command_protocol"] == "operator-clock-v1"
        assert "command_experiment" not in course
        assert course["collider_geometry"] == scheduled["lanes"][slot]["course_geometry"]["collider_geometry"]
        assert parent[slot]["collider_geometry"]["lane_layout"] == "legacy"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("finish_hold_s", 0.5),
        ("loaded_slip_criteria", {"max_contiguous_above_floor_path_m": 0.010}),
        ("command_protocol", "arrival-latched-v1"),
        ("collider_geometry", {"lane_layout": "legacy"}),
        ("command_experiment", {"mode": "random-speed-entry-v3", "seed": 11, "rollout": 0}),
    ],
)
def test_reject_mixed_safety_rule_geometry_or_command(key, value):
    parent, scheduled = panel()
    scheduled["lanes"][31]["course_geometry"][key] = value
    with pytest.raises(ValueError):
        geometry(parent, scheduled)


def test_launch_uses_only_authorized_stair_configuration(monkeypatch):
    monkeypatch.setenv("G1_STAIR_LANE_LAYOUT", "legacy")
    monkeypatch.setenv("G1_STAIR_OBS_NOISE", "dummy")
    actual = runtime_env(Path("/source"))
    assert {k: v for k, v in actual.items() if k.startswith("G1_STAIR_")} == ENV
    assert actual["PYTHONPATH"] == "/source"
