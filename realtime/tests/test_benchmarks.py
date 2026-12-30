"""The numbers of the benchmarks mean what BENCHMARKS.md says they mean."""
import numpy as np
import pytest


def test_repeated_contacts_and_safety_transitions_survive_simulation_reports():
    from types import SimpleNamespace as NS

    from realtime.g1_adapter.mock_robot import SimBody
    from realtime.navigation.navigator import Mode
    from realtime.simulation.closed_loop import ClosedLoop
    from realtime.simulation.live_robot import LiveRobot

    contacts = [dict(t=i, what="walker") for i in range(12)]
    events = [(i, "stop" if i % 2 else "walk") for i in range(45)]
    robot = NS(pose=lambda: np.zeros(3), t=50., contacts=contacts, collisions=True, fallen=False)
    core = NS(nav=NS(mode=Mode.ARRIVED), safety=NS(events=events, state=NS(value="ready")),
              map=NS(monitor=None), status=dict)
    sim = NS(robot=robot, world=NS(name="crossing", goal=None), core=core, run_cfg=NS(seed=1),
             search=None, trace=[], path_length=3., min_clearance=0., min_walker=0.,
             odometry_error=dict, map_error=lambda: 0, timeline=events, wall=1.,
             find=False, final=dict(mode="arrived"), errors=[], sessions=1, events=events)
    loop, live = ClosedLoop.report(sim), LiveRobot.result(sim)
    assert not loop["success"] and not live["success"]
    assert loop["collisions"] == live["collisions"] == SimBody.outcome(sim)["collisions"] == contacts
    assert loop["safety_events"] == loop["timeline"] == live["events"] == events


def test_a_failed_run_counts_as_the_longest_one():
    """Otherwise a usage of the model that gives up in the difficult cases would look faster."""
    from realtime.benchmarks.model_delay import summary

    def row(seed, **changes):
        r = dict(scene="crossing", usage="hold", model="oracle", delay=0.2, lookahead=1.0, seed=seed, success=True, mode="arrived", time_s=20.0, path_m=5.0, goal_distance_m=0.2,
                 collisions=[], fallen=False, min_clearance_m=0.5, min_pedestrian_gap_m=0.4, turn_rms=0.2, off_route_mean_m=0.05, gate_cut=0.0, usable=None)
        return r | changes
    into, by = ({"t": 9.0, "until": 9.5, "what": "walker_1", "approach": v, "speed": 0.4} for v in (0.3, -0.2))
    s, = summary([row(0), row(1, time_s=30.0, success=False, collisions=[into]), row(2, time_s=14.0, success=False, mode="goto", fallen=True, collisions=[by, by]),
                  row(3, time_s=120.0, success=False, mode="waiting", goal_distance_m=3.0)], longest=120.0)
    assert (s["runs"], s["arrived"], s["reached_goal"], s["fallen"], s["out_of_time"]) == (4, 1, 2, 1, 1)
    assert s["time_s_p50"] == 20.0 and s["time_s_p50_all"] == 120.0            # 20, 120, 120, 120
    assert (s["contact_runs"], s["robot_walked_into"], s["walked_into_robot"]) == (2, 1, 2)


@pytest.mark.parametrize("lookalike", [False, True])
def test_the_lookalike_deceives_the_simulated_detector_at_any_distance(lookalike):
    from types import SimpleNamespace

    from realtime.benchmarks.find_object import make_detector
    from realtime.simulation.world import World

    w = World(name="room", goal=(0, 0, None)).floor(-2, -3, 6, 3).box(1.5, -0.2, 0, 1.9, 0.2, 1.4, label="carton")
    eyes = make_detector({"latency": 0.1, "detector": "sim", "miss": 0.0, "lookalike": lookalike}, 0)
    pose = SimpleNamespace(at=lambda t: (np.eye(3)[None], np.array([[0.0, 0.0, 1.0]])))
    T = np.eye(4)
    T[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    eyes.attach(SimpleNamespace(world=w, scene=w.scene()[0], history=pose, walker_ids=[], robot=SimpleNamespace(t=0.0), fault=lambda kind: None,
                                camera=SimpleNamespace(truth=SimpleNamespace(T_imu_cam=T))))
    assert eyes.submit(np.full((480, 640, 3), 90, np.uint8), 0.0, ["extinguisher"])
    _, found, texts = eyes._ready
    score = found.scores(texts["extinguisher"])[0, 0]
    assert score > 0.25 if lookalike else score < 0.12
