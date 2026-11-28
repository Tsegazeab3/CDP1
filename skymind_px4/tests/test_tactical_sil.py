"""
Horizontal tactical layer (coordination=tactical) - offline kinematic SIL (NOT Gazebo/PX4 evidence).
Strategic layer: scenario 'xcollide' gives both drones a symmetric crossing = designed collision course, same altitude.
"""
import math

import pytest

import kinematic_sil as ks


def run(*args, seed=1):
    s, ev, rows, node, _ = ks.run(["--quiet", "--scenario", "xcollide", "--seed", str(seed)] + list(args))
    return s, rows, node


def test_without_tactical_layer_the_drones_collide():
    s, rows, node = run("--coordination", "none", "--allow-collision")
    assert s["true_min_airborne_sep_m"] < 0.5          # centres meet: a collision in a physical simulation


def test_collision_demo_flag_is_refused_outside_the_baseline():
    import skymind_controller as sc
    with pytest.raises(SystemExit):
        sc.parse_args(["--coordination", "tactical", "--allow-collision"])


@pytest.mark.parametrize("extra", [[], ["--rtf", "0.8"], ["--spawn2=0.4,10.0"], ["--spawn2=-0.4,10.0"],
                                   ["--priority", "2"]])
@pytest.mark.parametrize("seed", [1, 2])
def test_tactical_layer_avoids_the_collision_horizontally(extra, seed):
    s, rows, node = run("--coordination", "tactical", *extra, seed=seed)
    assert s["final_state"] == "DONE"
    assert s["true_min_airborne_sep_m"] > 3.0
    assert node.tac_trips >= 1
    route = [r for r in rows if r["state"] == "ROUTE"]
    assert max(abs(r["alt1"] - r["alt2"]) for r in route) < 0.3      # horizontal only: same altitude throughout
    assert all(math.hypot(*u.avoid_offset) < 1e-6 for u in node.uavs)  # back on the routes at the end


def test_tactical_layer_is_route_independent():
    s, rows, node = ks.run(["--quiet", "--scenario", "xcross", "--seed", "1", "--coordination", "tactical"])[:3]
    assert s["final_state"] == "DONE" and s["true_min_airborne_sep_m"] > 3.0


@pytest.mark.parametrize("emergency", [1, 2])
def test_emergency_drone_keeps_its_path_and_the_other_takes_the_sidestep(emergency):
    s, ev, rows, node, _ = ks.run(["--quiet", "--scenario", "xcollide", "--seed", "1", "--coordination", "tactical",
                                   "--emergency", str(emergency)])
    assert s["final_state"] == "DONE" and s["true_min_airborne_sep_m"] > 3.0
    other = 2 if emergency == 1 else 1
    route = [r for r in rows if r["state"] == "ROUTE"]
    # emergency drone stays on its straight route (East = 5/7 * North for drone 1, 10 - 5/7 * North for drone 2)
    def dev(r, d):
        n, e = r[f"n{d}"], r[f"e{d}"]
        line_e = 5 / 7 * n if d == 1 else 10 - 5 / 7 * n
        return abs(e - line_e) / (1 + (5 / 7) ** 2) ** 0.5
    mid = [r for r in route if 2 < r[f"n{emergency}"] < 12]
    assert max(dev(r, emergency) for r in mid) < 0.6
    assert max(dev(r, other) for r in [r for r in route if 2 < r[f"n{other}"] < 12]) > 1.5
