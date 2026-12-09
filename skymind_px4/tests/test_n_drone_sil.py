"""4-drone controller (scenarios x4 / plus4) in the kinematic SIL harness: real SkyMindController, fake PX4.
NOT flight evidence - checks the N-drone controller logic before any PX4 SITL flight."""
import pytest
import kinematic_sil as ks


def run(*args):
    s, ev, rows, node, _ = ks.run(list(args) + ["--quiet"])
    return s, node


@pytest.mark.parametrize("scenario", ["x4", "plus4"])
def test_tactical_keeps_four_drones_apart(scenario):
    s, node = run("--scenario", scenario, "--coordination", "tactical")
    assert s["final_state"] == "DONE" and s["exit_code"] == 0
    assert s["true_min_airborne_sep_m"] > 3.0
    assert s["ever_armed"] == [True] * 4 and s["armed_at_end"] == [False] * 4
    assert node.tac_trips >= 4
    assert all(abs(o[0]) < 1e-6 and abs(o[1]) < 1e-6 for o in (u.avoid_offset for u in node.uavs)), "offsets removed"


def test_baseline_x4_collides_without_tactical_layer():
    s, _ = run("--scenario", "x4", "--coordination", "none", "--allow-collision")
    assert s["true_min_airborne_sep_m"] < 1.0, "x4 is a designed collision course"


def test_baseline_x4_critical_abort_without_demo_flag():
    s, _ = run("--scenario", "x4", "--coordination", "none")
    assert s["final_state"] in ("ABORTED", "FAILED") or s["exit_code"] != 0
    assert s["armed_at_end"] == [False] * 4


def test_invalid_velocity_aborts_and_lands_all():
    s, _ = run("--scenario", "x4", "--coordination", "tactical", "--vel-invalid-at", "15")
    assert s["exit_code"] != 0
    assert s["armed_at_end"] == [False] * 4 and max(s["alt_at_end"]) < 0.3


def test_emergency_drone_keeps_its_path():
    s, node = run("--scenario", "x4", "--coordination", "tactical", "--emergency", "3")
    assert s["final_state"] == "DONE" and s["true_min_airborne_sep_m"] > 2.0
    assert node.tacn.emergency == 3


def test_unsupported_mode_rejected_for_four_drones():
    import skymind_controller as sc
    with pytest.raises(ValueError):
        sc.apply_scenario("x4", 1, "full")
    sc.apply_scenario("xcross", 1, "full")          # restore module state for other tests


@pytest.mark.parametrize("rtf", [1.0, 0.4])
def test_six_drones_tactical_also_at_low_real_time_factor(rtf):
    s, node = run("--scenario", "x6", "--coordination", "tactical", "--rtf", str(rtf))
    assert s["final_state"] == "DONE" and s["true_min_airborne_sep_m"] > 2.5
    assert s["ever_armed"] == [True] * 6 and s["armed_at_end"] == [False] * 6


def test_six_drones_collide_without_tactical_layer():
    s, _ = run("--scenario", "x6", "--coordination", "none", "--allow-collision")
    assert s["true_min_airborne_sep_m"] < 1.0
