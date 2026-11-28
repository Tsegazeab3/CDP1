"""
Logging and analysis integrity (I-2). Uses the PRODUCTION RunLogger and the analysis status logic
(tools/run_status.py); the end-to-end report is produced by tools/analyze_runs.py in a subprocess (python3 -s).
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

import kinematic_sil as ks

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(os.path.dirname(HERE), "tools")
sys.path.insert(0, TOOLS)
import run_status  # noqa: E402


@pytest.fixture(scope="module")
def good_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("runs")
    s, ev, rows, node, ls = ks.run(["--quiet", "--coordination", "cpa", "--seed", "8", "--log-dir", str(d)])
    return s["logger_run_dir"]


def clone(src, dst_root, name):
    dst = os.path.join(dst_root, name)
    shutil.copytree(src, dst)
    return dst


def test_valid_run_is_completed(good_run):
    r = run_status.load(good_run)
    assert r["status"] == "COMPLETED" and r["summary_valid"] and r["summary"]["summary_schema"] == 2
    assert run_status.final_metric(r, "min_sep_airborne_m") is not None
    assert not os.path.exists(os.path.join(good_run, ".summary.json.tmp"))     # atomic write left no temp file


def test_reproduce_audit_failure_missing_summary(good_run, tmp_path):
    """The exact failure found in the pre-takeoff audit: summary.json absent (crash) -> previously 'none recorded'."""
    d = clone(good_run, tmp_path, "crashed_run")
    os.remove(os.path.join(d, "summary.json"))
    r = run_status.load(d)
    assert r["status"] == run_status.INCOMPLETE == "INCOMPLETE — NO VALID SUMMARY"
    assert run_status.final_metric(r, "min_sep_airborne_m") is None          # never invented
    assert r["partial"]["rows"] > 0 and "summary.json missing" in r["problems"]


@pytest.mark.parametrize("content", ['{"final_state": "DONE", "exit_c', "", "[]", '{"final_state": "DONE"}'])
def test_truncated_or_partial_summary_is_incomplete(good_run, tmp_path, content):
    d = clone(good_run, tmp_path, "bad")
    with open(os.path.join(d, "summary.json"), "w") as f:
        f.write(content)
    assert run_status.load(d)["status"] == run_status.INCOMPLETE


def test_row_count_mismatch_is_inconsistent(good_run, tmp_path):
    d = clone(good_run, tmp_path, "mismatch")
    p = os.path.join(d, "summary.json")
    s = json.load(open(p))
    s["telemetry_rows"] += 7
    json.dump(s, open(p, "w"))
    assert run_status.load(d)["status"].startswith("INCONSISTENT")


def test_missing_everything_still_reported(tmp_path):
    d = tmp_path / "empty_run"
    d.mkdir()
    r = run_status.load(str(d))
    assert r["status"] == run_status.INCOMPLETE and r["partial"]["rows"] == 0 and len(r["problems"]) >= 3


def test_logger_never_closed_leaves_partial_logs_and_no_summary(tmp_path):
    """Simulated hard crash: the process dies before close(). Partial telemetry must survive; no summary exists."""
    import fixture
    import skymind_logger
    lg = skymind_logger.RunLogger(str(tmp_path), dict(scenario="xcross", coordination="cpa", priority=1),
                                  {}, clock=fixture.CLOCK.monotonic, source="test")
    hx = fixture.Harness(logger=lg)
    hx.node.logger = lg
    hx.advance(ticks=25)            # 25 rows; flush happens every 10 rows
    hx.destroy()
    r = run_status.load(lg.run_dir)
    assert r["status"] == run_status.INCOMPLETE and r["partial"]["rows"] >= 20


def test_logger_close_is_idempotent(tmp_path):
    import fixture
    import skymind_logger
    lg = skymind_logger.RunLogger(str(tmp_path), dict(scenario="xcross", coordination="cpa", priority=1),
                                  {}, clock=fixture.CLOCK.monotonic, source="test")
    hx = fixture.Harness(logger=lg)
    hx.node.logger = lg
    hx.advance(ticks=3)
    assert lg.close(hx.node) is not None and lg.close(hx.node) is None
    hx.destroy()


def test_report_keeps_failed_and_incomplete_runs_visible(good_run, tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    ok = clone(good_run, runs, "ok_run")
    crashed = clone(good_run, runs, "crashed_run")
    os.remove(os.path.join(crashed, "summary.json"))
    failed = clone(good_run, runs, "failed_run")
    p = os.path.join(failed, "summary.json")
    s = json.load(open(p))
    s["final_state"] = "FAILED"
    json.dump(s, open(p, "w"))
    out = tmp_path / "report"
    res = subprocess.run(["python3", "-s", os.path.join(TOOLS, "analyze_runs.py"), ok, crashed, failed,
                          "--out", str(out)], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    rep = open(out / "COMPARISON_REPORT.md").read()
    assert rep.count("INCOMPLETE — NO VALID SUMMARY") >= 3          # status table, results table, anomalies
    assert "**crashed_run** status: **INCOMPLETE — NO VALID SUMMARY**" in rep
    assert "**failed_run** status: **FAILED (FAILED)**" in rep
    assert "none recorded" not in rep
    crashed_row = [line for line in rep.splitlines() if line.startswith("| crashed_run | **INCOMPLETE")][0]
    assert crashed_row.count("| - ") >= 9                            # no metric invented for the crashed run
    assert (out / "comparison_min_separation.png").exists() and (out / "crashed_run_separation.png").exists()
    assert "SIL model" in rep                                         # model vs Gazebo still distinguished


@pytest.mark.parametrize("fs,expected", [("PREFLIGHT_OK", "NO FLIGHT — PRE-FLIGHT CHECK ONLY"),
                                         ("CANCELLED", "NO FLIGHT — CANCELLED BEFORE ARMING"),
                                         ("FAILED", "FAILED (FAILED)")])
def test_non_flight_runs_are_not_labelled_failed(good_run, tmp_path, fs, expected):
    d = clone(good_run, tmp_path, "r_" + fs)
    p = os.path.join(d, "summary.json")
    s = json.load(open(p))
    s["final_state"] = fs
    json.dump(s, open(p, "w"))
    assert run_status.load(d)["status"] == expected
