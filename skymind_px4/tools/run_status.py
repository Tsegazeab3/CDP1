"""
SkyMind run loading and status classification (no matplotlib; importable by tests).

Status of a run directory:
    COMPLETED                               valid summary, final_state DONE
    NO FLIGHT — PRE-FLIGHT CHECK ONLY       valid summary, final_state PREFLIGHT_OK (run without --authorize)
    NO FLIGHT — CANCELLED BEFORE ARMING     valid summary, final_state CANCELLED (authorisation declined/timed out)
    FAILED (<final_state>)                  valid summary, the controller ended the run in a non-DONE state
    INCOMPLETE — NO VALID SUMMARY           summary.json missing / unreadable / missing required keys
                                            (controller crash, process kill, power loss, ...)
    INCONSISTENT — <reason>                 valid summary but it contradicts the other logged files

Rules: an INCOMPLETE run is never dropped, never gets a "final" metric (min separation etc.) - only its partial
telemetry facts (rows, last logged state / time) are reported, explicitly labelled as partial.
"""
import csv
import json
import os

INCOMPLETE = "INCOMPLETE — NO VALID SUMMARY"
REQUIRED_SUMMARY_KEYS = ("final_state", "exit_code", "telemetry_rows", "min_sep_airborne_m")
LABELS = {("none", 1): "A  baseline (no coordination)", ("cpa", 1): "B1 CPA, Drone 1 priority",
          ("cpa", 2): "B2 CPA, Drone 2 priority", ("full", 1): "C  full stack, Drone 1 priority",
          ("full", 2): "C' full stack, Drone 2 priority"}


def _read_json(path, problems, name):
    if not os.path.exists(path):
        problems.append(f"{name} missing")
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        problems.append(f"{name} unreadable ({type(e).__name__})")
        return None


def _read_csv(path, problems, name):
    if not os.path.exists(path):
        problems.append(f"{name} missing")
        return []
    try:
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    except (OSError, csv.Error) as e:
        problems.append(f"{name} unreadable ({type(e).__name__})")
        return []


def load(run_dir):
    problems = []
    name = os.path.basename(os.path.normpath(run_dir))
    meta = _read_json(os.path.join(run_dir, "run_meta.json"), problems, "run_meta.json") or {}
    raw_summary = _read_json(os.path.join(run_dir, "summary.json"), problems, "summary.json")
    tel = _read_csv(os.path.join(run_dir, "telemetry.csv"), problems, "telemetry.csv")
    ev = _read_csv(os.path.join(run_dir, "events.csv"), problems, "events.csv")
    args = meta.get("args", {})
    try:
        key = (args.get("coordination"), int(args.get("priority", 1)))
    except (TypeError, ValueError):
        key = (args.get("coordination"), None)
    source = meta.get("source", "unknown (no run_meta.json)" if not meta else "unknown")

    summary_valid = isinstance(raw_summary, dict) and all(k in raw_summary for k in REQUIRED_SUMMARY_KEYS)
    if raw_summary is not None and not summary_valid:
        problems.append("summary.json lacks required keys: " + ", ".join(
            k for k in REQUIRED_SUMMARY_KEYS if not isinstance(raw_summary, dict) or k not in raw_summary))
    if not summary_valid:
        status = INCOMPLETE
        summary = {}
    else:
        summary = raw_summary
        fs = summary["final_state"]
        if summary.get("telemetry_rows") is not None and tel and summary["telemetry_rows"] != len(tel):
            status = (f"INCONSISTENT — summary says {summary['telemetry_rows']} telemetry rows, "
                      f"telemetry.csv has {len(tel)}")
        else:
            status = ("COMPLETED" if fs == "DONE" else
                      "NO FLIGHT — PRE-FLIGHT CHECK ONLY" if fs == "PREFLIGHT_OK" else
                      "NO FLIGHT — CANCELLED BEFORE ARMING" if fs == "CANCELLED" else f"FAILED ({fs})")
    partial = dict(rows=len(tel), last_state=tel[-1]["state"] if tel else None,
                   last_t_s=tel[-1]["t_s"] if tel else None,
                   exceptions_logged=os.path.exists(os.path.join(run_dir, "exceptions.log")),
                   events=len(ev))
    return dict(dir=run_dir, name=name, meta=meta, summary=summary, summary_valid=summary_valid, status=status,
                problems=problems, partial=partial, tel=tel, ev=ev, key=key,
                label=LABELS.get(key, f"{key[0]} p{key[1]}"), source=source, sil="SIL" in source)


def final_metric(run, key):
    """A final metric exists ONLY for runs with a valid summary. Never derived from partial telemetry."""
    return run["summary"].get(key) if run["summary_valid"] else None
