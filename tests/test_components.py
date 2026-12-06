"""Tests for the tools, the non-agentic baseline, the response cache and the analysis (no API calls)."""
import json
import os
from pathlib import Path

import pytest

from hms.harness import build_case_world, check
from hms.nonagentic import run_nonagentic
from hms.runner import run_case
from hms.tools import ToolBox

ROOT = Path(__file__).resolve().parents[1]


def test_booking_tool_refuses_structurally_invalid_slots():
    w, _ = build_case_world("D01", 42)            # D03 is unavailable all Wednesday
    tb = ToolBox(w)
    r = tb.book_appointment("P9999", "D03", "2026-09-16", "10:00")
    assert not r.get("ok")
    r = tb.book_appointment("P9999", "D01", "2026-09-13", "10:00")   # Sunday, closed
    assert not r.get("ok")


def test_checker_flags_collateral_changes():
    w0, labels = build_case_world("T01", 42)
    w1 = w0.clone()
    tb = ToolBox(w1)
    other = next(k for k, a in w1.appointments.items() if a["patient_id"].startswith("PX"))
    tb.cancel_appointment(other)
    s = tb.search_slots(specialty="Cardiology", dates=["2026-09-15"], time_of_day="morning")["slots"][0]
    tb.book_appointment("P9001", s["doctor_id"], s["date"], s["start_time"])
    r = check("T01", w0, w1, labels)
    assert r["success"] == 0


@pytest.mark.parametrize("case", ["T01", "H01", "D01", "I01"])
def test_nonagentic_baseline_is_deterministic(case):
    a = run_case("NA", case, 42, save=False)[0]
    b = run_case("NA", case, 42, save=False)[0]
    assert (a["success"], a["outcome"], a["violations"]) == (b["success"], b["outcome"], b["violations"])


def test_offline_replay_reproduces_a_saved_run():
    """A saved LLM run must replay exactly from runs/cache (no network)."""
    saved = json.loads((ROOT / "runs/logs/MAS-A/42/H04.json").read_text(encoding="utf-8"))["result"]
    os.environ["HMS_OFFLINE"] = "1"
    try:
        res = run_case("MAS-A", "H04", 42, save=False)[0]
    finally:
        os.environ.pop("HMS_OFFLINE")
    for k in ("success", "outcome", "tokens", "llm_calls", "tool_calls", "rejections"):
        assert res[k] == saved[k], k


def test_error_analysis_gives_one_primary_code_per_failed_run():
    s = json.loads((ROOT / "results/summary.json").read_text(encoding="utf-8"))
    for cond, n in s["n_failed_runs"].items():
        assert sum(s["errors_primary"][cond].values()) == n, cond


def test_paper_numbers_match_results():
    """Every key number printed in the report must come from results/summary.json."""
    s = json.loads((ROOT / "results/summary.json").read_text(encoding="utf-8"))["conditions"]
    tex = "".join((ROOT / "paper" / f).read_text(encoding="utf-8") for f in ("sec_results.tex",))
    for cond in s:
        c = s[cond]
        assert f".{round(c['success']['mean'] * 1000):03d} $\\pm$ .{round(c['success']['sd'] * 1000):03d}" in tex, cond
        if c["tokens"]["mean"] > 0:
            tok = f"{c['tokens']['mean']:,.0f}".replace(",", "{,}")
            assert tok in tex, (cond, tok)
