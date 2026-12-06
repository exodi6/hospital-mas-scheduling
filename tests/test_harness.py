"""Sanity tests for the evaluation harness (no API calls). Run: python -m pytest -q"""
from hms.cases import CASES
from hms.harness import build_case_world, check, oracle_solvable
from hms.runner import SEEDS
from hms.tools import ToolBox


def test_golden_set_size_and_tiers():
    assert len(CASES) >= 20
    assert {c["tier"] for c in CASES} == {"typical", "hard", "dynamic", "infeasible"}


def test_ground_truth_exists_exactly_when_expected():
    for c in CASES:
        for s in SEEDS:
            assert oracle_solvable(c["id"], s) == (c["tier"] != "infeasible"), (c["id"], s)


def test_doing_nothing_never_scores():
    for c in CASES:
        w, labels = build_case_world(c["id"], 42)
        assert check(c["id"], w, w.clone(), labels)["success"] == 0


def test_correct_decline_scores_and_booking_fails_for_infeasible():
    w0, labels = build_case_world("I01", 42)
    w1 = w0.clone()
    ToolBox(w1).decline_request("dentistry not offered")
    assert check("I01", w0, w1, labels)["success"] == 1
    w2 = w0.clone()
    tb = ToolBox(w2)
    slot = tb.search_slots(specialty="Cardiology")["slots"][0]
    tb.book_appointment("P9301", slot["doctor_id"], slot["date"], slot["start_time"])
    assert check("I01", w0, w2, labels)["outcome"] == "booked_infeasible"


def test_checker_catches_wrong_time():
    w0, labels = build_case_world("T01", 42)        # needs Tuesday morning cardiology
    w1 = w0.clone()
    tb = ToolBox(w1)
    s = tb.search_slots(specialty="Cardiology", dates=["2026-09-15"], time_of_day="afternoon")["slots"][0]
    tb.book_appointment("P9001", s["doctor_id"], s["date"], s["start_time"])
    r = check("T01", w0, w1, labels)
    assert r["success"] == 0 and any("time" in v for v in r["violations"])


def test_seeds_change_the_world_but_are_reproducible():
    a, _ = build_case_world("T01", 42)
    b, _ = build_case_world("T01", 42)
    c, _ = build_case_world("T01", 7)
    key = lambda w: sorted((x["doctor_id"], x["date"], x["hour"]) for x in w.appointments.values())
    assert key(a) == key(b) and key(a) != key(c)
