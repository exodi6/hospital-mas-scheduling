"""Run one condition on one case and seed; save the full log."""
from __future__ import annotations

import json
import time
from pathlib import Path

from .agents import Run, run_multi, run_single
from .harness import CASE_BY_ID, build_case_world, check
from .llm import LLM
from .nonagentic import run_nonagentic

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "runs" / "logs"

CONDITIONS = {
    # name: (system, roles->model alias, variant)
    "NA": ("nonagentic", {}, None),
    "SA-A": ("single", {"single": "A"}, None),
    "MAS-A": ("multi", dict(matching="A", timeslot="A", scheduling="A", reviewer="A"), "full"),
    "MAS-A-noReviewer": ("multi", dict(matching="A", timeslot="A", scheduling="A", reviewer="A"), "no_reviewer"),
    "MAS-A-noMatching": ("multi", dict(matching="A", timeslot="A", scheduling="A", reviewer="A"), "no_matching"),
    "MAS-matchB": ("multi", dict(matching="B", timeslot="A", scheduling="A", reviewer="A"), "full"),
    "SA-B": ("single", {"single": "B"}, None),
    "MAS-B": ("multi", dict(matching="B", timeslot="B", scheduling="B", reviewer="B"), "full"),
}
SEEDS = [42, 7, 99]


def run_case(condition, case_id, seed, cases=CASE_BY_ID, save=True):
    system, roles, variant = CONDITIONS[condition]
    case = cases[case_id]
    w0, labels = build_case_world(case_id, seed)
    w1 = w0.clone()
    run = Run(w1, seed)
    t0 = time.perf_counter()
    err = None
    try:
        if system == "nonagentic":
            run_nonagentic(run, case["text"])
        elif system == "single":
            run_single(run, case["text"], LLM(roles["single"]))
        else:
            run_multi(run, case["text"], {r: LLM(a) for r, a in roles.items()}, variant)
    except Exception as e:  # a crashed run is a failed run, never a silent skip
        err = f"{type(e).__name__}: {e}"
        run.terminated = "error"
    wall = time.perf_counter() - t0
    score = check(case_id, w0, w1, labels)
    m = run.meter.summary()
    res = {
        "condition": condition, "case": case_id, "tier": case["tier"], "seed": seed, **score,
        "tool_calls": len(run.tb.calls), "tool_errors": sum(1 for c in run.tb.calls if not c["ok"]),
        "replans": run.replans, "rejections": run.rejections, "verdicts": run.verdicts, "terminated": run.terminated, "error": err,
        **{k: v for k, v in m.items() if k != "by_role"}, "by_role": m["by_role"],
        "latency_s": round(m["llm_latency_s"] + (wall - m["llm_latency_s"] - m["rate_limit_wait_s"]
                                                 if system != "nonagentic" else wall), 3)
        if system != "nonagentic" else round(wall, 4),
    }
    if system != "nonagentic":
        # latency excludes rate-limit back-off (reported separately)
        res["latency_s"] = round(max(0.0, wall - m["rate_limit_wait_s"]), 3)
    if save:
        save_log(res, run, case["text"])
    return res, run


def save_log(res, run, request):
    p = LOG_DIR / res["condition"] / str(res["seed"])
    p.mkdir(parents=True, exist_ok=True)
    (p / f"{res['case']}.json").write_text(json.dumps({"result": res, "request": request, "trace": run.trace,
                                                       "tool_calls": run.tb.calls},
                                                      ensure_ascii=False, indent=1, default=str), encoding="utf-8")
