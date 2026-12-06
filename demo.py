"""Live demo: run one golden case through the three systems and print the trace and the score.

    python demo.py --case H04 --seed 42            # a chosen case
    python demo.py --random                         # a random golden case (examiner's choice)
    python demo.py --case D01 --offline             # replay saved responses only (no API calls)
"""
import argparse
import json
import os
import random
import sys


def show(res, run, verbose):
    print(f"   -> outcome: {res['outcome']}  success={res['success']}  violations={res['violations']}")
    print(f"      llm_calls={res['llm_calls']} tool_calls={res['tool_calls']} replans={res['replans']} "
          f"reviewer/self-check rejections={res['rejections']} tokens={res['tokens']} latency={res['latency_s']}s")
    if verbose:
        for t in run.trace:
            if t["type"] == "tool":
                print(f"      [{t['agent']:>10s}] {t['tool']}({json.dumps(t['args'])[:110]}) -> {t['result'][:110]}")
            elif t["type"] == "message":
                print(f"      [{t['agent']:>10s}] says: {t['content'][:160]!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--offline", action="store_true", help="replay cached LLM responses only")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--systems", nargs="*", default=["NA", "SA-A", "MAS-A"])
    a = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")   # old Windows consoles cannot print every character
    if a.offline:
        os.environ["HMS_OFFLINE"] = "1"
    from hms.cases import CASES, CASE_BY_ID
    from hms.runner import run_case
    cid = random.choice([c["id"] for c in CASES]) if a.random or not a.case else a.case
    cid = cid.strip().upper()
    if cid not in CASE_BY_ID:
        sys.exit(f"Unknown case {cid}. Choose one of: " + ", ".join(c["id"] for c in CASES))
    c = CASE_BY_ID[cid]
    print(f"Case {cid} ({c['tier']}), seed {a.seed}\nRequest: {c['text']}\n")
    for cond in a.systems:
        print(f"== {cond}")
        res, run = run_case(cond, cid, a.seed, save=False)
        if res["error"]:
            print("   error:", res["error"])
        show(res, run, not a.quiet)
        print()


if __name__ == "__main__":
    main()
