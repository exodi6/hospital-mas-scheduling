"""Run conditions x golden cases x seeds. Resumable: finished runs (saved logs) are skipped.

    python run_experiments.py --conditions NA SA-A MAS-A --workers 4
    python run_experiments.py --all

LLM responses are cached in runs/cache, so re-running replays them exactly
(set HMS_OFFLINE=1 to guarantee no API call is made).
"""
import argparse
import concurrent.futures as cf
import json
import sys
import time

from hms.cases import CASES
from hms.harness import CASE_BY_ID
from hms.runner import CONDITIONS, LOG_DIR, SEEDS, run_case, save_log

STOP = {"flag": False}


def one(cond, cid, seed, force):
    path = LOG_DIR / cond / str(seed) / f"{cid}.json"
    if path.exists() and not force:
        return json.loads(path.read_text(encoding="utf-8"))["result"], True
    if STOP["flag"]:
        return None, False
    res, run = run_case(cond, cid, seed, save=False)
    if res["error"] and "quota exhausted" in res["error"]:
        STOP["flag"] = True          # daily quota: do not record a fake failure; resume later
        print(f"!! quota exhausted at {cond}/{seed}/{cid}; stopping. Re-run later to resume.", flush=True)
        return None, False
    save_log(res, run, CASE_BY_ID[cid]["text"])
    return res, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--cases", nargs="*", default=[c["id"] for c in CASES])
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    conds = list(CONDITIONS) if a.all else a.conditions
    for cond in conds:
        t0 = time.time()
        jobs = [(cond, cid, s) for s in a.seeds for cid in a.cases]
        ok = n = 0
        with cf.ThreadPoolExecutor(a.workers if cond != "NA" else 1) as ex:
            for res, cached in ex.map(lambda j: one(*j, a.force), jobs):
                if res is None:
                    continue
                n += 1
                ok += res["success"]
                if not cached:
                    print(f"{cond:18s} s={res['seed']:<3d} {res['case']}  {res['outcome']:16s} "
                          f"calls={res['llm_calls']:<3d} tok={res['tokens']:<6d} {res['terminated']}", flush=True)
        print(f"== {cond}: {ok}/{n} correct  ({time.time() - t0:.0f}s)", flush=True)
        if STOP["flag"]:
            sys.exit(2)


if __name__ == "__main__":
    main()
