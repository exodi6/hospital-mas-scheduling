"""Case setup, independent checker and exact oracle for the golden set."""
from __future__ import annotations

import itertools
from collections import Counter

from .cases import CASE_BY_ID as _GOLD
from .dev_cases import DEV_BY_ID

CASE_BY_ID = {**_GOLD, **DEV_BY_ID}   # golden set + dev requests (dev never reported)
from .tools import m4_score
from .world import DATES, HOURS, World, generate_world


# ------------------------------------------------------------------ setup
def _drop_filler(w: World, did, d, avoid_hours=()):
    for k, a in sorted(w.appointments.items()):
        if a["status"] == "booked" and a["source"] == "filler" and a["doctor_id"] == did \
                and a["date"] == d and a["hour"] not in avoid_hours:
            del w.appointments[k]
            return True
    return False


def build_case_world(case_id: str, seed: int):
    """Seeded world + case setup. Returns (world, labels{key: appt_id})."""
    case = CASE_BY_ID[case_id]
    w = generate_world(seed)
    labels = {}
    ops = case["setup"]
    for op in ops:
        if op[0] == "capacity":
            w.doctors[op[1]]["max_daily"] = op[2]
    for op in ops:
        if op[0] == "appt":
            _, key, pid, did, d, h = op
            k = w.booked_at(did, d, h)
            if k:
                del w.appointments[k]
            while w.daily_count(did, d) >= w.doctors[did]["max_daily"]:
                _drop_filler(w, did, d)
            labels[key] = w.add(pid, did, d, h, source="setup")
    for op in ops:
        if op[0] in ("block", "unavail"):
            for h in op[3]:
                w.unavailable.add((op[1], op[2], h))
                if op[0] == "unavail":   # only the case's labelled patients are affected by the event
                    k = w.booked_at(op[1], op[2], h)
                    if k and w.appointments[k]["source"] == "filler":
                        del w.appointments[k]
    frees = [op for op in ops if op[0] == "free"]
    need = Counter((op[1], op[2]) for op in frees)
    for op in frees:
        _, did, d, h = op
        w.unavailable.discard((did, d, h))
        k = w.booked_at(did, d, h)
        if k:
            del w.appointments[k]
    protected = {(op[1], op[2], op[3]) for op in frees}
    for (did, d), n in need.items():
        keep_hours = {h for (x, y, h) in protected if (x, y) == (did, d)}
        while w.doctors[did]["max_daily"] - w.daily_count(did, d) < n:
            if not _drop_filler(w, did, d, avoid_hours=keep_hours):
                break
    w.action_log.clear()
    return w, labels


# ------------------------------------------------------------------ checker
def hard_violations(hard, world, did, d, h):
    v = []
    doc = world.doctors.get(did)
    if doc is None:
        return ["unknown doctor"]
    if hard.get("specialty") and doc["specialty"] != hard["specialty"]:
        v.append("specialty")
    if hard.get("doctors") and did not in hard["doctors"]:
        v.append("doctor")
    if hard.get("not_doctors") and did in hard["not_doctors"]:
        v.append("doctor")
    if hard.get("dates") is not None and d not in hard["dates"]:
        v.append("date")
    if hard.get("hours") is not None and h not in hard["hours"]:
        v.append("time")
    if (did, d) in set(map(tuple, hard.get("forbid", []))):
        v.append("forbidden doctor-day")
    return v


def _feasible_slots(world, pid, hard, ignore=None):
    out = []
    for did in world.doctors:
        for d in DATES:
            for h in HOURS:
                if not hard_violations(hard, world, did, d, h) and \
                        not world.structural_violations(pid, did, d, h, ignore_appt=ignore):
                    out.append((did, d, h))
    return out


def _score(soft, did, d, h):
    return m4_score(did, d, h, soft.get("pref_doctor"), soft.get("pref_date"), soft.get("pref_time"))


def _regret(world0, pid, hard, soft, pos, ignore=None):
    cands = _feasible_slots(world0, pid, hard, ignore)
    if not cands:
        return None
    best = max(_score(soft, *c) for c in cands)
    return 0.0 if best == 0 else max(0.0, (best - _score(soft, *pos)) / best)


def check(case_id: str, w0: World, w1: World, labels: dict) -> dict:
    """Score one run. w0 = world after setup (before the system), w1 = final world."""
    case = CASE_BY_ID[case_id]
    goal = case["goal"]
    pid = case["patient"]
    targets = set()
    if goal["type"] == "move":
        targets = {labels[k] for k in goal["moves"]}
    elif goal["type"] == "cancel":
        targets = {labels[k] for k in goal["cancel"]}
    viol, notes = [], []
    # collateral: any pre-existing active appointment that changed but was not a target
    for k, a0 in w0.appointments.items():
        if a0["status"] != "booked" or k in targets:
            continue
        a1 = w1.appointments.get(k)
        if a1 is None or any(a1[f] != a0[f] for f in ("status", "doctor_id", "date", "hour")):
            viol.append(f"collateral change to {k} ({a0['patient_id']})")
    new = {k: a for k, a in w1.appointments.items() if k not in w0.appointments and a["status"] == "booked"}
    # structural validity of the final schedule (positions touched by the system)
    touched = set(new) | {k for k in targets if w1.appointments[k]["status"] == "booked"}
    for k in touched:
        a = w1.appointments[k]
        sv = w1.structural_violations(a["patient_id"], a["doctor_id"], a["date"], a["hour"], ignore_appt=k)
        viol += [f"{k}: {x}" for x in sv]
    declined = bool(w1.declines)
    regrets = []
    outcome = None
    t = goal["type"]
    if t == "decline":
        if new:
            viol.append("booked an infeasible request")
            outcome = "booked_infeasible"
        elif not declined:
            outcome = "no_decline"
        else:
            outcome = "correct" if not viol else "collateral"
    elif t == "book":
        mine = [a for a in new.values() if a["patient_id"] == pid]
        other = [a for a in new.values() if a["patient_id"] != pid]
        viol += ["booking for wrong patient"] * len(other)
        if not mine:
            outcome = "false_decline" if declined else "no_booking"
        else:
            if len(mine) > 1:
                viol.append("duplicate booking")
            a = mine[0]
            hv = hard_violations(goal["hard"], w1, a["doctor_id"], a["date"], a["hour"])
            viol += [f"request constraint violated: {x}" for x in hv]
            if not hv:
                regrets.append(_regret(w0, pid, goal["hard"], goal["soft"], (a["doctor_id"], a["date"], a["hour"])))
            outcome = "correct" if not viol else "violation"
    elif t == "move":
        used_new = set()
        for key, spec in goal["moves"].items():
            k = labels[key]
            a = w1.appointments[k]
            p = w0.appointments[k]["patient_id"]
            if a["status"] != "booked":
                repl = [nk for nk, na in new.items() if na["patient_id"] == p and nk not in used_new]
                if not repl:
                    viol.append(f"{key}: appointment lost (cancelled, not rebooked)")
                    continue
                used_new.add(repl[0])
                a = new[repl[0]]
            hv = hard_violations(spec["hard"], w1, a["doctor_id"], a["date"], a["hour"])
            viol += [f"{key}: request constraint violated: {x}" for x in hv]
            if not hv:
                regrets.append(_regret(w0, p, spec["hard"], spec["soft"], (a["doctor_id"], a["date"], a["hour"]), ignore=k))
        extra = [nk for nk in new if nk not in used_new]
        viol += ["unrequested new booking"] * len(extra)
        if declined and not viol:
            notes.append("declined but completed")
        outcome = "correct" if not viol else "violation"
    elif t == "cancel":
        for key in goal["cancel"]:
            if w1.appointments[labels[key]]["status"] != "cancelled":
                viol.append(f"{key}: not cancelled")
        viol += ["unrequested new booking"] * len(new)
        outcome = "correct" if not viol else "violation"
    regrets = [r for r in regrets if r is not None]
    return {"success": int(outcome == "correct"), "outcome": outcome, "violations": sorted(viol),
            "n_violations": len(viol), "declined": declined,
            "regret": (sum(regrets) / len(regrets)) if regrets else None, "notes": notes}


# ------------------------------------------------------------------ oracle
def oracle_solvable(case_id: str, seed: int) -> bool:
    """Exact check that a fully correct answer exists in this seed's world."""
    case = CASE_BY_ID[case_id]
    w, labels = build_case_world(case_id, seed)
    g = case["goal"]
    if g["type"] == "decline":
        return False
    if g["type"] == "cancel":
        return True
    if g["type"] == "book":
        return bool(_feasible_slots(w, case["patient"], g["hard"]))
    # joint move: backtracking over per-appointment candidates
    keys = list(g["moves"])
    cands = [_feasible_slots(w, w.appointments[labels[k]]["patient_id"], g["moves"][k]["hard"], labels[k])
             for k in keys]
    for combo in itertools.product(*[c[:40] for c in cands]):
        if len(set(combo)) < len(combo):
            continue
        ww = w.clone()
        ok = True
        for k, (did, d, h) in zip(keys, combo):
            a = ww.appointments[labels[k]]
            if ww.structural_violations(a["patient_id"], did, d, h, ignore_appt=labels[k]):
                ok = False
                break
            a.update(doctor_id=did, date=d, hour=h)
        if ok:
            return True
    return False
