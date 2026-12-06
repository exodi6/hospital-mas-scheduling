"""Non-agentic baseline: keyword/regex request parser + exact CP-SAT optimiser (OR-Tools).

No LLM. The parser turns the free text into hard constraints and soft preferences
with hand-written rules; the optimiser then picks the assignment that maximises the
M4 preference score subject to all hard and structural constraints (jointly for
multi-appointment events). This is the established non-LLM approach to scheduling
(rule-based intake + constraint solver), i.e. the strongest non-agentic method we
could justify, not the greedy M4 rules.
"""
from __future__ import annotations

import re

from ortools.sat.python import cp_model

from .tools import TIME_WINDOWS, ToolBox, m4_score
from .world import DATES, HOURS, WEEKDAY

DAY_IDX = {WEEKDAY[d].lower(): d for d in DATES}
SPEC_WORDS = [
    (r"cardiolog|cardiac|\bheart\b|palpitation|chest", "Cardiology"),
    (r"dermatolog|\bskin\b|rash", "Dermatology"),
    (r"neurolog|headache|migraine", "Neurology"),
    (r"pediatric|paediatric|\bmy (son|daughter|child|baby)\b", "Pediatrics"),
    (r"orthop|\bbone|\bknee|\bback pain", "Orthopedics"),
    (r"general medicine|general practi|\bgp\b|family doctor", "General Medicine"),
    (r"internal medicine|internist", "Internal Medicine"),
    (r"\bent\b|\bear\b|\bnose\b|\bthroat\b", "ENT"),
    (r"ophthalm|\beye\b|vision", "Ophthalmology"),
    (r"pregnan|gyn|obstetric|prenatal", "Obstetrics and Gynecology"),
]
UNOFFERED = r"dentist|dental|tooth|teeth|psychiatr|dermatopath|veterinar"


def _specialty(text):
    t = text.lower()
    for pat, sp in SPEC_WORDS:
        if re.search(pat, t):
            return sp
    return None


def _doctor_mentions(text, w):
    out = []
    for did, doc in w.doctors.items():
        name = doc["name"].replace("Dr. ", "")
        for m in re.finditer(re.escape(name), text):
            out.append((did, m.start()))
    return out


def parse(text, w):
    t = text.lower()
    p = {"patient": (re.findall(r"\bP\d{4}\b", text) or [None])[0], "specialty": _specialty(text),
         "doctors": None, "not_doctors": set(), "dates": set(DATES), "hours": set(HOURS),
         "pref_doctor": None, "pref_date": None, "pref_time": None, "decline": None}
    if re.search(UNOFFERED, t):
        p["decline"] = "service not offered"
    if re.search(r"\bsunday\b", t) and not re.search(r"monday|tuesday|wednesday|thursday|friday|saturday", t):
        p["decline"] = "closed on Sunday"
    # intent
    if re.search(r"called in sick|is unavailable|only works", t):
        p["intent"] = "staff"
    elif re.search(r"\bcancel\b", t):
        p["intent"] = "cancel"
    elif re.search(r"\bmove\b|can't make|cannot make|reschedul", t):
        p["intent"] = "reschedule"
    else:
        p["intent"] = "book"
    # doctors
    for did, pos in _doctor_mentions(text, w):
        before = t[max(0, pos - 40):pos]
        if re.search(r"not with|different doctor|other than", before) or re.search(r"different doctor", t[pos:pos + 60]):
            p["not_doctors"].add(did)
        elif re.search(r"prefer|if (he|she)'?s? (is )?not available|otherwise", t):
            p["pref_doctor"] = did
        else:
            p["doctors"] = {did}
        if not p["specialty"]:
            p["specialty"] = w.doctors[did]["specialty"]
    # days
    days_named = [(d, m.start()) for name, d in DAY_IDX.items() for m in re.finditer(rf"\b{name}\b", t)]
    excl = set()
    for d, pos in days_named:
        if re.search(r"(except|not on|busy on|busy|can't make|cannot make|from)\b[^.]{0,25}$", t[max(0, pos - 30):pos]):
            excl.add(d)
    if "day after tomorrow" in t:
        p["dates"] = {DATES[1]}
    elif re.search(r"\btomorrow\b", t):
        p["dates"] = {DATES[0]}
    elif "end of the week" in t:
        p["dates"] = {DATES[4], DATES[5]}
    m = re.search(r"(\w+day) or later", t)
    if m and m.group(1) in DAY_IDX:
        p["dates"] = {d for d in DATES if d >= DAY_IDX[m.group(1)]}
    elif days_named:
        incl = {d for d, _ in days_named} - excl
        pref_days = {d for d, pos in days_named if re.search(r"prefer\b[^.]{0,15}$", t[max(0, pos - 25):pos])}
        if pref_days:
            p["pref_date"] = sorted(pref_days)[0]
            incl -= pref_days
        if incl and "day after tomorrow" not in t:
            p["dates"] = incl
    p["dates"] -= excl
    # times
    if re.search(r"can't do mornings|cannot do mornings|work mornings|in the afternoon|afternoons?\b", t):
        p["hours"] = set(TIME_WINDOWS["afternoon"])
        p["pref_time"] = "afternoon"
    if re.search(r"\bmornings?\b|before noon", t) and not re.search(r"can't do mornings|work mornings", t):
        p["hours"] = set(TIME_WINDOWS["morning"])
        p["pref_time"] = "morning"
    m = re.search(r"after (\d{1,2}) ?pm", t)
    if m:
        p["hours"] = {h for h in HOURS if h >= int(m.group(1)) % 12 + 12}
    m = re.search(r"(\d{1,2}) ?pm or later", t)
    if m:
        p["hours"] = {h for h in HOURS if h >= int(m.group(1)) % 12 + 12}
    m = re.search(r"between (\d{1,2}) and (\d{1,2})", t)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        p["hours"] = {h for h in HOURS if a <= h < b}
    m = re.search(r"at (\d{1,2}) ?am if possible|as early", t)
    if m:
        p["pref_time"] = "morning"
        if "otherwise any time" in t or "as early" in t:
            p["hours"] = set(HOURS)
    return p


def _solve(w, tasks):
    """tasks: list of dict(patient, ignore, hard(dict), soft(dict)). Returns list of slots or None per task."""
    model = cp_model.CpModel()
    x, slot_users, dd_new = {}, {}, {}
    for i, tk in enumerate(tasks):
        for did, doc in w.doctors.items():
            hd = tk["hard"]
            if hd.get("specialty") and doc["specialty"] != hd["specialty"]:
                continue
            if hd.get("doctors") and did not in hd["doctors"]:
                continue
            if did in hd.get("not_doctors", set()):
                continue
            for d in hd["dates"]:
                if (did, d) in hd.get("forbid", set()):
                    continue
                for h in hd["hours"]:
                    if w.structural_violations(tk["patient"], did, d, h, ignore_appt=tk.get("ignore")):
                        continue
                    v = model.NewBoolVar(f"x{i}_{did}_{d}_{h}")
                    x[(i, did, d, h)] = v
                    slot_users.setdefault((did, d, h), []).append(v)
                    dd_new.setdefault((did, d), []).append((v, tk.get("ignore")))
    served = []
    for i in range(len(tasks)):
        vs = [v for k, v in x.items() if k[0] == i]
        s = model.NewBoolVar(f"served{i}")
        model.Add(sum(vs) == s) if vs else model.Add(s == 0)
        served.append(s)
    for vs in slot_users.values():
        model.Add(sum(vs) <= 1)
    for (did, d), lst in dd_new.items():
        base = w.daily_count(did, d) - sum(1 for tk in tasks if tk.get("ignore") and
                                          w.appointments[tk["ignore"]]["doctor_id"] == did and
                                          w.appointments[tk["ignore"]]["date"] == d)
        model.Add(base + sum(v for v, _ in lst) <= w.doctors[did]["max_daily"])
    obj = [1000 * s for s in served]
    for (i, did, d, h), v in x.items():
        sf = tasks[i]["soft"]
        obj.append(m4_score(did, d, h, sf.get("pref_doctor"), sf.get("pref_date"), sf.get("pref_time")) * v)
    model.Maximize(sum(obj))
    solver = cp_model.CpSolver()
    solver.parameters.random_seed = 0
    solver.parameters.num_workers = 1
    solver.Solve(model)
    out = [None] * len(tasks)
    for (i, did, d, h), v in x.items():
        if solver.Value(v):
            out[i] = (did, d, h)
    return out


def run_nonagentic(run, request):
    """run: hms.agents.Run (only its ToolBox and trace are used; no LLM)."""
    tb: ToolBox = run.tb
    w = tb.w
    p = parse(request, w)
    run.trace.append({"agent": "parser", "type": "message", "content": str({k: (sorted(v) if isinstance(v, set) else v)
                                                                            for k, v in p.items()})})
    if p["decline"]:
        tb.call("decline_request", {"reason": p["decline"]})
        return
    hard = {"specialty": p["specialty"], "doctors": p["doctors"], "not_doctors": p["not_doctors"],
            "dates": p["dates"], "hours": p["hours"]}
    soft = {"pref_doctor": p["pref_doctor"], "pref_date": p["pref_date"], "pref_time": p["pref_time"]}
    if p["intent"] == "book":
        if not p["specialty"]:
            tb.call("decline_request", {"reason": "could not identify specialty"})
            return
        sol = _solve(w, [dict(patient=p["patient"], hard=hard, soft=soft)])[0]
        if sol is None:
            tb.call("decline_request", {"reason": "no slot satisfies the constraints"})
        else:
            tb.call("book_appointment", {"patient_id": p["patient"], "doctor_id": sol[0], "date": sol[1],
                                         "start_time": f"{sol[2]:02d}:00"})
        return
    if p["intent"] in ("cancel", "reschedule"):
        appts = tb.get_patient_appointments(p["patient"])["appointments"]
        mine = [a for a in appts if not p["specialty"] or a["specialty"] == p["specialty"]]
        if not mine:
            tb.call("decline_request", {"reason": "appointment not found"})
            return
        if p["intent"] == "cancel":
            for a in mine:
                tb.call("cancel_appointment", {"appointment_id": a["appointment_id"]})
            return
        tasks = []
        for a in mine:
            orig_h = int(a["start_time"][:2])
            dates = p["dates"] - {a["date"]} if p["dates"] != set(DATES) else set(DATES) - {a["date"]}
            tasks.append(dict(patient=p["patient"], ignore=a["appointment_id"],
                              hard=dict(hard, dates=dates, doctors=None),
                              soft={"pref_doctor": a["doctor_id"] if re.search(r"same doctor", request.lower())
                                    else p["pref_doctor"], "pref_date": None,
                                    "pref_time": p["pref_time"] or ("morning" if orig_h < 12 else "afternoon")}))
    else:  # staff notice: doctor unavailable / shift change
        if not p["doctors"] and not p["pref_doctor"]:
            tb.call("decline_request", {"reason": "doctor not identified"})
            return
        did = (p["doctors"] or {p["pref_doctor"]}).pop()
        affected = [a for a in tb.get_doctor_appointments(did)["appointments"] if a.get("warning")]
        tl = request.lower()
        other_only = bool(re.search(r"with another|other (ent|orthopedic|neurolog)", tl)) and "or with him" not in tl
        same_day = "same day" in tl
        tasks = []
        for a in affected:
            dates = {a["date"]} if same_day else (p["dates"] if p["dates"] != set(DATES) or not days_mentioned(tl)
                                                  else set(DATES))
            hrs = set(TIME_WINDOWS["morning"]) if "morning slots only" in tl else set(HOURS)
            tasks.append(dict(patient=a["patient_id"], ignore=a["appointment_id"],
                              hard=dict(specialty=w.doctors[did]["specialty"], doctors=None,
                                        not_doctors={did} if other_only else set(), dates=dates, hours=hrs,
                                        forbid={(did, a["date"])} if not same_day else set()),
                              soft={"pref_doctor": did, "pref_date": a["date"],
                                    "pref_time": "morning" if int(a["start_time"][:2]) < 12 else "afternoon"}))
    sols = _solve(w, tasks)
    for tk, sol in zip(tasks, sols):
        if sol is None:
            tb.call("decline_request", {"reason": f"no valid slot for {tk['ignore']}"})
        else:
            tb.call("reschedule_appointment", {"appointment_id": tk["ignore"], "doctor_id": sol[0], "date": sol[1],
                                               "start_time": f"{sol[2]:02d}:00"})


def days_mentioned(t):
    return any(re.search(rf"\b{n}\b", t) for n in DAY_IDX)
