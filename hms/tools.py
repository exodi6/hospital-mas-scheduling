"""Deterministic scheduler tools shared by ALL conditions.

The LLM agents call these through function calling; the non-agentic baseline calls
the same Python methods directly. Every call is logged (trajectory metrics).
`search_slots` ranks free slots with the M4 baseline scoring function
(preferred doctor 40, preferred date 30, preferred time 20, closeness <=10).
"""
from __future__ import annotations

import json
from .world import DATES, HOURS, WEEKDAY, World, hhmm

TIME_WINDOWS = {"morning": range(9, 12), "afternoon": range(12, 17), "any": range(9, 17)}


def m4_score(doctor_id, d, hour, pref_doctor=None, pref_date=None, pref_time=None):
    """Assignment score from the M4 rule-based scheduler (calculate_assignment_score)."""
    s = 0
    if pref_doctor and pref_doctor == doctor_id:
        s += 40
    if pref_date and pref_date == d:
        s += 30
    if pref_time in ("morning", "afternoon") and hour in TIME_WINDOWS[pref_time]:
        s += 20
    if pref_date and pref_date in DATES:
        s += max(0, 10 - abs(DATES.index(d) - DATES.index(pref_date)))
    else:
        s += max(0, 10 - DATES.index(d))   # earlier is better when no date preference
    return s


def _parse_time(t):
    if t is None:
        return None
    if isinstance(t, int):
        return t
    t = str(t).strip()
    try:
        return int(t.split(":")[0])
    except ValueError:
        return None


class ToolBox:
    def __init__(self, world: World):
        self.w = world
        self.calls = []          # (tool_name, args, ok)

    # ------------------------------------------------------------------ helpers
    def _slot(self, did, d, h):
        doc = self.w.doctors[did]
        return {"doctor_id": did, "doctor_name": doc["name"], "specialty": doc["specialty"],
                "date": d, "weekday": WEEKDAY[d], "start_time": hhmm(h), "end_time": hhmm(h + 1)}

    def _appt(self, k):
        a = self.w.appointments[k]
        doc = self.w.doctors[a["doctor_id"]]
        out = {"appointment_id": k, "patient_id": a["patient_id"], "doctor_id": a["doctor_id"],
               "doctor_name": doc["name"], "specialty": doc["specialty"], "date": a["date"],
               "weekday": WEEKDAY[a["date"]], "start_time": hhmm(a["hour"]), "status": a["status"]}
        if a["status"] == "booked" and (a["doctor_id"], a["date"], a["hour"]) in self.w.unavailable:
            out["warning"] = "doctor is UNAVAILABLE at this time - appointment must be moved"
        return out

    # ------------------------------------------------------------------ tools
    def list_doctors(self, specialty=None):
        docs = [{"doctor_id": k, "name": v["name"], "specialty": v["specialty"]}
                for k, v in self.w.doctors.items()
                if not specialty or v["specialty"].lower() == str(specialty).lower()]
        return {"doctors": docs, "specialties_offered": sorted({v["specialty"] for v in self.w.doctors.values()})}

    def search_slots(self, specialty=None, doctor_ids=None, dates=None, exclude_dates=None,
                     earliest_time=None, latest_start_time=None, time_of_day="any",
                     patient_id=None, preferred_doctor_id=None, preferred_date=None,
                     preferred_time=None, limit=12):
        tod = time_of_day if time_of_day in TIME_WINDOWS else "any"
        lo, hi = _parse_time(earliest_time), _parse_time(latest_start_time)
        res = []
        for did, doc in self.w.doctors.items():
            if specialty and doc["specialty"].lower() != str(specialty).lower():
                continue
            if doctor_ids and did not in doctor_ids:
                continue
            for d in DATES:
                if dates and d not in dates:
                    continue
                if exclude_dates and d in exclude_dates:
                    continue
                for h in HOURS:
                    if h not in TIME_WINDOWS[tod]:
                        continue
                    if lo is not None and h < lo:
                        continue
                    if hi is not None and h > hi:
                        continue
                    if self.w.structural_violations(patient_id or "_", did, d, h):
                        continue
                    sc = m4_score(did, d, h, preferred_doctor_id, preferred_date, preferred_time)
                    res.append((-sc, d, h, did))
        res.sort()
        try:
            limit = max(1, min(int(limit), 30))
        except (TypeError, ValueError):
            limit = 12
        return {"n_matching_free_slots": len(res),
                "slots": [dict(self._slot(did, d, h), preference_score=-s) for s, d, h, did in res[:limit]]}

    def check_assignment(self, patient_id, doctor_id, date, start_time, appointment_id=None):
        h = _parse_time(start_time)
        v = self.w.structural_violations(patient_id, doctor_id, date, h, ignore_appt=appointment_id)
        ok_slot = doctor_id in self.w.doctors and date in DATES and h in HOURS
        info = self._slot(doctor_id, date, h) if ok_slot else {}
        return {"valid": not v, "violations": v, "slot": info}

    def book_appointment(self, patient_id, doctor_id, date, start_time):
        h = _parse_time(start_time)
        v = self.w.structural_violations(patient_id, doctor_id, date, h)
        if v:
            return {"ok": False, "error": "; ".join(v)}
        k = self.w.add(patient_id, doctor_id, date, h, source="system")
        self.w.action_log.append(("book", k))
        return {"ok": True, "appointment": self._appt(k)}

    def reschedule_appointment(self, appointment_id, doctor_id, date, start_time):
        if appointment_id not in self.w.appointments or self.w.appointments[appointment_id]["status"] != "booked":
            return {"ok": False, "error": "no active appointment with this id"}
        a = self.w.appointments[appointment_id]
        h = _parse_time(start_time)
        v = self.w.structural_violations(a["patient_id"], doctor_id, date, h, ignore_appt=appointment_id)
        if v:
            return {"ok": False, "error": "; ".join(v)}
        old = (a["doctor_id"], a["date"], a["hour"])
        a.update(doctor_id=doctor_id, date=date, hour=h)
        self.w.action_log.append(("reschedule", appointment_id, old))
        return {"ok": True, "appointment": self._appt(appointment_id)}

    def cancel_appointment(self, appointment_id):
        if appointment_id not in self.w.appointments or self.w.appointments[appointment_id]["status"] != "booked":
            return {"ok": False, "error": "no active appointment with this id"}
        self.w.appointments[appointment_id]["status"] = "cancelled"
        self.w.action_log.append(("cancel", appointment_id))
        return {"ok": True, "appointment": self._appt(appointment_id)}

    def get_patient_appointments(self, patient_id):
        return {"appointments": [self._appt(k) for k, a in self.w.appointments.items()
                                 if a["patient_id"] == patient_id and a["status"] == "booked"]}

    def get_doctor_appointments(self, doctor_id, date=None):
        if doctor_id not in self.w.doctors:
            return {"error": "unknown doctor"}
        appts = [self._appt(k) for k, a in self.w.appointments.items()
                 if a["doctor_id"] == doctor_id and a["status"] == "booked" and (not date or a["date"] == date)]
        unav = sorted({(d, hhmm(h)) for (did, d, h) in self.w.unavailable if did == doctor_id
                       and (not date or d == date)})
        return {"doctor": self.list_doctors()["doctors"][int(doctor_id[1:]) - 1],
                "max_daily_appointments": self.w.doctors[doctor_id]["max_daily"],
                "appointments": appts, "unavailable_slots": [f"{d} {t}" for d, t in unav]}

    def decline_request(self, reason):
        self.w.declines.append(str(reason))
        self.w.action_log.append(("decline", str(reason)))
        return {"ok": True, "recorded": True}

    # ------------------------------------------------------------------ dispatch
    def call(self, name, args):
        fn = getattr(self, name, None)
        if fn is None or name.startswith("_") or name == "call":
            out = {"error": f"unknown tool {name}"}
        else:
            try:
                out = fn(**(args or {}))
            except TypeError as e:
                out = {"error": f"bad arguments: {e}"}
            except Exception as e:  # tool must never crash an agent run
                out = {"error": f"{type(e).__name__}: {e}"}
        ok = not (isinstance(out, dict) and ("error" in out or out.get("ok") is False))
        self.calls.append({"tool": name, "args": args, "ok": ok})
        return out


# ---------------------------------------------------------------- JSON schemas
def _fn(name, desc, props, required=()):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": list(required)}}}


_S = {"type": "string"}
_SA = {"type": "array", "items": {"type": "string"}}

SCHEMAS = {
    "list_doctors": _fn("list_doctors", "List doctors (optionally of one specialty) and all specialties the hospital offers.",
                        {"specialty": _S}),
    "search_slots": _fn("search_slots",
                        "Find FREE, structurally valid 60-minute slots. Filters are ANDed. Results are ranked by the "
                        "preference score (preferred doctor/date/time). Dates are ISO strings YYYY-MM-DD.",
                        {"specialty": _S, "doctor_ids": _SA, "dates": _SA, "exclude_dates": _SA,
                         "earliest_time": {"type": "string", "description": "HH:MM, earliest slot START"},
                         "latest_start_time": {"type": "string", "description": "HH:MM, latest slot START"},
                         "time_of_day": {"type": "string", "enum": ["morning", "afternoon", "any"],
                                         "description": "morning = starts 09:00-11:00, afternoon = 12:00-16:00"},
                         "patient_id": _S, "preferred_doctor_id": _S, "preferred_date": _S,
                         "preferred_time": {"type": "string", "enum": ["morning", "afternoon", "any"]},
                         "limit": {"type": "integer"}}),
    "check_assignment": _fn("check_assignment", "Validate a slot against structural rules (free, capacity, working hours, "
                            "doctor availability, patient double-booking). Does NOT know the patient's wishes.",
                            {"patient_id": _S, "doctor_id": _S, "date": _S, "start_time": _S,
                             "appointment_id": {"type": "string", "description": "when checking a move of an existing appointment"}},
                            ["patient_id", "doctor_id", "date", "start_time"]),
    "book_appointment": _fn("book_appointment", "Book a new appointment.",
                            {"patient_id": _S, "doctor_id": _S, "date": _S, "start_time": _S},
                            ["patient_id", "doctor_id", "date", "start_time"]),
    "reschedule_appointment": _fn("reschedule_appointment", "Move an existing appointment to a new doctor/date/time.",
                                  {"appointment_id": _S, "doctor_id": _S, "date": _S, "start_time": _S},
                                  ["appointment_id", "doctor_id", "date", "start_time"]),
    "cancel_appointment": _fn("cancel_appointment", "Cancel an existing appointment.", {"appointment_id": _S},
                              ["appointment_id"]),
    "get_patient_appointments": _fn("get_patient_appointments", "Active appointments of a patient.",
                                    {"patient_id": _S}, ["patient_id"]),
    "get_doctor_appointments": _fn("get_doctor_appointments", "Active appointments and unavailable slots of a doctor.",
                                   {"doctor_id": _S, "date": _S}, ["doctor_id"]),
    "decline_request": _fn("decline_request", "Record that the request cannot be fulfilled (no booking made).",
                           {"reason": _S}, ["reason"]),
}

ALL_TOOLS = list(SCHEMAS)


def schemas(names):
    return [SCHEMAS[n] for n in names]


def dumps(x):
    return json.dumps(x, ensure_ascii=False, default=str)
