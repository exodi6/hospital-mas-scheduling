"""LLM conditions: a single tool-using agent and a four-agent pipeline.

Both use the same model(s), the same deterministic tools (hms/tools.py), the same
token budget per case and the same number of review rounds (T_MAX). The single
agent reviews its own work (self-check turn); the multi-agent system hands the work
to a separate Reviewer agent. So the manipulated factor is the division of work
across specialised agents, not access to an LLM, tools or a checker.
"""
from __future__ import annotations

import json
import re

from .llm import LLM, Budget, Meter
from .tools import ALL_TOOLS, ToolBox, dumps, schemas
from .world import DATES, TODAY, WEEKDAY

T_MAX = 2              # review/repair rounds after the first attempt
MAX_STEPS_SA = 16      # LLM turns for the single agent's main attempt
MAX_STEPS_AGENT = 8    # LLM turns per agent invocation in the multi-agent system
TOKEN_BUDGET = 60000   # input+output tokens per case, all conditions
MUTATING = {"book_appointment", "reschedule_appointment", "cancel_appointment", "decline_request"}

CONTEXT = (
    f"Hospital context: today is {WEEKDAY.get(TODAY.isoformat(), 'Sunday')} {TODAY.isoformat()} (Sunday). "
    f"The hospital is closed on Sundays. Bookable days are Monday {DATES[0]} to Saturday {DATES[-1]}: "
    + ", ".join(f"{WEEKDAY[d]} {d}" for d in DATES)
    + ". Appointments are 60 minutes; slots start on the hour from 09:00 to 16:00. Morning = slot starting "
    "09:00-11:00, afternoon = 12:00-16:00. Use only doctor ids, dates and appointment ids returned by the tools."
)

RULES = (
    "Rules: (1) A request's hard constraints (specialty, required or excluded doctor, allowed days, allowed times) "
    "must never be violated; soft preferences ('I'd prefer', 'if possible') should be met when possible. "
    "(2) Map symptoms or lay terms to the right specialty using list_doctors. (3) If no slot satisfies the hard "
    "constraints, or the service/day is not offered, call decline_request and do not book anything. (4) Change only "
    "the appointments the request is about. (5) For a doctor who becomes unavailable, move each affected "
    "appointment (reschedule_appointment) instead of cancelling it."
)


def _extract_json(text):
    if not text:
        return None
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    s = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
    try:
        return json.loads(s)
    except Exception:
        return None


class Run:
    """State of one case run: tools, meter and trace."""

    def __init__(self, world, seed):
        self.tb = ToolBox(world)
        self.meter = Meter(TOKEN_BUDGET)
        self.seed = seed
        self.trace = []
        self.replans = 0
        self.rejections = 0
        self.verdicts = []   # one entry per self-check / review round
        self.terminated = "normal"

    def agent(self, llm: LLM, role, system, user, tool_names, max_steps, history=None):
        """ReAct-style loop: think -> call tools -> observe, until a final text answer."""
        self.meter.role = role
        msgs = history if history is not None else [{"role": "system", "content": system}]
        msgs.append({"role": "user", "content": user})
        tools = schemas(tool_names) if tool_names else None
        self.trace.append({"agent": role, "type": "input", "content": user[:4000]})
        for _ in range(max_steps):
            msg = llm.chat(msgs, tools=tools, seed=self.seed, meter=self.meter)
            msgs.append(msg)
            if msg.get("content"):
                self.trace.append({"agent": role, "type": "message", "content": msg["content"][:3000]})
            calls = msg.get("tool_calls") or []
            if not calls:
                return msg.get("content", ""), msgs
            for tc in calls:
                name = tc["function"]["name"]
                try:
                    args = json.loads(tc["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = None
                if name not in tool_names:
                    out = {"error": f"tool {name} is not available to the {role}"}
                    self.tb.calls.append({"tool": name, "args": args, "ok": False})
                elif args is None:
                    out = {"error": "arguments were not valid JSON"}
                    self.tb.calls.append({"tool": name, "args": None, "ok": False})
                else:
                    out = self.tb.call(name, args)
                self.trace.append({"agent": role, "type": "tool", "tool": name, "args": args,
                                   "result": dumps(out)[:1500]})
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": dumps(out)})
        self.terminated = f"step limit ({role})"
        return "", msgs

    def mutations(self):
        return sum(1 for c in self.tb.calls if c["tool"] in MUTATING and c["ok"])


# =========================================================== single agent
SA_SYSTEM = (
    "You are a hospital appointment scheduling agent. You alone handle the whole request: understand the "
    "free-text request, find the right doctors, search for slots, book/move/cancel appointments, and check "
    "your own work. Always use the tools; never invent slots. " + CONTEXT + " " + RULES +
    " When you are done, reply with a short summary of what you did."
)
SA_SELFCHECK = (
    "SELF-CHECK. Re-read the original request carefully. Inspect the current appointments with the tools and "
    "verify every hard constraint (specialty, doctor, day, time), that every affected appointment was handled, "
    "that nothing unrelated was changed, and that declining was correct if you declined. If everything is "
    "correct reply exactly 'APPROVED'. Otherwise fix the problems with the tools and then summarise the fix."
)


def run_single(run: Run, request: str, llm: LLM):
    try:
        _, hist = run.agent(llm, "single", SA_SYSTEM, f"Request:\n{request}", ALL_TOOLS, MAX_STEPS_SA)
        for _ in range(T_MAX):
            before = run.mutations()
            ans, hist = run.agent(llm, "single", None, SA_SELFCHECK, ALL_TOOLS, MAX_STEPS_AGENT, history=hist)
            approved = (ans or "").strip().strip("'\"*.").upper() == "APPROVED"
            # verdict by behaviour: a round that changes nothing signs the answer off
            run.verdicts.append("approve" if run.mutations() == before else "reject")
            if run.mutations() == before and approved:
                break
            run.rejections += 1
            if run.mutations() > before:
                run.replans += 1
            else:
                break   # not approved but nothing changed: stop (avoid an idle loop)
    except Budget:
        run.terminated = "token budget"


# =========================================================== multi-agent
MATCH_SYSTEM = (
    "You are the Patient Matching Agent in a hospital scheduling team. Read the free-text request and turn it "
    "into a precise structured specification. Look up doctors and existing appointments with your tools. "
    + CONTEXT + " " + RULES + "\nReturn ONLY a JSON object with keys: "
    '"intent" (one of "book","reschedule","cancel","rebook_unavailable_doctor","decline"), '
    '"patient_id" (or null), "specialty", "candidate_doctor_ids" (list), "excluded_doctor_ids" (list), '
    '"allowed_dates" (list of YYYY-MM-DD), "allowed_start_times" (list of HH:MM), '
    '"preferences" ({"doctor_id","date","time_of_day"} or nulls), "affected_appointments" (list of '
    '{"appointment_id","patient_id","original":"doctor date time"} for reschedule/cancel/rebook), '
    '"notes" (short), "decline_reason" (if intent is decline).'
)
SLOT_SYSTEM = (
    "You are the Time-Slot Agent in a hospital scheduling team. Given a specification (and possibly reviewer "
    "feedback), use search_slots to find FREE slots that satisfy every hard constraint. " + CONTEXT +
    "\nReturn ONLY a JSON object: {\"tasks\": [{\"for\": \"new\" or an appointment_id, \"patient_id\": ..., "
    "\"candidates\": [{\"doctor_id\",\"date\",\"start_time\"}, ... best first, up to 5]}], \"notes\": \"...\"}. "
    "If no slot satisfies the hard constraints for a task, return an empty candidate list for it."
)
SCHED_SYSTEM = (
    "You are the Scheduling Agent in a hospital scheduling team. You receive a specification and candidate "
    "slots from your teammates. Choose the best candidate for each task (hard constraints first, then "
    "preferences) and execute it with the tools: book_appointment for new requests, reschedule_appointment to "
    "move existing ones, cancel_appointment for cancellations, decline_request when nothing valid exists. Use "
    "check_assignment when unsure. " + CONTEXT + " Change only what the specification asks for. "
    "Finish with a one-paragraph summary of the actions taken."
)
REVIEW_SYSTEM = (
    "You are the Reviewer Agent in a hospital scheduling team. You did not do the work. Compare what was done "
    "with the ORIGINAL request, inspect the real appointments with your tools, and check: right specialty and "
    "doctor, allowed day and time, every affected appointment handled, nothing unrelated changed, and that a "
    "decline was justified. " + CONTEXT + " " + RULES +
    '\nReturn ONLY JSON: {"verdict": "approve" or "reject", "problems": ["..."], "fix_instructions": "..."}.'
)
NOMATCH_EXTRA = ("There is no matching agent in this team: read the original request yourself, identify the "
                 "patient, specialty, doctors, affected appointments and constraints. ")


def run_multi(run: Run, request: str, llms: dict, variant="full"):
    """llms: role -> LLM. variant: full | no_reviewer | no_matching."""
    try:
        if variant == "no_matching":
            spec_txt = f"Original request (no structured specification available):\n{request}"
            slot_tools = ["search_slots", "list_doctors", "get_patient_appointments", "get_doctor_appointments"]
            slot_sys = SLOT_SYSTEM.replace("Given a specification", NOMATCH_EXTRA + "Given the request")
        else:
            spec_raw, _ = run.agent(llms["matching"], "matching", MATCH_SYSTEM, f"Request:\n{request}",
                                    ["list_doctors", "get_patient_appointments", "get_doctor_appointments"],
                                    MAX_STEPS_AGENT)
            spec = _extract_json(spec_raw)
            spec_txt = "Specification from the Patient Matching Agent:\n" + (dumps(spec) if spec else spec_raw)
            slot_tools = ["search_slots"]
            slot_sys = SLOT_SYSTEM
        feedback = ""
        for rnd in range(T_MAX + 1):
            fb = f"\nReviewer feedback from the previous round:\n{feedback}" if feedback else ""
            cand_raw, _ = run.agent(llms["timeslot"], "timeslot", slot_sys, spec_txt + fb, slot_tools, MAX_STEPS_AGENT)
            cands = _extract_json(cand_raw)
            sched_in = (spec_txt + "\n\nCandidate slots from the Time-Slot Agent:\n" + (dumps(cands) if cands else cand_raw)
                        + fb)
            if rnd > 0:
                sched_in += ("\n\nCurrent state: actions from earlier rounds are already applied; inspect with "
                             "check_assignment and move/cancel your own earlier bookings if they are wrong.")
            sched_tools = ["book_appointment", "reschedule_appointment", "cancel_appointment", "check_assignment",
                           "decline_request"]
            if variant == "no_matching":
                sched_tools += ["get_patient_appointments", "get_doctor_appointments"]
            run.agent(llms["scheduling"], "scheduling", SCHED_SYSTEM, sched_in, sched_tools, MAX_STEPS_AGENT)
            if variant == "no_reviewer":
                break
            done = [t for t in run.trace if t["type"] == "tool" and t["tool"] in MUTATING]
            rev_in = (f"ORIGINAL REQUEST:\n{request}\n\nActions executed so far:\n"
                      + "\n".join(f"- {t['tool']}({dumps(t['args'])}) -> {t['result'][:300]}" for t in done)
                      or "(none)")
            rev_raw, _ = run.agent(llms["reviewer"], "reviewer", REVIEW_SYSTEM, rev_in,
                                   ["get_patient_appointments", "get_doctor_appointments", "check_assignment",
                                    "list_doctors"], MAX_STEPS_AGENT)
            rev = _extract_json(rev_raw) or {}
            run.verdicts.append("approve" if str(rev.get("verdict", "approve")).lower().startswith("approve")
                                else "reject")
            if str(rev.get("verdict", "approve")).lower().startswith("approve"):
                break
            run.rejections += 1
            if rnd == T_MAX:
                run.terminated = "review limit"
                break
            run.replans += 1
            feedback = dumps({"problems": rev.get("problems"), "fix_instructions": rev.get("fix_instructions")})
    except Budget:
        run.terminated = "token budget"
