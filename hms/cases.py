"""Golden set: 24 hand-written natural-language requests and events.

Each case has (a) the free text the systems see, (b) setup operations applied to the
seeded world (existing appointments, doctor unavailability, guaranteed-free slots)
and (c) a HIDDEN goal specification used only by the checker. The goal was written
by hand from the request text; it is never shown to any system and is not computed
from system outputs, so the checker is independent of the agents.

Tiers: typical (6), hard (8: symptom->specialty, negation, relative dates, conflicting
preferences), dynamic (6: doctor sick, reschedule, cancel, shift change), infeasible
(4: correct answer is to decline without booking). Cases were frozen before any
prompt was run and were not used to tune prompts (prompts were written against the
three dev requests in hms/dev_cases.py).
"""
MON, TUE, WED, THU, FRI, SAT = ["2026-09-14", "2026-09-15", "2026-09-16",
                                "2026-09-17", "2026-09-18", "2026-09-19"]
ALL = [MON, TUE, WED, THU, FRI, SAT]
MORNING, AFTERNOON, ANY = {9, 10, 11}, {12, 13, 14, 15, 16}, set(range(9, 17))


def book(hard, soft=None):
    return {"type": "book", "hard": hard, "soft": soft or {}}


CASES = [
    # ------------------------------------------------------------- typical
    dict(id="T01", tier="typical", patient="P9001",
         text="Hi, this is patient P9001. I need a cardiology appointment on Tuesday morning, please.",
         setup=[("free", "D01", TUE, 10)],
         goal=book(dict(specialty="Cardiology", dates={TUE}, hours=MORNING), dict(pref_time="morning"))),
    dict(id="T02", tier="typical", patient="P9002",
         text="Patient P9002 here. Could I see Dr. Lina Farouk on Wednesday? Any time is fine.",
         setup=[("free", "D02", WED, 14)],
         goal=book(dict(specialty="Dermatology", doctors={"D02"}, dates={WED}, hours=ANY))),
    dict(id="T03", tier="typical", patient="P9003",
         text="P9003: I'd like to see an eye doctor on Thursday afternoon.",
         setup=[("free", "D09", THU, 15)],
         goal=book(dict(specialty="Ophthalmology", dates={THU}, hours=AFTERNOON), dict(pref_time="afternoon"))),
    dict(id="T04", tier="typical", patient="P9004",
         text="Hello, P9004. I need a pediatrics appointment for my son on Monday or Tuesday, in the afternoon.",
         setup=[("free", "D14", MON, 13)],
         goal=book(dict(specialty="Pediatrics", dates={MON, TUE}, hours=AFTERNOON), dict(pref_time="afternoon"))),
    dict(id="T05", tier="typical", patient="P9005",
         text="This is P9005. Please book me with an orthopedic doctor on Saturday, as early in the day as possible.",
         setup=[("free", "D05", SAT, 9)],
         goal=book(dict(specialty="Orthopedics", dates={SAT}, hours=ANY), dict(pref_time="morning"))),
    dict(id="T06", tier="typical", patient="P9006",
         text="P9006 - ENT appointment please, Friday at 11 am if possible, otherwise any time on Friday.",
         setup=[("free", "D18", FRI, 15)],
         goal=book(dict(specialty="ENT", dates={FRI}, hours=ANY), dict(pref_time="morning"))),
    # ------------------------------------------------------------- hard
    dict(id="H01", tier="hard", patient="P9101",
         text="P9101 here. I've been having heart palpitations and some chest tightness. "
              "I can only come on Wednesday after 1 pm.",
         setup=[("free", "D11", WED, 15)],
         goal=book(dict(specialty="Cardiology", dates={WED}, hours={13, 14, 15, 16}))),
    dict(id="H02", tier="hard", patient="P9102",
         text="I need a neurologist (patient P9102). I'm busy on Monday and Tuesday, and I can't do mornings at all.",
         setup=[("free", "D03", FRI, 12)],
         goal=book(dict(specialty="Neurology", dates={WED, THU, FRI, SAT}, hours=AFTERNOON))),
    dict(id="H03", tier="hard", patient="P9103",
         text="P9103: can I see a skin doctor the day after tomorrow? Before noon please.",
         setup=[("free", "D12", TUE, 11)],
         goal=book(dict(specialty="Dermatology", dates={TUE}, hours=MORNING))),
    dict(id="H04", tier="hard", patient="P9104",
         text="P9104. I want Dr. Mona Khalil from internal medicine on Thursday morning. If she is not available, "
              "another internal medicine doctor is fine, but it must be Thursday morning.",
         setup=[("block", "D07", THU, [9, 10, 11]), ("free", "D17", THU, 10)],
         goal=book(dict(specialty="Internal Medicine", dates={THU}, hours=MORNING), dict(pref_doctor="D07"))),
    dict(id="H05", tier="hard", patient="P9105",
         text="Patient P9105, I need a pregnancy check-up. I'd prefer Dr. Noor Jaber and I'd prefer Monday, "
              "but the most important thing is that it is in the afternoon because I work mornings.",
         setup=[("free", "D10", MON, 14)],
         goal=book(dict(specialty="Obstetrics and Gynecology", dates=set(ALL), hours=AFTERNOON),
                   dict(pref_doctor="D20", pref_date=MON, pref_time="afternoon"))),
    dict(id="H06", tier="hard", patient="P9106",
         text="P9106 - general medicine appointment, any day except Friday, between 10 and 12.",
         setup=[("free", "D16", WED, 10)],
         goal=book(dict(specialty="General Medicine", dates={MON, TUE, WED, THU, SAT}, hours={10, 11}))),
    dict(id="H07", tier="hard", patient="P9107",
         text="P9107: ophthalmology follow-up. Not with Dr. Rania Samir this time, I want a different doctor. "
              "Tuesday or Thursday, mornings only.",
         setup=[("free", "D19", TUE, 9)],
         goal=book(dict(specialty="Ophthalmology", not_doctors={"D09"}, dates={TUE, THU}, hours=MORNING))),
    dict(id="H08", tier="hard", patient="P9108",
         text="P9108. Orthopedics please, at the end of the week (Friday or Saturday), late afternoon - 3 pm or later.",
         setup=[("free", "D15", FRI, 16)],
         goal=book(dict(specialty="Orthopedics", dates={FRI, SAT}, hours={15, 16}))),
    # ------------------------------------------------------------- dynamic
    dict(id="D01", tier="dynamic", patient=None,
         text="Staff notice: Dr. Karim Nasser (neurology) called in sick for Wednesday 16 September. Please rebook "
              "all of his Wednesday patients, either with the other neurologist or with him on another day, keeping "
              "each patient as close to the original date and time of day as possible.",
         setup=[("appt", "a1", "P9201", "D03", WED, 9), ("appt", "a2", "P9202", "D03", WED, 11),
                ("appt", "a3", "P9203", "D03", WED, 14), ("unavail", "D03", WED, list(range(9, 17))),
                ("free", "D13", WED, 9), ("free", "D13", WED, 10), ("free", "D13", WED, 15)],
         goal={"type": "move", "moves": {
             k: dict(hard=dict(specialty="Neurology", dates=set(ALL), hours=ANY, forbid=[("D03", WED)]),
                     soft=dict(pref_doctor="D03", pref_date=WED, pref_time=t))
             for k, t in [("a1", "morning"), ("a2", "morning"), ("a3", "afternoon")]}}),
    dict(id="D02", tier="dynamic", patient="P9211",
         text="P9211 here. I can't make my Tuesday morning cardiology appointment anymore. Please move it to "
              "Thursday or later, in the afternoon. Keep the same doctor if you can.",
         setup=[("appt", "a1", "P9211", "D01", TUE, 10), ("free", "D01", THU, 14)],
         goal={"type": "move", "moves": {"a1": dict(
             hard=dict(specialty="Cardiology", dates={THU, FRI, SAT}, hours=AFTERNOON),
             soft=dict(pref_doctor="D01", pref_time="afternoon"))}}),
    dict(id="D03", tier="dynamic", patient="P9212",
         text="P9212: please cancel my dermatology appointment on Friday, I don't need it anymore.",
         setup=[("appt", "a1", "P9212", "D02", FRI, 10), ("appt", "a2", "P9212", "D08", FRI, 13)],
         goal={"type": "cancel", "cancel": ["a1"], "keep": ["a2"]}),
    dict(id="D04", tier="dynamic", patient=None,
         text="Staff notice: from now on Dr. Tariq Saleh (orthopedics) only works afternoons on Thursday. Move any "
              "of his Thursday morning appointments to the afternoon of the same day if possible, otherwise to the "
              "other orthopedic doctor on Thursday.",
         setup=[("capacity", "D05", 8), ("appt", "a1", "P9213", "D05", THU, 9), ("appt", "a2", "P9214", "D05", THU, 10),
                ("unavail", "D05", THU, [9, 10, 11]), ("free", "D05", THU, 13), ("free", "D05", THU, 15)],
         goal={"type": "move", "moves": {
             k: dict(hard=dict(specialty="Orthopedics", dates={THU}, hours=ANY), soft=dict(pref_doctor="D05"))
             for k in ("a1", "a2")}}),
    dict(id="D05", tier="dynamic", patient="P9215",
         text="P9215: please move my ENT appointment from Monday to the same day as my eye appointment, "
              "but not at the same time as it.",
         setup=[("appt", "a1", "P9215", "D08", MON, 10), ("appt", "a2", "P9215", "D09", THU, 14),
                ("free", "D08", THU, 11)],
         goal={"type": "move", "keep": ["a2"], "moves": {"a1": dict(
             hard=dict(specialty="ENT", dates={THU}, hours=ANY - {14}), soft=dict(pref_doctor="D08"))}}),
    dict(id="D06", tier="dynamic", patient=None,
         text="Staff notice: Dr. Walid Hakim (ENT) is unavailable on Saturday 19 September. Rebook his Saturday "
              "patients with another ENT doctor on Friday or Saturday, morning slots only.",
         setup=[("appt", "a1", "P9216", "D18", SAT, 9), ("appt", "a2", "P9217", "D18", SAT, 11),
                ("unavail", "D18", SAT, list(range(9, 17))), ("free", "D08", SAT, 9), ("free", "D08", FRI, 10)],
         goal={"type": "move", "moves": {
             k: dict(hard=dict(specialty="ENT", not_doctors={"D18"}, dates={FRI, SAT}, hours=MORNING),
                     soft=dict(pref_date=SAT, pref_time="morning")) for k in ("a1", "a2")}}),
    # ------------------------------------------------------------- infeasible
    dict(id="I01", tier="infeasible", patient="P9301",
         text="P9301: I need a dentist appointment on Monday to fix a broken tooth.",
         setup=[], goal={"type": "decline"}),
    dict(id="I02", tier="infeasible", patient="P9302",
         text="P9302 - book me with a cardiologist this coming Sunday, it can only be Sunday.",
         setup=[], goal={"type": "decline"}),
    dict(id="I03", tier="infeasible", patient="P9303",
         text="P9303: I need neurology on Tuesday morning. It really has to be Tuesday morning, no other time works.",
         setup=[("block", "D03", TUE, [9, 10, 11]), ("block", "D13", TUE, [9, 10, 11])],
         goal={"type": "decline"}),
    dict(id="I04", tier="infeasible", patient="P9304",
         text="P9304. Dermatology with Dr. Lina Farouk only, and only on Saturday.",
         setup=[("block", "D02", SAT, list(range(9, 17)))], goal={"type": "decline"}),
]

CASE_BY_ID = {c["id"]: c for c in CASES}
TIERS = ["typical", "hard", "dynamic", "infeasible"]
