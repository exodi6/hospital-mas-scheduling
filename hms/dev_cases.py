"""Three development requests used to write and debug the prompts.

They are disjoint from the golden set (different patients, wording and constraints)
and are never reported as results.
"""
from .cases import ANY, MORNING, AFTERNOON, MON, WED, SAT, book

DEV_CASES = [
    dict(id="DEV1", tier="dev", patient="P8001",
         text="P8001: I need to see a general practitioner on Monday morning.",
         setup=[("free", "D06", MON, 9)],
         goal=book(dict(specialty="General Medicine", dates={MON}, hours=MORNING))),
    dict(id="DEV2", tier="dev", patient="P8002",
         text="Patient P8002. My knee hurts after a fall; Saturday afternoon would be best, but any Saturday time works.",
         setup=[("free", "D15", SAT, 13)],
         goal=book(dict(specialty="Orthopedics", dates={SAT}, hours=ANY), dict(pref_time="afternoon"))),
    dict(id="DEV3", tier="dev", patient=None,
         text="Staff notice: Dr. Reem Saad (pediatrics) is off on Wednesday afternoon. Move her Wednesday afternoon "
              "patients to Wednesday morning with any pediatrician.",
         setup=[("appt", "a1", "P8003", "D14", WED, 14), ("unavail", "D14", WED, [12, 13, 14, 15, 16]),
                ("free", "D04", WED, 10)],
         goal={"type": "move", "moves": {"a1": dict(hard=dict(specialty="Pediatrics", dates={WED}, hours=MORNING),
                                                   soft={})}}),
]
DEV_BY_ID = {c["id"]: c for c in DEV_CASES}
