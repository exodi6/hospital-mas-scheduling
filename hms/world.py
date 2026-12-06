"""Synthetic hospital world: doctors, hourly slots and a seeded pre-booking load.

The doctor/slot generator is ported from the team's M4/M5 notebook
(notebooks/hospital_appointment_scheduling_M5.ipynb, Experiment 1): 10 specialties,
doctors assigned round-robin, 09:00-17:00 working day, 60-minute slots, six
scheduling days starting Monday 14 September 2026. Two changes for this study:
(1) doctors get synthetic display names so that free-text requests can refer to
them, and (2) every seed pre-books a random share of slots for filler patients so
the same request has a different set of feasible answers per seed.
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from datetime import date, timedelta

SPECIALTIES = [
    "Cardiology", "Dermatology", "Neurology", "Pediatrics", "Orthopedics",
    "General Medicine", "Internal Medicine", "ENT", "Ophthalmology",
    "Obstetrics and Gynecology",
]

# Synthetic names (no real people). Index i -> doctor D{i+1:02d}.
DOCTOR_NAMES = [
    "Dr. Omar Haddad", "Dr. Lina Farouk", "Dr. Karim Nasser", "Dr. Sara Mansour",
    "Dr. Tariq Saleh", "Dr. Huda Rami", "Dr. Mona Khalil", "Dr. Yousef Adel",
    "Dr. Rania Samir", "Dr. Nadia Fawzi", "Dr. Ahmed Zaki", "Dr. Dina Hamdi",
    "Dr. Faisal Qasim", "Dr. Reem Saad", "Dr. Hassan Badr", "Dr. Laila Amin",
    "Dr. Salma Yasin", "Dr. Walid Hakim", "Dr. Amal Ibrahim", "Dr. Noor Jaber",
]

START_DATE = date(2026, 9, 14)          # Monday
TODAY = date(2026, 9, 13)               # Sunday (hospital closed on Sundays)
N_DAYS = 6                              # Monday .. Saturday
DATES = [(START_DATE + timedelta(days=i)).isoformat() for i in range(N_DAYS)]
WEEKDAY = {d: (START_DATE + timedelta(days=i)).strftime("%A") for i, d in enumerate(DATES)}
HOURS = list(range(9, 17))              # slot start hours, 60-minute slots


def hhmm(hour: int) -> str:
    return f"{hour:02d}:00"


@dataclass
class World:
    seed: int
    doctors: dict                      # doctor_id -> {name, specialty, max_daily}
    appointments: dict                 # appt_id -> {patient_id, doctor_id, date, hour, status}
    unavailable: set = field(default_factory=set)   # (doctor_id, date, hour)
    declines: list = field(default_factory=list)
    action_log: list = field(default_factory=list)
    _next_id: int = 1

    # ---------- queries ----------
    def active(self):
        return {k: a for k, a in self.appointments.items() if a["status"] == "booked"}

    def booked_at(self, doctor_id, d, hour):
        for k, a in self.appointments.items():
            if a["status"] == "booked" and a["doctor_id"] == doctor_id and a["date"] == d and a["hour"] == hour:
                return k
        return None

    def daily_count(self, doctor_id, d):
        return sum(1 for a in self.appointments.values()
                   if a["status"] == "booked" and a["doctor_id"] == doctor_id and a["date"] == d)

    def structural_violations(self, patient_id, doctor_id, d, hour, ignore_appt=None):
        """Hard structural rules every booking must satisfy (independent of the request text)."""
        v = []
        if doctor_id not in self.doctors:
            return ["unknown doctor"]
        if d not in DATES:
            return ["date outside the scheduling horizon (Mon 14 - Sat 19 Sep 2026; closed Sunday)"]
        if hour not in HOURS:
            return ["time outside working hours (slots start 09:00-16:00)"]
        if (doctor_id, d, hour) in self.unavailable:
            v.append("doctor unavailable at this time")
        other = self.booked_at(doctor_id, d, hour)
        if other and other != ignore_appt:
            v.append("slot already booked")
        cnt = self.daily_count(doctor_id, d)
        if ignore_appt and self.appointments[ignore_appt]["doctor_id"] == doctor_id \
                and self.appointments[ignore_appt]["date"] == d:
            cnt -= 1
        if cnt >= self.doctors[doctor_id]["max_daily"]:
            v.append("doctor daily capacity reached")
        for k, a in self.appointments.items():
            if k != ignore_appt and a["status"] == "booked" and a["patient_id"] == patient_id \
                    and a["date"] == d and a["hour"] == hour:
                v.append("patient already has an appointment at this time")
        return v

    # ---------- mutations ----------
    def new_id(self):
        k = f"A{self._next_id:05d}"
        self._next_id += 1
        return k

    def add(self, patient_id, doctor_id, d, hour, source="setup"):
        k = self.new_id()
        self.appointments[k] = dict(patient_id=patient_id, doctor_id=doctor_id, date=d,
                                    hour=hour, status="booked", source=source)
        return k

    def clone(self):
        return copy.deepcopy(self)


def generate_world(seed: int, load: float = 0.55) -> World:
    """Seeded world. `load` is the mean share of each doctor-day pre-booked by filler patients."""
    rng = random.Random(seed)
    doctors = {}
    for i in range(20):
        did = f"D{i + 1:02d}"
        doctors[did] = dict(name=DOCTOR_NAMES[i], specialty=SPECIALTIES[i % len(SPECIALTIES)],
                            experience_years=rng.randint(3, 20), max_daily=rng.randint(4, 8))
    w = World(seed=seed, doctors=doctors, appointments={})
    filler = 0
    for did, doc in doctors.items():
        for d in DATES:
            share = min(0.95, max(0.0, rng.gauss(load, 0.2)))
            n = min(doc["max_daily"] - 1, round(share * len(HOURS)))   # keep >=1 capacity left
            for h in sorted(rng.sample(HOURS, max(0, n))):
                filler += 1
                w.add(f"PX{filler:04d}", did, d, h, source="filler")
    return w
