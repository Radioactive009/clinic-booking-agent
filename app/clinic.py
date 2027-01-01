"""Clinic data: facts, doctors and the open slots for one week."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

DEFAULT_CLINIC_PATH = Path(__file__).resolve().parent.parent / "clinic_data.json"


@dataclass(frozen=True)
class Slot:
    doctor_id: str
    doctor_name: str
    date: str
    time: str

    @property
    def day(self) -> str:
        return datetime.strptime(self.date, "%Y-%m-%d").strftime("%A")

    def as_dict(self) -> dict:
        return {
            "doctor_id": self.doctor_id,
            "doctor_name": self.doctor_name,
            "date": self.date,
            "time": self.time,
            "day": self.day,
        }


def normalize_name(text: str) -> str:
    return " ".join(text.lower().replace(".", " ").split())


class Clinic:
    def __init__(self, path: str | Path | None = None):
        data = json.loads(Path(path or DEFAULT_CLINIC_PATH).read_text(encoding="utf-8"))
        self.name: str = data["clinic"]["name"]
        self.reference_date: str = data["reference_date"]
        self.booking_week: dict = data["booking_week"]
        self.facts: list[str] = data["facts"]
        self.doctors: list[dict] = data["doctors"]
        self._slots: list[Slot] = [
            Slot(doctor_id=doctor["id"], doctor_name=doctor["name"], date=slot["date"], time=slot["time"])
            for doctor in self.doctors
            for slot in doctor["slots"]
        ]

    def find_doctor(self, query: str) -> dict | None:
        """Match a doctor by id, full name, or last name."""
        q = normalize_name(query)
        q = q.replace("doctor ", "").strip()
        if q.startswith("dr "):
            q = q[3:].strip()
        if not q:
            return None
        for doctor in self.doctors:
            if q == normalize_name(doctor["id"]):
                return doctor
            name = normalize_name(doctor["name"])
            if name.startswith("dr "):
                name = name[3:]
            if q == name or q == name.split()[-1]:
                return doctor
        return None

    def doctor(self, doctor_id: str) -> dict | None:
        return next((d for d in self.doctors if d["id"] == doctor_id), None)

    def doctor_name(self, doctor_id: str) -> str:
        doctor = self.doctor(doctor_id)
        return doctor["name"] if doctor else doctor_id

    def slots(self, doctor_id: str | None = None, date: str | None = None) -> list[Slot]:
        return [
            slot
            for slot in self._slots
            if (doctor_id is None or slot.doctor_id == doctor_id)
            and (date is None or slot.date == date)
        ]

    def has_slot(self, doctor_id: str, date: str, time: str) -> bool:
        return any(
            slot.doctor_id == doctor_id and slot.date == date and slot.time == time
            for slot in self._slots
        )
