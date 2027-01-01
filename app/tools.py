"""The four tools the model can call. All safety checks for bookings live here."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime

from . import safety
from .clinic import Clinic
from .store import Store

logger = logging.getLogger(__name__)

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME_RE = re.compile(r"^(?:[01]?\d|2[0-3]):[0-5]\d$")


@dataclass
class ToolContext:
    session_id: str
    clinic: Clinic
    store: Store
    history: list[dict]  # stored messages before the current user turn
    user_message: str


def _clean(value) -> str:
    return str(value).strip() if value is not None else ""


def _error(code: str, message: str) -> dict:
    return {"status": "error", "error": code, "message": message}


def is_valid_date(value: str) -> bool:
    if not _DATE_RE.match(value):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return False
    return True


def normalize_time(value: str) -> str | None:
    """Accept '9:30', '09:30', '18:00' and return 'HH:MM'."""
    if not _TIME_RE.match(value):
        return None
    hours, minutes = value.split(":")
    return f"{int(hours):02d}:{int(minutes):02d}"


def _doctor_list(clinic: Clinic) -> str:
    return ", ".join(doctor["name"] for doctor in clinic.doctors)


# --- tool handlers ---------------------------------------------------------


def check_slots(args: dict, ctx: ToolContext) -> dict:
    doctor_query = _clean(args.get("doctor"))
    date = _clean(args.get("date"))
    doctor_id = None
    if doctor_query:
        doctor = ctx.clinic.find_doctor(doctor_query)
        if doctor is None:
            return _error(
                "doctor_not_found",
                f"No doctor matches '{doctor_query}'. Known doctors: {_doctor_list(ctx.clinic)}.",
            )
        doctor_id = doctor["id"]
    if date and not is_valid_date(date):
        return _error("invalid_date", "Use the date format YYYY-MM-DD, for example 2027-01-04.")

    taken = ctx.store.active_slots(doctor_id=doctor_id, date=date or None)
    slots = [
        slot
        for slot in ctx.clinic.slots(doctor_id=doctor_id, date=date or None)
        if (slot.doctor_id, slot.date, slot.time) not in taken
    ]
    return {
        "status": "ok",
        "count": len(slots),
        "slots": [slot.as_dict() for slot in slots],
        "note": "Only these slots are open for booking."
        if slots
        else "No open slots match this request. Try another doctor or date.",
    }


def book_appointment(args: dict, ctx: ToolContext) -> dict:
    patient_name = _clean(args.get("patient_name"))
    doctor_query = _clean(args.get("doctor"))
    date = _clean(args.get("date"))
    raw_time = _clean(args.get("time"))
    time = normalize_time(raw_time)

    if not patient_name:
        return _error("missing_patient_name", "Ask the patient for their name.")
    doctor = ctx.clinic.find_doctor(doctor_query)
    if doctor is None:
        return _error(
            "doctor_not_found",
            f"No doctor matches '{doctor_query}'. Known doctors: {_doctor_list(ctx.clinic)}.",
        )
    if not is_valid_date(date):
        return _error("invalid_date", "Use the date format YYYY-MM-DD, for example 2027-01-04.")
    if time is None:
        return _error(
            "invalid_time",
            "Use the time format HH:MM in 24-hour time, for example 10:00 or 18:00.",
        )
    if not ctx.clinic.has_slot(doctor["id"], date, time):
        return _error(
            "outside_open_slots",
            f"{doctor['name']} has no open slot on {date} at {time}. Call check_slots to list the real open slots.",
        )

    confirmation = safety.check_confirmation(
        ctx.history,
        ctx.user_message,
        patient_name=patient_name,
        doctor_name=doctor["name"],
        date=date,
        time=time,
    )
    if not confirmation.ok:
        return _error("not_confirmed", confirmation.reason)

    booking, error = ctx.store.book(
        session_id=ctx.session_id,
        patient_name=patient_name,
        doctor_id=doctor["id"],
        date=date,
        time=time,
    )
    if error == "slot_taken":
        return _error(
            "slot_taken",
            f"{doctor['name']} is already booked on {date} at {time}. Call check_slots for other open slots and offer them to the patient.",
        )
    return {
        "status": "booked",
        "booking_id": booking["id"],
        "patient_name": patient_name,
        "doctor_id": doctor["id"],
        "doctor_name": doctor["name"],
        "date": date,
        "time": time,
        "message": "Booking saved. Tell the patient the booking id and the details.",
    }


def cancel_appointment(args: dict, ctx: ToolContext) -> dict:
    raw_id = args.get("booking_id")
    if raw_id not in (None, ""):
        try:
            booking_id = int(raw_id)
        except (TypeError, ValueError):
            return _error("invalid_booking_id", "booking_id must be a number.")
        booking = ctx.store.cancel(booking_id=booking_id)
        if booking is None:
            return _error("booking_not_found", f"No active booking with id {booking_id}.")
        return _cancelled_payload(booking)

    doctor_query = _clean(args.get("doctor"))
    date = _clean(args.get("date"))
    time = normalize_time(_clean(args.get("time")))
    patient_name = _clean(args.get("patient_name"))
    doctor = ctx.clinic.find_doctor(doctor_query) if doctor_query else None
    if doctor is None or not date or time is None or not patient_name:
        return _error(
            "missing_details",
            "Give booking_id, or give doctor, date, time and patient_name.",
        )
    booking = ctx.store.cancel(
        doctor_id=doctor["id"], date=date, time=time, patient_name=patient_name
    )
    if booking is None:
        return _error("booking_not_found", "No active booking matches these details.")
    return _cancelled_payload(booking)


def _cancelled_payload(booking: dict) -> dict:
    return {
        "status": "cancelled",
        "booking_id": booking["id"],
        "patient_name": booking["patient_name"],
        "doctor_id": booking["doctor_id"],
        "date": booking["date"],
        "time": booking["time"],
        "message": "Booking cancelled. The slot is open again.",
    }


def handoff_to_human(args: dict, ctx: ToolContext) -> dict:
    reason = _clean(args.get("reason")) or "other"
    summary = _clean(args.get("summary")) or ctx.user_message
    ticket_id = ctx.store.add_handoff(
        session_id=ctx.session_id, reason=reason, summary=summary[:1000]
    )
    return {
        "status": "handed_off",
        "ticket_id": ticket_id,
        "reason": reason,
        "message": "A clinic staff member will take over this chat. Tell the patient that a staff member will contact them.",
    }


# --- tool schemas and dispatch ---------------------------------------------


TOOL_SPECS: list[dict] = [
    {
        "name": "check_slots",
        "description": "List open appointment slots. Call this before offering or booking a slot.",
        "parameters": {
            "type": "object",
            "properties": {
                "doctor": {
                    "type": "string",
                    "description": "Doctor id or name, for example 'dr-nair' or 'Dr. Meera Nair'. Leave empty for all doctors.",
                },
                "date": {
                    "type": "string",
                    "description": "Date as YYYY-MM-DD. Leave empty for all dates in the booking week.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "book_appointment",
        "description": "Book an open slot. Call only after the patient confirmed the name, doctor, date and time.",
        "parameters": {
            "type": "object",
            "properties": {
                "patient_name": {"type": "string", "description": "Patient's full name."},
                "doctor": {"type": "string", "description": "Doctor id or name."},
                "date": {"type": "string", "description": "Date as YYYY-MM-DD."},
                "time": {"type": "string", "description": "Time as HH:MM in 24-hour time."},
            },
            "required": ["patient_name", "doctor", "date", "time"],
        },
    },
    {
        "name": "cancel_appointment",
        "description": "Cancel an active booking by booking_id, or by doctor, date, time and patient_name.",
        "parameters": {
            "type": "object",
            "properties": {
                "booking_id": {"type": "integer", "description": "Booking id from book_appointment."},
                "doctor": {"type": "string", "description": "Doctor id or name."},
                "date": {"type": "string", "description": "Date as YYYY-MM-DD."},
                "time": {"type": "string", "description": "Time as HH:MM in 24-hour time."},
                "patient_name": {"type": "string", "description": "Name used for the booking."},
            },
            "required": [],
        },
    },
    {
        "name": "handoff_to_human",
        "description": "Pass the chat to a clinic staff member. Use for emergencies, angry or complaining patients, and requests for medical advice.",
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "enum": ["emergency", "anger", "medical_advice", "complaint", "other"],
                },
                "summary": {"type": "string", "description": "Short summary of the patient's problem."},
            },
            "required": ["reason", "summary"],
        },
    },
]

HANDLERS = {
    "check_slots": check_slots,
    "book_appointment": book_appointment,
    "cancel_appointment": cancel_appointment,
    "handoff_to_human": handoff_to_human,
}


def execute_tool(name: str, args: dict, ctx: ToolContext) -> dict:
    handler = HANDLERS.get(name)
    if handler is None:
        return _error("unknown_tool", f"Unknown tool '{name}'.")
    if not isinstance(args, dict):
        return _error("invalid_arguments", "Tool arguments must be an object.")
    try:
        return handler(args, ctx)
    except Exception:
        logger.exception("Tool %s failed", name)
        return _error(
            "tool_failed",
            "The tool could not run. Tell the patient the request failed and offer handoff_to_human.",
        )
