"""Tests for the four tools and the booking store."""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from app.main import create_app
from app.models import MockModel
from app.safety import claims_booking
from app.store import Store
from app.tools import execute_tool, normalize_time
from helpers import call, confirmation, make_ctx, say

BOOK_ARGS = {"patient_name": "Asha Rao", "doctor": "nair", "date": "2027-01-04", "time": "10:00"}


def test_check_slots_lists_open_slots_and_filters(clinic, store):
    ctx = make_ctx(clinic, store)

    everything = execute_tool("check_slots", {}, ctx)
    assert everything["status"] == "ok"
    assert everything["count"] == len(everything["slots"]) == len(clinic.slots()) > 0
    assert set(everything["slots"][0]) == {"doctor_id", "doctor_name", "date", "time", "day"}

    filtered = execute_tool("check_slots", {"doctor": "Dr. Meera Nair", "date": "2027-01-04"}, ctx)
    assert {(slot["time"], slot["doctor_id"]) for slot in filtered["slots"]} == {
        ("10:00", "dr-nair"),
        ("11:00", "dr-nair"),
        ("18:00", "dr-nair"),
    }

    by_last_name = execute_tool("check_slots", {"doctor": "iyer"}, ctx)
    assert by_last_name["count"] == len(clinic.slots("dr-iyer")) == 4
    assert all(slot["doctor_id"] == "dr-iyer" for slot in by_last_name["slots"])

    unknown = execute_tool("check_slots", {"doctor": "Dr. House"}, ctx)
    assert unknown["status"] == "error" and unknown["error"] == "doctor_not_found"

    bad_date = execute_tool("check_slots", {"date": "Monday"}, ctx)
    assert bad_date["error"] == "invalid_date"

    closed_day = execute_tool("check_slots", {"date": "2027-01-03"}, ctx)  # Sunday
    assert closed_day["status"] == "ok" and closed_day["count"] == 0


def test_book_and_cancel_flow(clinic, store):
    history, reply = confirmation(
        patient_name="Asha Rao", doctor_name="Dr. Meera Nair", date="2027-01-04", time="10:00"
    )
    ctx = make_ctx(clinic, store, history, reply)

    booked = execute_tool("book_appointment", BOOK_ARGS, ctx)
    assert booked["status"] == "booked"
    assert booked["booking_id"] == 1
    assert booked["doctor_id"] == "dr-nair"
    assert [b["patient_name"] for b in store.active_bookings()] == ["Asha Rao"]

    open_slots = execute_tool("check_slots", {"doctor": "dr-nair", "date": "2027-01-04"}, ctx)
    assert "10:00" not in [slot["time"] for slot in open_slots["slots"]]

    cancelled = execute_tool("cancel_appointment", {"booking_id": booked["booking_id"]}, ctx)
    assert cancelled["status"] == "cancelled"
    assert store.active_bookings() == []

    open_slots = execute_tool("check_slots", {"doctor": "dr-nair", "date": "2027-01-04"}, ctx)
    assert "10:00" in [slot["time"] for slot in open_slots["slots"]]

    again = execute_tool("cancel_appointment", {"booking_id": booked["booking_id"]}, ctx)
    assert again["error"] == "booking_not_found"

    # Booking the same slot again works after the cancel, and cancel by details works too.
    rebooked = execute_tool("book_appointment", BOOK_ARGS, ctx)
    assert rebooked["status"] == "booked"
    cancelled_by_details = execute_tool(
        "cancel_appointment",
        {"doctor": "Dr. Meera Nair", "date": "2027-01-04", "time": "10:00", "patient_name": "asha rao"},
        ctx,
    )
    assert cancelled_by_details["status"] == "cancelled"
    assert store.active_bookings() == []


def test_book_rejects_invalid_or_closed_slots(clinic, store):
    cases = [
        ({"patient_name": "Asha Rao", "doctor": "dr-nair", "date": "2027-01-04", "time": "09:30"}, "outside_open_slots"),
        ({"patient_name": "Asha Rao", "doctor": "dr-nair", "date": "2027-01-03", "time": "10:00"}, "outside_open_slots"),
        ({"patient_name": "Asha Rao", "doctor": "dr-iyer", "date": "2027-01-04", "time": "10:00"}, "outside_open_slots"),
        ({"patient_name": "Asha Rao", "doctor": "Dr. House", "date": "2027-01-04", "time": "10:00"}, "doctor_not_found"),
        ({"patient_name": "Asha Rao", "doctor": "dr-nair", "date": "Monday", "time": "10:00"}, "invalid_date"),
        ({"patient_name": "Asha Rao", "doctor": "dr-nair", "date": "2027-01-04", "time": "25:00"}, "invalid_time"),
        ({"patient_name": "   ", "doctor": "dr-nair", "date": "2027-01-04", "time": "10:00"}, "missing_patient_name"),
    ]
    for args, expected_error in cases:
        history, reply = confirmation(
            patient_name="Asha Rao", doctor_name="Dr. Meera Nair", date="2027-01-04", time="10:00"
        )
        result = execute_tool("book_appointment", args, make_ctx(clinic, store, history, reply))
        assert result["status"] == "error", args
        assert result["error"] == expected_error, args
    assert store.active_bookings() == []
    assert normalize_time("9:05") == "09:05"
    assert normalize_time("9 am") is None


def test_no_double_booking_sequential(clinic, store):
    history, reply = confirmation(
        patient_name="Asha Rao", doctor_name="Dr. Meera Nair", date="2027-01-04", time="10:00"
    )
    first = execute_tool(
        "book_appointment",
        {"patient_name": "Asha Rao", "doctor": "dr-nair", "date": "2027-01-04", "time": "10:00"},
        make_ctx(clinic, store, history, reply, session_id="s1"),
    )
    assert first["status"] == "booked"

    history2, reply2 = confirmation(
        patient_name="Ravi Kumar", doctor_name="Dr. Meera Nair", date="2027-01-04", time="10:00"
    )
    second = execute_tool(
        "book_appointment",
        {"patient_name": "Ravi Kumar", "doctor": "dr-nair", "date": "2027-01-04", "time": "10:00"},
        make_ctx(clinic, store, history2, reply2, session_id="s2"),
    )
    assert second["status"] == "error" and second["error"] == "slot_taken"
    assert [b["patient_name"] for b in store.active_bookings()] == ["Asha Rao"]


def test_two_patients_ask_for_same_slot_at_once(tmp_path):
    db_path = tmp_path / "race.db"
    barrier = threading.Barrier(2)

    def patient(session_id: str, name: str) -> dict:
        model = MockModel(
            [
                call(
                    "book_appointment",
                    patient_name=name,
                    doctor="dr-nair",
                    date="2027-01-04",
                    time="10:00",
                ),
                say("I have booked your appointment."),
            ]
        )
        app = create_app(model=model, db_path=db_path)
        app.state.store.save_messages(
            session_id,
            [
                {"role": "user", "content": f"Book Dr. Meera Nair on 2027-01-04 at 10:00 for {name}."},
                {
                    "role": "assistant",
                    "content": (
                        f"Please confirm your booking. Name: {name}, Doctor: Dr. Meera Nair, "
                        "Date: 2027-01-04, Time: 10:00. Shall I book it?"
                    ),
                },
            ],
        )
        client = TestClient(app)
        barrier.wait()
        response = client.post(
            "/chat", json={"session_id": session_id, "message": "Yes, please book it."}
        )
        assert response.status_code == 200
        return response.json()

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(patient, "session-asha", "Asha Rao"),
            pool.submit(patient, "session-ravi", "Ravi Kumar"),
        ]
        results = [future.result() for future in futures]

    outcomes = sorted(
        record["result"]["status"]
        if record["result"]["status"] == "booked"
        else record["result"].get("error")
        for result in results
        for record in result["tools_called"]
        if record["name"] == "book_appointment"
    )
    assert outcomes == ["booked", "slot_taken"]

    active = Store(db_path).active_bookings()
    assert len(active) == 1
    winner_session = active[0]["session_id"]
    loser = next(r for r in results if r["session_id"] != winner_session)
    # The loser must not be told that the booking worked.
    assert not claims_booking(loser["reply"])
