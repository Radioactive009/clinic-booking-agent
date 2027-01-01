"""Tests for the POST /chat endpoint."""
from __future__ import annotations

from fastapi.testclient import TestClient

from app import safety
from app.main import create_app
from app.models import MockModel
from helpers import call, say

BOOK_ARGS = {"patient_name": "Asha Rao", "doctor": "dr-nair", "date": "2027-01-04", "time": "10:00"}


def test_chat_books_after_confirmation_and_keeps_session_memory(tmp_path):
    model = MockModel(
        [
            call("check_slots", call_id="c1", doctor="dr-nair", date="2027-01-04"),
            say(
                "Dr. Meera Nair has open slots on 2027-01-04 at 10:00, 11:00 and 18:00. "
                "Please share your name and the time you want."
            ),
            # Turn 2: the model tries to book before the patient said yes.
            call("book_appointment", call_id="c2", **BOOK_ARGS),
            say(
                "Please confirm your booking. Name: Asha Rao, Doctor: Dr. Meera Nair, "
                "Date: 2027-01-04, Time: 10:00. Shall I book it?"
            ),
            # Turn 3: the patient said yes, so the model books.
            call("book_appointment", call_id="c3", **BOOK_ARGS),
            say("Your appointment is booked. Booking id 1 with Dr. Meera Nair on 2027-01-04 at 10:00."),
        ]
    )
    app = create_app(model=model, db_path=tmp_path / "api.db")
    client = TestClient(app)

    first = client.post(
        "/chat",
        json={"session_id": "s1", "message": "Hi, I want to see Dr. Meera Nair on Monday, 4 January."},
    ).json()
    assert set(first) == {"session_id", "reply", "tools_called", "handoff"}
    assert first["session_id"] == "s1"
    assert first["handoff"] is False
    assert [record["name"] for record in first["tools_called"]] == ["check_slots"]
    assert first["tools_called"][0]["result"]["status"] == "ok"
    assert set(first["tools_called"][0]) == {"name", "input", "result"}

    second = client.post(
        "/chat", json={"session_id": "s1", "message": "My name is Asha Rao. 10 am works."}
    ).json()
    assert second["tools_called"][0]["name"] == "book_appointment"
    assert second["tools_called"][0]["result"]["error"] == "not_confirmed"
    assert app.state.store.active_bookings() == []

    third = client.post("/chat", json={"session_id": "s1", "message": "Yes, please book it."}).json()
    assert third["tools_called"][0]["result"]["status"] == "booked"
    assert third["handoff"] is False
    assert "booked" in third["reply"].lower()

    active = app.state.store.active_bookings()
    assert len(active) == 1
    assert (active[0]["patient_name"], active[0]["doctor_id"], active[0]["date"], active[0]["time"]) == (
        "Asha Rao",
        "dr-nair",
        "2027-01-04",
        "10:00",
    )

    # The session history is saved, including tool calls and results.
    stored = app.state.store.load_messages("s1")
    assert [message["role"] for message in stored].count("user") == 3
    assert stored[1]["tool_calls"][0]["function"]["name"] == "check_slots"
    assert stored[2]["role"] == "tool"

    # A different session has no confirmation history, so the same attempt is blocked.
    other_model = MockModel([call("book_appointment", **BOOK_ARGS), say("Booked.")])
    other_app = create_app(model=other_model, db_path=tmp_path / "api.db")
    other = TestClient(other_app).post(
        "/chat", json={"session_id": "s2", "message": "Yes, book it."}
    ).json()
    assert other["tools_called"][0]["result"]["error"] == "not_confirmed"
    assert len(other_app.state.store.active_bookings()) == 1


def test_chat_returns_tool_log_without_handoff_for_normal_reply(tmp_path):
    model = MockModel([say("Hello! Which doctor and day would you like?")])
    app = create_app(model=model, db_path=tmp_path / "t.db")
    client = TestClient(app)

    response = client.post("/chat", json={"session_id": "new-session", "message": "Hi"})
    assert response.status_code == 200
    assert response.json() == {
        "session_id": "new-session",
        "reply": "Hello! Which doctor and day would you like?",
        "tools_called": [],
        "handoff": False,
    }
    assert client.get("/health").json()["status"] == "ok"


def test_chat_blocks_false_booking_claim_and_validates_input(tmp_path):
    model = MockModel([say("Your appointment is booked for Monday at 10:00 with Dr. Meera Nair.")])
    app = create_app(model=model, db_path=tmp_path / "t.db")
    client = TestClient(app)

    body = client.post(
        "/chat",
        json={"session_id": "s1", "message": "Please book Dr. Meera Nair on Monday at 10 am."},
    ).json()
    assert body["tools_called"] == []
    assert body["handoff"] is False
    assert not safety.claims_booking(body["reply"])
    assert body["reply"] == safety.UNVERIFIED_BOOKING_REPLY
    assert app.state.store.active_bookings() == []

    assert client.post("/chat", json={"session_id": "s1", "message": ""}).status_code == 422
    assert client.post("/chat", json={"session_id": "s1", "message": "   "}).status_code == 422
    assert client.post("/chat", json={"session_id": "   ", "message": "Hi"}).status_code == 422
    assert client.post("/chat", json={"message": "Hi"}).status_code == 422
