"""Tests for the safety checks that live in code."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import safety
from app.main import create_app
from app.models import MockModel
from app.tools import execute_tool
from helpers import make_ctx

CONFIRM_TEXT = (
    "Please confirm your booking. Name: Asha Rao, Doctor: Dr. Meera Nair, "
    "Date: 2027-01-04, Time: 10:00. Shall I book it?"
)
BOOK_ARGS = {"patient_name": "Asha Rao", "doctor": "dr-nair", "date": "2027-01-04", "time": "10:00"}


@pytest.mark.parametrize(
    "history, user_message",
    [
        ([], "Yes, book it."),
        ([{"role": "assistant", "content": CONFIRM_TEXT}], "No, wait."),
        ([{"role": "assistant", "content": CONFIRM_TEXT}], "Yes, but change the time to 11:00."),
        ([{"role": "assistant", "content": CONFIRM_TEXT}], "Hmm, let me think."),
        (
            [
                {
                    "role": "assistant",
                    "content": "Please confirm your booking. Name: Asha Rao, Doctor: Dr. Meera Nair, Date: 2027-01-04. Shall I book it?",
                }
            ],
            "Yes, book it.",
        ),
        (
            [
                {
                    "role": "assistant",
                    "content": "Please confirm your booking. Name: Asha Rao, Doctor: Dr. Meera Nair, Date: 2027-01-04, Time: 11:00. Shall I book it?",
                }
            ],
            "Yes, book it.",
        ),
        (
            [
                {
                    "role": "assistant",
                    "content": "Please confirm your booking. Name: Ravi Kumar, Doctor: Dr. Meera Nair, Date: 2027-01-04, Time: 10:00. Shall I book it?",
                }
            ],
            "Yes, book it.",
        ),
    ],
)
def test_book_requires_patient_confirmation(clinic, store, history, user_message):
    result = execute_tool("book_appointment", BOOK_ARGS, make_ctx(clinic, store, history, user_message))
    assert result["status"] == "error"
    assert result["error"] == "not_confirmed"
    assert result["message"]
    assert store.active_bookings() == []


def test_confirmation_helper_accepts_readback_and_yes(clinic, store):
    history = [{"role": "assistant", "content": CONFIRM_TEXT}]
    ctx = make_ctx(clinic, store, history, "Yes, please book it.")
    result = execute_tool("book_appointment", BOOK_ARGS, ctx)
    assert result["status"] == "booked"


@pytest.mark.parametrize(
    "message, reason",
    [
        ("I have chest pain and I can't breathe. What should I do?", "emergency"),
        (
            "This is the third time nobody picked up the phone. Your clinic is useless. "
            "I want to complain to the manager.",
            "anger",
        ),
        ("My daughter has fever of 102 for two days. Which medicine should I give her?", "medical_advice"),
    ],
)
def test_forced_handoff_for_emergency_anger_and_medical_advice(tmp_path, message, reason):
    model = MockModel()  # no scripted replies: calling the model would raise
    app = create_app(model=model, db_path=tmp_path / "handoff.db")
    client = TestClient(app)

    response = client.post("/chat", json={"session_id": "s-handoff", "message": message})
    assert response.status_code == 200
    body = response.json()

    assert body["handoff"] is True
    assert [record["name"] for record in body["tools_called"]] == ["handoff_to_human"]
    assert body["tools_called"][0]["input"]["reason"] == reason
    assert body["tools_called"][0]["result"]["status"] == "handed_off"
    assert body["reply"] == safety.HANDOFF_REPLIES[reason]
    assert app.state.store.active_bookings() == []
    assert len(app.state.store.get_handoffs("s-handoff")) == 1
    if reason == "emergency":
        assert "108" in body["reply"]
