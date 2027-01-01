"""Small helpers shared by the tests."""
from __future__ import annotations

from app.clinic import Clinic
from app.models import ModelResponse, ToolCall
from app.store import Store
from app.tools import ToolContext


def say(text: str) -> ModelResponse:
    return ModelResponse(text=text)


def tc(name: str, call_id: str = "call_1", **arguments) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments)


def call(name: str, call_id: str = "call_1", **arguments) -> ModelResponse:
    return ModelResponse(tool_calls=[tc(name, call_id, **arguments)])


def confirmation(
    *,
    patient_name: str,
    doctor_name: str,
    date: str,
    time: str,
    reply: str = "Yes, please book it.",
) -> tuple[list[dict], str]:
    """History where the assistant read back all four details, plus a yes from the patient."""
    history = [
        {"role": "user", "content": f"Book {doctor_name} on {date} at {time} for {patient_name}."},
        {
            "role": "assistant",
            "content": (
                f"Please confirm your booking. Name: {patient_name}, Doctor: {doctor_name}, "
                f"Date: {date}, Time: {time}. Shall I book this appointment?"
            ),
        },
    ]
    return history, reply


def make_ctx(
    clinic: Clinic,
    store: Store,
    history: list[dict] | None = None,
    user_message: str = "Yes, please book it.",
    session_id: str = "s1",
) -> ToolContext:
    return ToolContext(
        session_id=session_id,
        clinic=clinic,
        store=store,
        history=history or [],
        user_message=user_message,
    )
