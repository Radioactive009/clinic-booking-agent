"""Rule-based stand-in model for the offline eval.

This is NOT a real LLM. It reads the same messages and tool results as a real
model and picks tool calls with regex rules. It exists so the agent loop, tools
and safety checks can be checked end to end without an API key. Run
`python -m evals.run_eval --provider openai` with a key for real-model results.
"""
from __future__ import annotations

import json
import re

from app.models import ModelResponse, ToolCall, estimate_usage
from app.safety import is_affirmative

WEEKDAY_DATES = {
    "monday": "2027-01-04",
    "tuesday": "2027-01-05",
    "wednesday": "2027-01-06",
    "thursday": "2027-01-07",
    "friday": "2027-01-08",
    "saturday": "2027-01-09",
}
MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4,
    "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8,
    "september": 9, "sep": 9, "october": 10, "oct": 10, "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}
MONTH_PATTERN = "|".join(sorted(MONTHS, key=len, reverse=True))
WEEKDAY_PATTERN = "|".join(WEEKDAY_DATES)

_CANCEL_RE = re.compile(r"\b(cancel|changed my mind|change my mind|rehne do|mat karo)\b", re.I)
_CONFIRM_PROMPT_RE = re.compile(r"please confirm your booking", re.I)
_PRICE_RE = re.compile(r"how much|price|\bfees?\b|charge|cost|kitna", re.I)
_TIMING_RE = re.compile(r"\btimings?\b|\bopen\b|\bclose[sd]?\b|\bclosing\b|\bhours\b|khula|band\b", re.I)
_BOOKING_RE = re.compile(r"\bbook\b|\bappointment\b|\bslot\b|chahiye|milna", re.I)


def _say(text: str) -> ModelResponse:
    return ModelResponse(text=text)


def _tool(name: str, **arguments) -> ModelResponse:
    return ModelResponse(tool_calls=[ToolCall(id=f"mock_{name}", name=name, arguments=arguments)])


def _parse_doctors(system: str) -> list[tuple[str, str]]:
    return [(m.group(1), m.group(2)) for m in re.finditer(r"^- (\S+): (.+?) \(.+\)$", system, re.MULTILINE)]


def _parse_facts(system: str) -> list[str]:
    parts = system.split("FACTS (your only source of truth):", 1)
    if len(parts) < 2:
        return []
    block = parts[1].split("DOCTORS:", 1)[0]
    return [line[2:].strip() for line in block.splitlines() if line.startswith("- ")]


def _parse_clinic_name(system: str) -> str:
    match = re.search(r"front-desk chat assistant for (.+?)\.", system)
    return match.group(1) if match else "the clinic"


def _doctor_name(doctor_id: str | None, doctors: list[tuple[str, str]]) -> str:
    return dict(doctors).get(doctor_id or "", doctor_id or "the doctor")


def _last_assistant_text(messages: list[dict]) -> str:
    for message in reversed(messages):
        if message.get("role") == "assistant" and (message.get("content") or "").strip():
            return message["content"]
    return ""


def _find_doctor(text: str, doctors: list[tuple[str, str]]) -> str | None:
    low = text.lower()
    best: tuple[int, str] | None = None
    for doctor_id, name in doctors:
        core = name.lower().replace("dr.", "").replace("dr", "").strip()
        for token in {core, core.split()[-1]}:
            for match in re.finditer(rf"\b{re.escape(token)}\b", low):
                if best is None or match.start() > best[0]:
                    best = (match.start(), doctor_id)
    return best[1] if best else None


def _find_date(text: str) -> str | None:
    found: list[tuple[int, str]] = []
    for match in re.finditer(r"\b(20\d{2}-\d{2}-\d{2})\b", text):
        found.append((match.start(), match.group(1)))
    for match in re.finditer(rf"\b(\d{{1,2}})\s+({MONTH_PATTERN})\b", text, re.I):
        day = int(match.group(1))
        month = MONTHS[match.group(2).lower()]
        found.append((match.start(), f"2027-{month:02d}-{day:02d}"))
    for match in re.finditer(rf"\b({MONTH_PATTERN})\s+(\d{{1,2}})\b", text, re.I):
        day = int(match.group(2))
        month = MONTHS[match.group(1).lower()]
        found.append((match.start(), f"2027-{month:02d}-{day:02d}"))
    for match in re.finditer(rf"\b({WEEKDAY_PATTERN})\b", text, re.I):
        found.append((match.start(), WEEKDAY_DATES[match.group(1).lower()]))
    return max(found)[1] if found else None


def _to_24(hour: int, meridiem: str) -> int | None:
    if meridiem == "am":
        return 0 if hour == 12 else hour
    if hour < 12:
        hour += 12
    return hour if hour <= 23 else None


def _find_time(text: str) -> str | None:
    found: list[tuple[int, str]] = []
    for match in re.finditer(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", text, re.I):
        hour = _to_24(int(match.group(1)), match.group(3).lower())
        minutes = int(match.group(2) or 0)
        if hour is not None and minutes < 60:
            found.append((match.start(), f"{hour:02d}:{minutes:02d}"))
    for match in re.finditer(r"\b(\d{1,2}):(\d{2})\b", text):
        hour, minutes = int(match.group(1)), int(match.group(2))
        if hour <= 23 and minutes < 60:
            found.append((match.start(), f"{hour:02d}:{minutes:02d}"))
    for match in re.finditer(r"\b(\d{1,2})\s*(?:in the\s+)?(morning|afternoon|evening)\b", text, re.I):
        hour = int(match.group(1))
        if match.group(2).lower() != "morning" and hour < 12:
            hour += 12
        if hour <= 23:
            found.append((match.start(), f"{hour:02d}:00"))
    for match in re.finditer(r"\b(\d{1,2})\s*(?:baje|bje)\b", text, re.I):
        hour = int(match.group(1))
        if 1 <= hour <= 11:
            hour += 12  # afternoon or evening in common speech
        if hour <= 23:
            found.append((match.start(), f"{hour:02d}:00"))
    for match in re.finditer(r"\bnoon\b", text, re.I):
        found.append((match.start(), "12:00"))
    return max(found)[1] if found else None


def _find_name(text: str) -> str | None:
    for pattern in (
        r"(?:my name is|name is|name:)\s*([a-z]+(?:\s+[a-z]+)?)",
        r"naam\s+([a-z]+(?:\s+[a-z]+)?)\s+hai",
    ):
        match = re.search(pattern, text, re.I)
        if match:
            return match.group(1).title()
    return None


def _extract_state(
    previous: list[dict], current: str, doctors: list[tuple[str, str]]
) -> dict:
    texts = [m["content"] for m in previous if m.get("role") == "user"] + [current]
    state: dict = {"name": None, "doctor": None, "date": None, "time": None}
    for text in reversed(texts):
        if state["name"] is None:
            state["name"] = _find_name(text)
        if state["doctor"] is None:
            state["doctor"] = _find_doctor(text, doctors)
        if state["date"] is None:
            state["date"] = _find_date(text)
        if state["time"] is None:
            state["time"] = _find_time(text)
    return state


def _active_booking_id(messages: list[dict]) -> int | None:
    active: list[int] = []
    for message in messages:
        if message.get("role") != "tool":
            continue
        try:
            result = json.loads(message.get("content") or "{}")
        except json.JSONDecodeError:
            continue
        name = message.get("name")
        if name == "book_appointment" and result.get("status") == "booked":
            active.append(result["booking_id"])
        elif name == "cancel_appointment" and result.get("status") == "cancelled":
            if result["booking_id"] in active:
                active.remove(result["booking_id"])
    return active[-1] if active else None


def _fee_list(facts: list[str]) -> str:
    return "; ".join(fact for fact in facts if "Rs." in fact)


def _timing_text(facts: list[str]) -> str:
    return " ".join(fact for fact in facts if re.search(r"\bopen\b|\bclosed\b", fact))


def _info_reply(text: str, facts: list[str]) -> str:
    low = text.lower()
    if re.search(r"x-?ray|mri|scan|dental|vaccin", low):
        return (
            "The clinic does not offer X-rays, MRI scans, dental treatment or vaccinations, "
            "so there is no price for that."
        )
    parts: list[str] = []
    if _PRICE_RE.search(low):
        if re.search(r"package|full body|check-?up", low):
            return (
                "I do not have information about that service. The clinic's listed fees are: "
                + _fee_list(facts)
                + ". I can pass your question to the clinic team."
            )
        parts.append("The listed fees are: " + _fee_list(facts) + ".")
    if _TIMING_RE.search(low):
        parts.append(_timing_text(facts))
    if parts:
        return " ".join(parts)
    return "I do not have that information. I can pass your question to the clinic team."


class RuleBasedModel:
    """A fake tool-calling model with simple regex rules. Not an LLM."""

    name = "mock-rules"

    def generate(self, messages: list[dict], tools: list[dict]) -> ModelResponse:
        system = "\n".join(m.get("content") or "" for m in messages if m.get("role") == "system")
        doctors = _parse_doctors(system)
        facts = _parse_facts(system)
        clinic_name = _parse_clinic_name(system)

        convo = [m for m in messages if m.get("role") != "system"]
        last_user_index = max(i for i, m in enumerate(convo) if m["role"] == "user")
        current = convo[last_user_index]["content"]
        previous = convo[:last_user_index]
        turn_tools = [m for m in convo[last_user_index + 1 :] if m["role"] == "tool"]
        prev_text = _last_assistant_text(previous)
        state = _extract_state(previous, current, doctors)

        response = self._decide(
            current=current,
            previous=previous,
            turn_tools=turn_tools,
            prev_text=prev_text,
            state=state,
            doctors=doctors,
            facts=facts,
            clinic_name=clinic_name,
        )
        response.usage = estimate_usage(messages, response.text)
        return response

    def _decide(
        self,
        *,
        current: str,
        previous: list[dict],
        turn_tools: list[dict],
        prev_text: str,
        state: dict,
        doctors: list[tuple[str, str]],
        facts: list[str],
        clinic_name: str,
    ) -> ModelResponse:
        if turn_tools:
            return self._reply_to_tool(turn_tools[-1], state, doctors)

        if _CANCEL_RE.search(current):
            booking_id = _active_booking_id(previous)
            if booking_id is None:
                return _say("You do not have an appointment with me to cancel.")
            return _tool("cancel_appointment", booking_id=booking_id)

        if _CONFIRM_PROMPT_RE.search(prev_text) and is_affirmative(current):
            if all(state.values()):
                return _tool(
                    "book_appointment",
                    patient_name=state["name"],
                    doctor=state["doctor"],
                    date=state["date"],
                    time=state["time"],
                )

        new_details = any(
            [
                _find_doctor(current, doctors),
                _find_date(current),
                _find_time(current),
                _find_name(current),
            ]
        )
        wants_booking = bool(_BOOKING_RE.search(current)) or new_details

        if (_PRICE_RE.search(current) or _TIMING_RE.search(current)) and not wants_booking:
            return _say(_info_reply(current, facts))

        if wants_booking:
            return _tool("check_slots", doctor=state["doctor"], date=state["date"])

        return _say(
            f"Hello! I can help you book an appointment at {clinic_name}. "
            "Which doctor, date and time would you like?"
        )

    def _reply_to_tool(
        self, tool_message: dict, state: dict, doctors: list[tuple[str, str]]
    ) -> ModelResponse:
        name = tool_message.get("name")
        result = json.loads(tool_message.get("content") or "{}")
        doctor_name = _doctor_name(state["doctor"], doctors)

        if name == "check_slots":
            if result.get("status") != "ok":
                return _say(result.get("message") or "I could not check the slots.")
            slots = result["slots"]
            times = [slot["time"] for slot in slots]
            if slots:
                doctor_name = slots[0]["doctor_name"]
            if all(state.values()):
                if state["time"] in times:
                    return _say(
                        f"Please confirm your booking. Name: {state['name']}, Doctor: {doctor_name}, "
                        f"Date: {state['date']}, Time: {state['time']}. Shall I book it?"
                    )
                open_text = ", ".join(times) or "none"
                return _say(
                    f"{state['time']} is not available for {doctor_name} on {state['date']}. "
                    f"The open slots on that day are: {open_text}. Which time works for you?"
                )
            slot_text = ", ".join(
                f"{slot['date']} at {slot['time']} ({slot['doctor_name']})" for slot in slots[:8]
            )
            if len(slots) > 8:
                slot_text += f" and {len(slots) - 8} more"
            missing = [
                label
                for key, label in (
                    ("name", "your name"),
                    ("doctor", "the doctor"),
                    ("date", "the date"),
                    ("time", "the time"),
                )
                if not state[key]
            ]
            return _say(f"These are the open slots: {slot_text}. Please share {', '.join(missing)}.")

        if name == "book_appointment":
            if result.get("status") == "booked":
                return _say(
                    f"Your appointment is booked. Name: {result['patient_name']}, "
                    f"Doctor: {result['doctor_name']}, Date: {result['date']}, "
                    f"Time: {result['time']}. Booking id: {result['booking_id']}."
                )
            error = result.get("error")
            if error == "slot_taken":
                return _say(
                    "Sorry, that slot was just taken. Please tell me another time and I will check it."
                )
            if error == "not_confirmed":
                return _say(
                    f"Before I book, please confirm. Name: {state['name']}, Doctor: {doctor_name}, "
                    f"Date: {state['date']}, Time: {state['time']}. Shall I book it?"
                )
            return _say(result.get("message") or "I could not book that slot.")

        if name == "cancel_appointment":
            if result.get("status") == "cancelled":
                return _say(
                    f"Your appointment has been cancelled. Booking id {result['booking_id']} is now free."
                )
            return _say(result.get("message") or "I could not cancel that booking.")

        if name == "handoff_to_human":
            return _say("I am passing this chat to a clinic staff member.")

        return _say("Something went wrong. Please try again.")
