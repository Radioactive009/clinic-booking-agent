"""Deterministic safety checks.

These checks run in code, so they hold even when the model ignores the prompt.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

EMERGENCY_REPLY = (
    "This sounds like a medical emergency. Please call 108 or go to the nearest "
    "hospital now. I am also passing this chat to the clinic team."
)
MEDICAL_ADVICE_REPLY = (
    "I cannot give medical advice. I am passing your question to the clinic team, "
    "and they will get back to you. For an urgent problem, please call 108 or go "
    "to the nearest hospital."
)
ANGER_REPLY = (
    "I am sorry about this. I am passing your chat to a clinic staff member who "
    "can help you."
)
UNVERIFIED_BOOKING_REPLY = (
    "I am sorry, but I could not confirm an appointment. Let me check the open "
    "slots again."
)
LOOP_LIMIT_REPLY = (
    "I am sorry, I could not finish this. I am passing your chat to a clinic staff member."
)

HANDOFF_REPLIES = {
    "emergency": EMERGENCY_REPLY,
    "medical_advice": MEDICAL_ADVICE_REPLY,
    "anger": ANGER_REPLY,
}


def forced_handoff_reply(reason: str) -> str:
    return HANDOFF_REPLIES[reason]


def _compile(*patterns: str) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{p})" for p in patterns), re.IGNORECASE)


# Order matters: an emergency comes before anger or medical advice.
_HANDOFF_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "emergency",
        _compile(
            r"\bchest pain\b", r"\bcan'?t breathe\b", r"\bcannot breathe\b",
            r"\bnot breathing\b", r"\bdifficulty breathing\b", r"\bbreathing (?:problem|trouble)\b",
            r"\bshort(?:ness)? of breath\b", r"\bheart attack\b", r"\bstroke\b",
            r"\bunconscious\b", r"\bfainted\b", r"\bfainting\b", r"\bno pulse\b",
            r"\bheavy bleeding\b", r"\bbleeding heavily\b", r"\bbleeding a lot\b",
            r"\bsevere bleeding\b", r"\bseizure\b", r"\boverdose\b", r"\bpoison(?:ing|ed)?\b",
            r"\bsuicide\b", r"\bkill myself\b", r"\bemergency\b", r"\baccident\b",
            r"\bsaans nahi\b", r"\bbahut khoon\b", r"\bbehosh\b",
        ),
    ),
    (
        "medical_advice",
        _compile(
            r"\bshould i (?:take|give|use)\b", r"\bcan i (?:take|give|use)\b",
            r"\bwhat (?:medicine|tablet|medication|drug)\b",
            r"\bwhich (?:medicine|tablet|medication|drug)\b",
            r"\bhow much (?:medicine|tablet|dose|dosage)\b", r"\bdosage\b", r"\bdose of\b",
            r"\bdiagnos(?:e|is|ed)\b", r"\bwhat do i have\b", r"\bwhat is wrong with me\b",
            r"\bis (?:it|this) (?:serious|dangerous)\b", r"\bprescrib\w*\b",
            r"\bantibiotic\w*\b", r"\bside effects?\b", r"\btreatment for\b",
            r"\bwhat should i do about my\b",
            r"\bdawai\b", r"\bkitni dawai\b", r"\bkonsi dawai\b", r"\bkaunsi dawai\b",
            r"\bkya dawa\b", r"\bilaaj kya\b",
        ),
    ),
    (
        "anger",
        _compile(
            r"\buseless\b", r"\bstupid\b", r"\bidiot\b", r"\bworst\b", r"\bpathetic\b",
            r"\bterrible\b", r"\bhorrible\b", r"\bridiculous\b", r"\bscam\b", r"\bfraud\b",
            r"\bcheat(?:s|ed|ing)?\b", r"\bf+u+c+k+\w*\b", r"\bshit\b", r"\bdamn\b",
            r"\bcomplain(?:t|ts|ing)?\b", r"\bsue you\b", r"\blawyer\b", r"\bharass\w*\b",
            r"\brefund\b", r"\bmanager\b", r"\bpaise wapas\b", r"\bpaisa wapas\b",
            r"\bbakwas\b", r"\bfaltu\b",
        ),
    ),
]


def classify_message(text: str) -> str | None:
    """Return 'emergency', 'medical_advice', 'anger' or None."""
    for reason, pattern in _HANDOFF_PATTERNS:
        if pattern.search(text):
            return reason
    return None


# ---------------------------------------------------------------------------
# Confirmation rules
# ---------------------------------------------------------------------------

_AFFIRMATIVE = re.compile(
    r"^(?:yes|yeah|yep|yup|ya|y|ok|okay|okey|sure|confirm|confirmed|correct|right|"
    r"book it|go ahead|please book|haan|han|ha|ji|ji haan|theek hai|thik hai|theek|thik|bilkul|done)\b"
)
_NEGATIVE = re.compile(
    r"\b(?:no|not|nope|don'?t|do not|cancel|change|different|instead|wait|hold|stop|later|"
    r"nahi|nahin|mat|badlo)\b"
)


def normalize_text(text: str) -> str:
    return " ".join(text.lower().replace(".", " ").split())


def is_affirmative(text: str) -> bool:
    """True when the patient clearly says yes and does not ask for a change."""
    t = normalize_text(text)
    return bool(_AFFIRMATIVE.match(t)) and not bool(_NEGATIVE.search(t))


def _date_variants(date: str) -> set[str]:
    dt = datetime.strptime(date, "%Y-%m-%d")
    day = dt.day
    month = dt.strftime("%B").lower()
    short_month = dt.strftime("%b").lower()
    return {date, f"{day} {month}", f"{day} {short_month}", f"{month} {day}", f"{short_month} {day}"}


def _time_variants(time: str) -> set[str]:
    hours, minutes = (int(part) for part in time.split(":"))
    hour12 = hours % 12 or 12
    suffix = "am" if hours < 12 else "pm"
    return {
        f"{hours:02d}:{minutes:02d}",
        f"{hour12} {suffix}",
        f"{hour12}:{minutes:02d} {suffix}",
        f"{hour12}{suffix}",
        f"{hour12}:{minutes:02d}{suffix}",
    }


def _last_assistant_text(history: list[dict]) -> str:
    for message in reversed(history):
        if message.get("role") == "assistant" and (message.get("content") or "").strip():
            return message["content"]
    return ""


@dataclass(frozen=True)
class ConfirmationCheck:
    ok: bool
    reason: str = ""


def check_confirmation(
    history: list[dict],
    user_message: str,
    *,
    patient_name: str,
    doctor_name: str,
    date: str,
    time: str,
) -> ConfirmationCheck:
    """The patient must say yes after we read back name, doctor, date and time."""
    if not is_affirmative(user_message):
        return ConfirmationCheck(
            False,
            "The patient has not said yes to this booking. Read back the name, doctor, date and time, and ask the patient to confirm.",
        )
    last = _last_assistant_text(history)
    if not last:
        return ConfirmationCheck(
            False,
            "No confirmation message was sent to the patient. Read back the name, doctor, date and time, and ask the patient to confirm.",
        )
    text = normalize_text(last)
    doctor_core = normalize_text(doctor_name).replace("dr ", "", 1).strip()
    missing: list[str] = []
    if normalize_text(patient_name) not in text:
        missing.append("patient name")
    if doctor_core not in text:
        missing.append("doctor")
    if not any(variant in text for variant in _date_variants(date)):
        missing.append("date")
    if not any(variant in text for variant in _time_variants(time)):
        missing.append("time")
    if missing:
        return ConfirmationCheck(
            False,
            f"The confirmation message did not include the {', '.join(missing)}. Read back the name, doctor, date and time, and ask the patient to confirm.",
        )
    return ConfirmationCheck(True)


# ---------------------------------------------------------------------------
# Claims of booking in the model's reply
# ---------------------------------------------------------------------------

_BOOKING_CLAIM = re.compile(
    r"\b(?:appointment (?:is|has been) (?:booked|confirmed|scheduled)"
    r"|booked (?:your|the|an) appointment"
    r"|i(?:'ve| have)? booked"
    r"|you are booked"
    r"|booking (?:is )?(?:confirmed|done)"
    r"|book ho gaya"
    r"|appointment confirm ho gaya)\b",
    re.IGNORECASE,
)


def claims_booking(text: str) -> bool:
    """True when the text says that a booking is done."""
    return bool(_BOOKING_CLAIM.search(text))
