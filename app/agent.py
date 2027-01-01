"""The agent loop: model -> tool calls -> tool results -> final reply."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from . import safety
from .clinic import Clinic
from .models import Model
from .prompts import build_system_prompt
from .store import Store
from .tools import TOOL_SPECS, ToolContext, execute_tool

MAX_STEPS = 6


@dataclass
class ChatResult:
    reply: str
    tools_called: list[dict] = field(default_factory=list)
    handoff: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0


class Agent:
    def __init__(self, clinic: Clinic, store: Store, model: Model, max_steps: int = MAX_STEPS):
        self.clinic = clinic
        self.store = store
        self.model = model
        self.max_steps = max_steps

    def chat(self, session_id: str, user_message: str) -> ChatResult:
        history = self.store.load_messages(session_id)
        new_messages: list[dict] = [{"role": "user", "content": user_message}]
        tools_called: list[dict] = []
        prompt_tokens = 0
        completion_tokens = 0

        def run_tool(name: str, arguments: dict) -> dict:
            ctx = ToolContext(
                session_id=session_id,
                clinic=self.clinic,
                store=self.store,
                history=history,
                user_message=user_message,
            )
            result = execute_tool(name, arguments, ctx)
            tools_called.append({"name": name, "input": arguments, "result": result})
            return result

        # The patient must say yes after we read back the details. This is
        # checked again in book_appointment (see app/tools.py).

        # Safety rule 1: emergencies, angry patients and medical advice go to a
        # human at once, without asking the model.
        forced = safety.classify_message(user_message)
        if forced:
            arguments = {"reason": forced, "summary": user_message[:500]}
            result = run_tool("handoff_to_human", arguments)
            self._append_tool_exchange(new_messages, "forced_handoff", "handoff_to_human", arguments, result)
            reply = safety.forced_handoff_reply(forced)
            new_messages.append({"role": "assistant", "content": reply})
            self.store.save_messages(session_id, new_messages)
            return ChatResult(reply=reply, tools_called=tools_called, handoff=True)

        messages = [{"role": "system", "content": build_system_prompt(self.clinic)}]
        messages.extend(history)
        messages.append({"role": "user", "content": user_message})

        reply = ""
        handoff = False
        booked_this_turn = False
        finished = False

        for _ in range(self.max_steps):
            response = self.model.generate(messages, TOOL_SPECS)
            prompt_tokens += response.usage.prompt_tokens
            completion_tokens += response.usage.completion_tokens

            if not response.tool_calls:
                reply = (response.text or "").strip()
                finished = True
                break

            messages.append(_assistant_message(response.text, response.tool_calls))
            new_messages.append(messages[-1])
            for call in response.tool_calls:
                result = run_tool(call.name, call.arguments)
                if call.name == "handoff_to_human" and result.get("status") == "handed_off":
                    handoff = True
                if call.name == "book_appointment" and result.get("status") == "booked":
                    booked_this_turn = True
                tool_message = {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.name,
                    "content": json.dumps(result),
                }
                messages.append(tool_message)
                new_messages.append(tool_message)

        if not finished:
            # The model used too many steps. Hand off instead of guessing.
            arguments = {"reason": "loop_limit", "summary": user_message[:500]}
            result = run_tool("handoff_to_human", arguments)
            self._append_tool_exchange(new_messages, "loop_limit_handoff", "handoff_to_human", arguments, result)
            handoff = handoff or result.get("status") == "handed_off"
            reply = safety.LOOP_LIMIT_REPLY

        # Safety rule 2: never claim a booking that did not happen.
        if (
            safety.claims_booking(reply)
            and not booked_this_turn
            and not self.store.has_active_booking(session_id)
        ):
            reply = safety.UNVERIFIED_BOOKING_REPLY

        if not reply:
            reply = "Sorry, I did not catch that. Can you say it again?"

        new_messages.append({"role": "assistant", "content": reply})
        self.store.save_messages(session_id, new_messages)
        return ChatResult(
            reply=reply,
            tools_called=tools_called,
            handoff=handoff,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    @staticmethod
    def _append_tool_exchange(
        new_messages: list[dict],
        call_id: str,
        name: str,
        arguments: dict,
        result: dict,
    ) -> None:
        new_messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments)},
                    }
                ],
            }
        )
        new_messages.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": json.dumps(result),
            }
        )


def _assistant_message(text: str, tool_calls) -> dict:
    return {
        "role": "assistant",
        "content": text or "",
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
            }
            for call in tool_calls
        ],
    }
