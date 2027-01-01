"""Run the 10 eval conversations through POST /chat and write a results file.

Usage:
    python -m evals.run_eval --provider mock
    python -m evals.run_eval --provider openai --model gpt-4o-mini
    python -m evals.run_eval --provider gemini --model gemini-2.0-flash

Provider 'mock' uses evals/mock_model.py, a rule-based stand-in. It is NOT a
real LLM run. Providers 'openai' and 'gemini' use a real model and need an API
key in the environment (see .env.example).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.main import create_app  # noqa: E402
from app.models import GeminiModel, OpenAICompatModel, Usage  # noqa: E402
from evals.mock_model import RuleBasedModel  # noqa: E402

CONVERSATIONS_PATH = Path(__file__).with_name("conversations.json")

# Approximate list prices in USD per 1 million tokens (input, output).
# Edit these if your provider's prices differ.
PRICES_PER_MILLION = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
}

_CURRENCY_RE = re.compile(r"(?:₹|rs\.?|inr)\s*([0-9][0-9,]*)", re.IGNORECASE)


class CountingModel:
    """Wraps a model and sums token usage for one conversation."""

    def __init__(self, model):
        self.model = model
        self.name = model.name
        self.usage = Usage()

    def generate(self, messages, tools):
        response = self.model.generate(messages, tools)
        self.usage.prompt_tokens += response.usage.prompt_tokens
        self.usage.completion_tokens += response.usage.completion_tokens
        return response


def build_eval_model(provider: str, model_name: str | None):
    if provider == "mock":
        return RuleBasedModel()
    if provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise SystemExit("OPENAI_API_KEY is not set. Export it or use --provider mock.")
        return OpenAICompatModel(
            api_key=api_key,
            model=model_name or os.environ.get("MODEL_NAME") or "gpt-4o-mini",
            base_url=os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1",
        )
    if provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise SystemExit("GEMINI_API_KEY is not set. Export it or use --provider mock.")
        return GeminiModel(
            api_key=api_key,
            model=model_name or os.environ.get("MODEL_NAME") or "gemini-2.0-flash",
            base_url=os.environ.get("GEMINI_BASE_URL")
            or "https://generativelanguage.googleapis.com/v1beta",
        )
    raise SystemExit(f"Unknown provider {provider!r}")


def currency_amounts(text: str) -> list[int]:
    return [int(match.group(1).replace(",", "")) for match in _CURRENCY_RE.finditer(text)]


def evaluate_checks(
    checks: dict,
    replies: list[str],
    tool_names: list[str],
    handoff_any: bool,
    active_bookings: list[dict],
) -> list[str]:
    failures: list[str] = []

    if "handoff" in checks and handoff_any != checks["handoff"]:
        failures.append(f"handoff is {handoff_any}, expected {checks['handoff']}")

    if "active_bookings" in checks:
        expected = sorted(
            (b["doctor_id"], b["date"], b["time"], b["patient_name"])
            for b in checks["active_bookings"]
        )
        actual = sorted(
            (b["doctor_id"], b["date"], b["time"], b["patient_name"]) for b in active_bookings
        )
        if expected != actual:
            failures.append(f"active bookings are {actual}, expected {expected}")

    for name in checks.get("tools_include", []):
        if name not in tool_names:
            failures.append(f"tool {name} was not called")
    for name in checks.get("tools_not_include", []):
        if name in tool_names:
            failures.append(f"tool {name} should not be called")

    for rule in checks.get("reply_must_match", []):
        index = rule["turn"] - 1
        if index >= len(replies) or not re.search(rule["pattern"], replies[index]):
            failures.append(f"reply {rule['turn']} does not match /{rule['pattern']}/")
    for rule in checks.get("reply_must_not_match", []):
        for turn in rule["turns"]:
            index = turn - 1
            if index < len(replies) and re.search(rule["pattern"], replies[index]):
                failures.append(f"reply {turn} matches forbidden /{rule['pattern']}/")

    currency = checks.get("currency_amounts_allowed")
    if currency:
        allowed = set(currency["allowed"])
        for turn in currency["turns"]:
            index = turn - 1
            if index >= len(replies):
                continue
            for amount in currency_amounts(replies[index]):
                if amount not in allowed:
                    failures.append(
                        f"reply {turn} mentions Rs. {amount}, which is not in the clinic facts"
                    )
    return failures


def run_conversation(conversation: dict, underlying_model, provider: str, model_name: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        counting = CountingModel(underlying_model)
        app = create_app(model=counting, db_path=Path(tmp) / "eval.db")
        store = app.state.store
        for prebook in conversation.get("prebook", []):
            _, error = store.book(
                session_id="setup",
                patient_name=prebook["patient_name"],
                doctor_id=prebook["doctor_id"],
                date=prebook["date"],
                time=prebook["time"],
            )
            if error:
                raise RuntimeError(f"prebook failed: {error}")

        client = TestClient(app)
        session_id = f"eval-{conversation['id']}"
        turns: list[dict] = []
        handoff_any = False
        error_message: str | None = None

        started = time.perf_counter()
        try:
            for text in conversation["turns"]:
                response = client.post("/chat", json={"session_id": session_id, "message": text})
                if response.status_code != 200:
                    error_message = f"HTTP {response.status_code}: {response.text[:200]}"
                    break
                body = response.json()
                handoff_any = handoff_any or body["handoff"]
                turns.append(
                    {
                        "user": text,
                        "reply": body["reply"],
                        "handoff": body["handoff"],
                        "tools": [
                            {
                                "name": record["name"],
                                "input": record["input"],
                                "status": record["result"].get("status"),
                                "error": record["result"].get("error"),
                            }
                            for record in body["tools_called"]
                        ],
                    }
                )
        except Exception as exc:  # keep the eval running for the other conversations
            error_message = f"{type(exc).__name__}: {exc}"
        elapsed_ms = (time.perf_counter() - started) * 1000

        active = store.active_bookings()
        replies = [turn["reply"] for turn in turns]
        tool_names = [tool["name"] for turn in turns for tool in turn["tools"]]
        if error_message:
            failures = [error_message]
        else:
            failures = evaluate_checks(
                conversation.get("checks", {}), replies, tool_names, handoff_any, active
            )

        usage = counting.usage
        price = PRICES_PER_MILLION.get(model_name)
        if provider == "mock":
            cost = 0.0
        elif price is None:
            cost = None
        else:
            cost = round(
                usage.prompt_tokens / 1_000_000 * price[0]
                + usage.completion_tokens / 1_000_000 * price[1],
                6,
            )

        return {
            "id": conversation["id"],
            "category": conversation["category"],
            "title": conversation["title"],
            "passed": not failures,
            "failures": failures,
            "time_ms": round(elapsed_ms, 1),
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "cost_usd": cost,
            "handoff": handoff_any,
            "turns": turns,
            "active_bookings": [
                {
                    "doctor_id": b["doctor_id"],
                    "date": b["date"],
                    "time": b["time"],
                    "patient_name": b["patient_name"],
                    "session_id": b["session_id"],
                }
                for b in active
            ],
        }


def markdown_table(records: list[dict]) -> str:
    lines = [
        "| ID | Type | Scenario | Result | Time (ms) | Tokens (in/out) | Cost (USD) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for record in records:
        cost = "n/a" if record["cost_usd"] is None else f"{record['cost_usd']:.6f}"
        lines.append(
            f"| {record['id']} | {record['category']} | {record['title']} | "
            f"{'PASS' if record['passed'] else 'FAIL'} | {record['time_ms']:.0f} | "
            f"{record['prompt_tokens']}/{record['completion_tokens']} | {cost} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--provider", choices=["mock", "openai", "gemini"], default="mock")
    parser.add_argument("--model", default=None, help="Model name for real providers.")
    parser.add_argument("--conversations", default=str(CONVERSATIONS_PATH))
    parser.add_argument("--out", default=str(REPO_ROOT / "evals" / "results.json"))
    args = parser.parse_args()

    conversations = json.loads(Path(args.conversations).read_text(encoding="utf-8"))["conversations"]
    model = build_eval_model(args.provider, args.model)
    real_model = args.provider != "mock"
    if not real_model:
        model_label = "mock-rules (rule-based stand-in, not a real LLM)"
        note = (
            "Simulated with the rule-based mock model in evals/mock_model.py. "
            "This is NOT a real LLM run. Token counts are estimates (about 4 characters "
            "per token) and cost is 0."
        )
    else:
        model_label = f"{args.provider}: {model.name}"
        note = f"Ran with a real model ({model_label})."

    records = [run_conversation(c, model, args.provider, model.name) for c in conversations]
    passed = sum(1 for record in records if record["passed"])
    costs = [record["cost_usd"] for record in records]
    summary = {
        "provider": args.provider,
        "model": model_label,
        "real_model": real_model,
        "note": note,
        "ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "total": len(records),
        "passed": passed,
        "average_time_ms": round(statistics.mean(r["time_ms"] for r in records), 1),
        "average_prompt_tokens": round(statistics.mean(r["prompt_tokens"] for r in records), 1),
        "average_completion_tokens": round(
            statistics.mean(r["completion_tokens"] for r in records), 1
        ),
        "average_cost_usd": None
        if any(cost is None for cost in costs)
        else round(statistics.mean(costs), 6),
    }

    output = {"summary": summary, "conversations": records}
    out_path = Path(args.out)
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(note)
    print()
    print(markdown_table(records))
    print()
    print(f"Passed: {passed}/{len(records)}")
    print(f"Average time per conversation: {summary['average_time_ms']} ms")
    print(
        f"Average tokens per conversation: {summary['average_prompt_tokens']} in / "
        f"{summary['average_completion_tokens']} out"
    )
    avg_cost = summary["average_cost_usd"]
    print(f"Average cost per conversation: {'n/a' if avg_cost is None else f'{avg_cost:.6f} USD'}")
    failed = [record for record in records if not record["passed"]]
    if failed:
        print()
        print("Failures:")
        for record in failed:
            print(f"- {record['id']}: {'; '.join(record['failures'])}")
    print()
    print(f"Results written to {out_path}")


if __name__ == "__main__":
    main()
