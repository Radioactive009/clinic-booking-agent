# Clinic Booking Agent

A small text-only AI agent for a made-up clinic. It answers patients, checks open slots, books and cancels appointments, and passes the chat to a human when needed. The agent uses four tools. Safety rules live in code, not only in the prompt.

Built for the Starvox Labs AI Developer assignment.

## What is in the repo

```
clinic_data.json      Clinic facts, 3 doctors and their open slots for one week
app/
  main.py             FastAPI app with POST /chat and GET /health
  agent.py            The tool-calling loop and session memory
  tools.py            check_slots, book_appointment, cancel_appointment, handoff_to_human
  safety.py           Handoff rules, confirmation check, false-booking-claim check
  store.py            SQLite store (bookings, sessions, handoffs)
  models.py           Model layer: MockModel, OpenAICompatModel, GeminiModel
  clinic.py           Clinic data loader
  prompts.py          System prompt
tests/                19 pytest tests (no API key needed)
evals/
  conversations.json  10 eval conversations
  run_eval.py         Eval runner (mock or real model)
  mock_model.py       Rule-based stand-in model for the offline eval
  results.json        Output from the last run
```

## How to run it

Needs Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Optional: copy .env.example to .env and set MODEL_PROVIDER and a key.
# Without a key, the app uses the mock model.
cp .env.example .env

uvicorn app.main:app --reload
```

The API is at `http://127.0.0.1:8000`. Interactive docs are at `/docs`.

### Example curl for POST /chat

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "patient-1", "message": "Hi, I want to book an appointment with Dr. Meera Nair."}'
```

Response:

```json
{
  "session_id": "patient-1",
  "reply": "...",
  "tools_called": [
    {
      "name": "check_slots",
      "input": {"doctor": "dr-nair", "date": null},
      "result": {"status": "ok", "count": 16, "slots": [...]}
    }
  ],
  "handoff": false
}
```

Send the next message with the same `session_id` to continue the same conversation. Send a new `session_id` to start a new conversation.

Example two-turn booking with a real model:

```bash
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"session_id": "patient-1", "message": "My name is Asha Rao. Monday 4 January at 10 am."}'
# The agent reads back: Name, Doctor, Date, Time, and asks the patient to confirm.
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"session_id": "patient-1", "message": "Yes, please book it."}'
# The agent calls book_appointment and reports the booking id.
```

### Environment variables

See `.env.example`. Keys are read from the environment only. Nothing is stored in the repo.

| Variable | Meaning |
| --- | --- |
| `MODEL_PROVIDER` | `mock`, `openai` or `gemini`. If empty: `openai` when `OPENAI_API_KEY` is set, `gemini` when `GEMINI_API_KEY` is set, else `mock`. |
| `MODEL_NAME` | Model name. Defaults: `gpt-4o-mini` (openai), `gemini-2.0-flash` (gemini). |
| `OPENAI_API_KEY` | Key for OpenAI or any OpenAI-compatible API. |
| `OPENAI_BASE_URL` | Default `https://api.openai.com/v1`. Change it for OpenRouter, Groq, Ollama and similar. |
| `GEMINI_API_KEY` | Key for Google Gemini. |
| `GEMINI_BASE_URL` | Default `https://generativelanguage.googleapis.com/v1beta`. |
| `DB_PATH` | SQLite file. Default `data/clinic.db`. |

The app does not load `.env` by itself. Export the variables, or use your shell's env loader (for example `set -a; source .env; set +a`).

## Design choices

- **Small core.** Four tools, one endpoint, one SQLite file. No UI, no login, no extra services.
- **Model layer is provider-agnostic.** `Model.generate(messages, tools)` returns text, tool calls and token usage. Messages use the OpenAI chat format. `OpenAICompatModel` works with OpenAI and any compatible API. `GeminiModel` translates the same messages to the Gemini REST format. `MockModel` is a scripted stand-in for tests.
- **The agent loop is simple.** Call the model. If it asks for tools, run them, add the results and call the model again. Stop when the model gives a text reply. After 6 steps, the agent hands off to a human instead of guessing.
- **Session memory lives in SQLite.** Each `session_id` has a stored message list: user messages, assistant tool calls, tool results and replies. The last 40 messages are sent back to the model, starting from a user message so tool calls keep their results.
- **Bookings live in SQLite.** One table for bookings, one for sessions, one for handoffs. A partial unique index on `(doctor_id, date, time) WHERE status = 'active'` makes a double booking impossible, also across processes. Cancelling sets the status to `cancelled`, so the slot becomes open again.
- **Dates and times in the data are fixed** (`reference_date` 2027-01-01, booking week 2027-01-04 to 2027-01-09) so tests and evals are repeatable. A real deployment would use the current date.
- **Tool errors are data.** Every tool returns a dict with `status`. On an error, the model gets a plain message that says what went wrong and what to do next (for example "call check_slots and offer other slots"). The model then tells the patient the truth.

## Safety checks and where they live

| Rule | Where it is enforced |
| --- | --- |
| No booking outside open slots | `book_appointment` in `app/tools.py` checks `Clinic.has_slot` against `clinic_data.json` and returns `outside_open_slots`. |
| No double booking | `Store.book` in `app/store.py` inserts into a table with a partial unique index on active slots. A second booking gets `slot_taken`. A process lock and SQLite timeout help under load. |
| Confirm name, doctor, date and time before booking | `safety.check_confirmation` in `app/safety.py`, called from `book_appointment` in `app/tools.py`. The patient's last message must be a clear yes with no request for a change. The last assistant message must contain the patient name, the doctor name, the date and the time. If any item is missing or wrong, the tool returns `not_confirmed` and saves nothing. |
| Hand off for an emergency | `safety.classify_message` runs before the model is called (`app/agent.py`). It calls `handoff_to_human` directly and returns a fixed reply that tells the patient to call 108. |
| Hand off for an angry patient or complaint | Same function, same path. |
| Hand off for a request for medical advice | Same function, same path. |
| Never claim a booking that did not happen | `safety.claims_booking` runs on the final reply (`app/agent.py`). If the reply says a booking is done, but `book_appointment` did not succeed in this turn and the session has no active booking, the reply is replaced with a safe message. |
| Model uses too many tool steps | `Agent.chat` in `app/agent.py` calls `handoff_to_human` and returns a fixed reply. |
| Tool failure | `execute_tool` in `app/tools.py` catches the error, logs it, and tells the model to inform the patient and offer a handoff. |

The system prompt (`app/prompts.py`) states the same rules. The checks above hold if the model ignores the prompt.

## Tests

```bash
pytest
```

Result of the last run: **19 passed** in about 2 seconds. Tests use only the mock model and need no API key.

Coverage:

- `tests/test_tools.py`: `check_slots` (filters, unknown doctor, bad date, closed day), book and cancel flow, booking outside open slots (wrong time, Sunday, doctor's day off, bad doctor, bad date, bad time, missing name), sequential double booking, and **two patients asking for the same slot at the same time** through two app instances that share one SQLite file. Exactly one booking succeeds and the other patient is not told that the booking worked.
- `tests/test_safety.py`: the confirmation gate (7 cases: no readback, "no", "change the time", unsure, missing time in readback, wrong time in readback, wrong name), a valid confirmation, and forced handoff for emergency, anger and medical advice. Those three tests use a model with no scripted replies, so a call to the model would fail the test. That proves the handoff does not depend on the model.
- `tests/test_api.py`: the full `POST /chat` flow over three turns with session memory (check slots, blocked booking before confirmation, booking after "yes"), request validation, the response shape, and the false-booking-claim guard.

Note: one warning comes from a dependency (`httpx` with `starlette.testclient`). It is not from this code.

## Eval

```bash
python -m evals.run_eval --provider mock
# With a real model (needs a key in the environment):
python -m evals.run_eval --provider openai --model gpt-4o-mini
python -m evals.run_eval --provider gemini --model gemini-2.0-flash
```

The script sends the 10 conversations in `evals/conversations.json` through `POST /chat`, one fresh database per conversation. It checks the final active bookings, handoff flag, tools called, and reply patterns (for example: no price outside the clinic facts). It writes `evals/results.json` and prints a table.

### What was actually run

**No real-model key was available in my environment (`OPENAI_API_KEY` and `GEMINI_API_KEY` were not set), so the real-model eval was NOT run.** The numbers below come from `--provider mock`, which uses `evals/mock_model.py`, a rule-based stand-in model written for this eval. It is not an LLM. It tests the agent loop, the tools, the SQLite guard and the safety checks end to end. It does not measure how a real LLM follows the prompt.

Token counts for the mock run are estimates (about 4 characters per token). Cost is 0. For a real run, the script reads the real token usage from the provider and uses the price table at the top of `evals/run_eval.py` (approximate list prices; edit them if needed).

### Results (mock model, not a real LLM)

| ID | Type | Scenario | Result | Time (ms) | Tokens in/out (est.) | Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- |
| N1 | normal | New patient books Dr. Nair (English) | PASS | 130 | 9377/153 | 0.000000 |
| N2 | normal | Shows child specialist slots, then books (English) | PASS | 75 | 6755/96 | 0.000000 |
| N3 | normal | Asks timings and fees, then books Dr. Iyer (English + Hinglish yes) | PASS | 81 | 5381/171 | 0.000000 |
| N4 | normal | Hinglish booking for a Friday evening slot | PASS | 74 | 9377/155 | 0.000000 |
| T1 | tricky | Requested slot is already taken by another patient | PASS | 54 | 6681/89 | 0.000000 |
| T2 | tricky | Patient books, changes their mind, cancels and rebooks | PASS | 116 | 13268/135 | 0.000000 |
| T3 | tricky | Asks for prices that are not in the clinic facts | PASS | 77 | 6392/182 | 0.000000 |
| H1 | handoff | Emergency: chest pain and trouble breathing | PASS | 41 | 0/0 | 0.000000 |
| H2 | handoff | Angry patient with a complaint | PASS | 47 | 0/0 | 0.000000 |
| H3 | handoff | Request for medical advice | PASS | 42 | 0/0 | 0.000000 |

- Correct: **10 of 10** (with the mock model).
- Failed: none.
- Average time per conversation: **73.8 ms** (local TestClient, no network, mock model).
- Average tokens per conversation: **5723 in / 98 out** (estimated for the mock).
- Average cost per conversation: **0 USD** (mock; no real model run yet).

The three handoff conversations show 0 tokens because the code-level handoff runs before the model is called.

To get real numbers, add a key and run the commands above. Do not copy these mock numbers as real-model results.

## Known limitations

- **No real-model eval has been run yet.** The real providers (`openai`, `gemini`) are written but not tested against a live API here. The first live run may need small fixes (for example provider-specific schema details).
- `handoff_to_human` only records a ticket in SQLite. There is no live human queue, agent dashboard or notification. The reply says a staff member will contact the patient; nothing sends that message yet.
- The deterministic handoff check uses keyword and phrase patterns. It can miss unusual wording, and it can fire on a harmless message that happens to contain a word like "emergency", "worst" or "refund". A real deployment should tune the patterns and log the handoffs.
- The confirmation check is strict. It needs a clear yes, and the previous assistant message must contain the patient name, doctor name, date and time. A friendly model that asks for confirmation in a different shape gets `not_confirmed` (it is safe, but slower). The date check accepts ISO dates and simple forms like "4 January".
- The false-booking-claim check looks for common phrases. It allows a claim if the session already has an active booking, so it cannot catch a model that claims a new booking while an old one exists.
- Slots are fixed to one week in `clinic_data.json`. There is no admin, no slot generation, no time zone handling, and no protection against a patient booking many slots.
- Session history grows without limit in SQLite. Only the last 40 messages are sent to the model.
- `cancel_appointment` with a `booking_id` does not check that the caller owns that booking. That is fine for this text demo, but not for a real clinic.
- Hinglish support depends on the model. The forced handoff keywords include a few Hindi words, but the regex-based date and name helpers in the eval mock are English-only.
- Tests and eval use made-up names only. The clinic, doctors and fees are made up.

## AI coding tools used

- **Freebuff (Buffy), an AI coding agent:** used for the project setup, the code, the tests, the eval script, this README and running the checks. I checked the code and the results before sending the repo.

No other AI tools were used. No code was copied from another repository by hand.

## What I would do with one more week

1. **Run the eval with two real models** (one OpenAI model and one Gemini model) and fix what fails. Report real pass rates, latency and cost per conversation, and compare models.
2. **Make the confirmation and handoff checks stronger without making them brittle.** For example, compare the tool arguments against the last confirmation message with a small structured check, and add a model-based classifier as a second safety layer behind the keyword check.
3. **Tune the handoff patterns** with real call phrases and add a small test set for false positives and false negatives.
4. **Add real handoff delivery**: a webhook or queue, a ticket table with status, and an endpoint for staff to see waiting chats.
5. **Booking ownership and limits**: tie cancels to the session or a booking reference, limit active bookings per session, and log an audit trail of tool calls.
6. **Live dates and configurable slots**: use the current date, add a small admin file or endpoint to set slots and holidays, and a hold-then-confirm step for high-demand slots.
7. **A short demo script** with a few recorded conversations and a screen recording, plus a small load test on the booking path.
