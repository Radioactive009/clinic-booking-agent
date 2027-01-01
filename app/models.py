"""Provider-agnostic model layer.

Messages use the OpenAI chat format:
  {"role": "system" | "user" | "assistant" | "tool", "content": str, ...}
An assistant message may carry "tool_calls" in OpenAI format; a tool message
carries "tool_call_id" and "name".

Providers: MockModel (tests and offline eval), OpenAICompatModel (any
OpenAI-compatible API) and GeminiModel (Google Gemini REST API).
"""
from __future__ import annotations

import json
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Mapping, Protocol

import httpx


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class ModelResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


class Model(Protocol):
    name: str

    def generate(self, messages: list[dict], tools: list[dict]) -> ModelResponse: ...


def estimate_usage(messages: list[dict], completion_text: str) -> Usage:
    """Rough token estimate (about 4 characters per token). Used by the mock only."""
    prompt_chars = sum(len(json.dumps(message, default=str)) for message in messages)
    return Usage(prompt_tokens=prompt_chars // 4, completion_tokens=len(completion_text) // 4)


class MockModel:
    """Scripted stand-in for a real LLM.

    `responses` is a queue of ModelResponse objects (or callables that build one).
    When the queue is empty, `default_text` is returned, or an error is raised.
    """

    def __init__(
        self,
        responses: list[ModelResponse | Callable[[list[dict], list[dict]], ModelResponse]] | None = None,
        default_text: str | None = None,
    ):
        self.name = "mock"
        self._responses = deque(responses or [])
        self.default_text = default_text

    def generate(self, messages: list[dict], tools: list[dict]) -> ModelResponse:
        if self._responses:
            item = self._responses.popleft()
        elif self.default_text is not None:
            return ModelResponse(
                text=self.default_text, usage=estimate_usage(messages, self.default_text)
            )
        else:
            raise RuntimeError("MockModel ran out of scripted responses")
        response = item(messages, tools) if callable(item) else item
        if response.usage.prompt_tokens == 0 and response.usage.completion_tokens == 0:
            response.usage = estimate_usage(messages, response.text)
        return response


class OpenAICompatModel:
    """Any OpenAI-compatible /chat/completions API (OpenAI, OpenRouter, Groq, Ollama...)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
    ):
        self.name = model
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def generate(self, messages: list[dict], tools: list[dict]) -> ModelResponse:
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": [{"type": "function", "function": spec} for spec in tools],
            "tool_choice": "auto",
            "temperature": 0,
        }
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=self.timeout,
        )
        if response.status_code >= 400:
            raise RuntimeError(f"Model API error {response.status_code}: {response.text[:500]}")
        data = response.json()
        message = data["choices"][0]["message"]
        tool_calls = []
        for raw in message.get("tool_calls") or []:
            function = raw["function"]
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError:
                arguments = {}
            tool_calls.append(
                ToolCall(id=raw.get("id") or f"call_{len(tool_calls)}", name=function["name"], arguments=arguments)
            )
        usage = data.get("usage") or {}
        return ModelResponse(
            text=message.get("content") or "",
            tool_calls=tool_calls,
            usage=Usage(
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
            ),
        )


def _gemini_contents(messages: list[dict]) -> list[dict]:
    contents: list[dict] = []

    def add(role: str, parts: list[dict]) -> None:
        if not parts:
            return
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": role, "parts": parts})

    for message in messages:
        role = message.get("role")
        if role == "system":
            continue
        if role == "user":
            add("user", [{"text": message.get("content") or ""}])
        elif role == "assistant":
            parts: list[dict] = []
            if message.get("content"):
                parts.append({"text": message["content"]})
            for call in message.get("tool_calls") or []:
                function = call["function"]
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments or "{}")
                    except json.JSONDecodeError:
                        arguments = {}
                parts.append({"functionCall": {"name": function["name"], "args": arguments or {}}})
            add("model", parts)
        elif role == "tool":
            try:
                result = json.loads(message.get("content") or "{}")
            except json.JSONDecodeError:
                result = {"result": message.get("content") or ""}
            if not isinstance(result, dict):
                result = {"result": result}
            add(
                "user",
                [{"functionResponse": {"name": message.get("name") or "tool", "response": result}}],
            )
    return contents


class GeminiModel:
    """Google Gemini via the REST API. Needs GEMINI_API_KEY."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout: float = 60.0,
    ):
        self.name = model
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def generate(self, messages: list[dict], tools: list[dict]) -> ModelResponse:
        system_text = "\n\n".join(m["content"] for m in messages if m.get("role") == "system")
        payload: dict = {
            "contents": _gemini_contents(messages),
            "tools": [{"functionDeclarations": tools}],
            "generationConfig": {"temperature": 0},
        }
        if system_text:
            payload["systemInstruction"] = {"parts": [{"text": system_text}]}
        response = httpx.post(
            f"{self.base_url}/models/{self.model}:generateContent",
            headers={"x-goog-api-key": self.api_key},
            json=payload,
            timeout=self.timeout,
        )
        if response.status_code >= 400:
            raise RuntimeError(f"Gemini API error {response.status_code}: {response.text[:500]}")
        data = response.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError("Gemini returned no candidates (the reply may have been blocked).")
        parts = candidates[0].get("content", {}).get("parts", [])
        texts: list[str] = []
        tool_calls: list[ToolCall] = []
        for part in parts:
            if "text" in part:
                texts.append(part["text"])
            elif "functionCall" in part:
                call = part["functionCall"]
                tool_calls.append(
                    ToolCall(
                        id=f"gemini_call_{len(tool_calls)}",
                        name=call["name"],
                        arguments=call.get("args") or {},
                    )
                )
        usage = data.get("usageMetadata") or {}
        return ModelResponse(
            text="".join(texts).strip(),
            tool_calls=tool_calls,
            usage=Usage(
                prompt_tokens=usage.get("promptTokenCount", 0),
                completion_tokens=usage.get("candidatesTokenCount", 0),
            ),
        )


def build_model(env: Mapping[str, str] | None = None) -> Model:
    """Build a model from environment variables. See .env.example."""
    env = os.environ if env is None else env
    provider = (env.get("MODEL_PROVIDER") or "").strip().lower()
    if not provider:
        if env.get("OPENAI_API_KEY"):
            provider = "openai"
        elif env.get("GEMINI_API_KEY"):
            provider = "gemini"
        else:
            provider = "mock"

    if provider == "mock":
        return MockModel(
            default_text="The mock model is active. Set MODEL_PROVIDER and an API key to use a real model."
        )
    if provider == "openai":
        api_key = env.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("MODEL_PROVIDER=openai needs OPENAI_API_KEY")
        return OpenAICompatModel(
            api_key=api_key,
            model=env.get("MODEL_NAME") or "gpt-4o-mini",
            base_url=env.get("OPENAI_BASE_URL") or "https://api.openai.com/v1",
        )
    if provider == "gemini":
        api_key = env.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("MODEL_PROVIDER=gemini needs GEMINI_API_KEY")
        return GeminiModel(
            api_key=api_key,
            model=env.get("MODEL_NAME") or "gemini-2.0-flash",
            base_url=env.get("GEMINI_BASE_URL") or "https://generativelanguage.googleapis.com/v1beta",
        )
    raise RuntimeError(f"Unknown MODEL_PROVIDER={provider!r}. Use mock, openai or gemini.")
