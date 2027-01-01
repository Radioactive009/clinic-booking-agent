"""FastAPI app. Run with: uvicorn app.main:app --reload"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .agent import Agent
from .clinic import Clinic
from .models import Model, build_model
from .store import Store

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "clinic.db"


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128, description="Same id keeps the chat memory.")
    message: str = Field(..., min_length=1, max_length=4000, description="The patient's message.")


class ToolCallRecord(BaseModel):
    name: str
    input: dict
    result: dict


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    tools_called: list[ToolCallRecord]
    handoff: bool


def create_app(
    model: Model | None = None,
    db_path: str | Path | None = None,
    clinic_path: str | Path | None = None,
) -> FastAPI:
    clinic = Clinic(clinic_path)
    store = Store(db_path or os.environ.get("DB_PATH") or DEFAULT_DB_PATH)
    agent = Agent(clinic, store, model or build_model())

    app = FastAPI(title="Clinic Booking Agent", version="1.0.0")
    app.state.agent = agent
    app.state.store = store
    app.state.clinic = clinic

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": agent.model.name}

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        session_id = request.session_id.strip()
        message = request.message.strip()
        if not session_id:
            raise HTTPException(status_code=422, detail="session_id must not be blank")
        if not message:
            raise HTTPException(status_code=422, detail="message must not be blank")
        result = agent.chat(session_id, message)
        return ChatResponse(
            session_id=session_id,
            reply=result.reply,
            tools_called=[
                ToolCallRecord(name=item["name"], input=item["input"], result=item["result"])
                for item in result.tools_called
            ],
            handoff=result.handoff,
        )

    return app


app = create_app()
