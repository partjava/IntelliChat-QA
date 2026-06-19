"""FastAPI 入口，提供聊天接口。"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app import DialogManager

app = FastAPI(title="Multilingual Chatbot API", version="1.0.0")
dialog_sessions: dict[str, DialogManager] = {}


class ChatRequest(BaseModel):
    session_id: str = Field(default="default", description="用于区分用户会话")
    message: str = Field(..., min_length=1, description="用户输入")


class ChatResponse(BaseModel):
    reply: str
    language: str
    sentiment: dict
    source: str
    faq: dict | None
    history: list[dict[str, str]]
    tokens: list[str]
    candidates: list[dict]
    pipeline: list[dict]


def get_manager(session_id: str) -> DialogManager:
    if session_id not in dialog_sessions:
        dialog_sessions[session_id] = DialogManager()
    return dialog_sessions[session_id]


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    manager = get_manager(payload.session_id)
    result = manager.chat(payload.message)
    return ChatResponse(**result)


@app.post("/reset")
def reset(session_id: str = "default"):
    manager = get_manager(session_id)
    manager.reset()
    return {"status": "ok", "message": "session reset"}

