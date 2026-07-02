from typing import Literal, Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.agent import run_agent_turn

app = FastAPI(title="SHL Assessment Recommender")

MAX_TURNS = 8


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation] = Field(default_factory=list)
    end_of_conversation: bool = False


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    history = [m.model_dump() for m in req.messages]

    # Hard cap: never let a runaway conversation exceed the turn limit.
    # If we're at/over the cap, force a graceful close instead of continuing.
    if len(history) >= MAX_TURNS:
        result = run_agent_turn(history)
        return ChatResponse(
            reply=result.reply
            if result.recommendations
            else "We've reached the end of this conversation — based on what you've shared, "
            "here's my best shortlist so far.",
            recommendations=result.recommendations,
            end_of_conversation=True,
        )

    result = run_agent_turn(history)
    return ChatResponse(
        reply=result.reply,
        recommendations=result.recommendations,
        end_of_conversation=result.end_of_conversation,
    )
