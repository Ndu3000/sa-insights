"""HTTP surface for the chatbot.

Deliberately a thin FastAPI app over ``agent.Agent``: the interesting logic is
already covered by Python tests, so this file only does transport — parse,
call, serialise — and cannot quietly become the place where business rules live.

Why FastAPI and not the AG-UI protocol directly
-----------------------------------------------
AG-UI is the right wire format for a CopilotKit frontend, and it is what the
frontend will speak. But the protocol adapter is a translation layer, and
translation layers get rewritten. Keeping the domain endpoint plain means the
backend stays useful to a Streamlit tab, a curl call and a future frontend
alike, and the AG-UI adapter sits on top of something stable.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .. import analytics, tracking
from .agent import Agent, Session
from . import llm, present, tools


def _make_agent() -> Agent:
    """Build the agent, enabling the language model only if a key is present.

    Passing the phraser as a callback (rather than having the agent import it)
    keeps ``agent.py`` free of any network dependency: with no key the agent is
    fully deterministic, and the same code path is exercised either way.
    """
    if llm.available():
        print(f"chat: using {llm.DEFAULT_MODEL} for phrasing")
        return Agent(llm=llm.phrase)
    print("chat: no GEMINI_API_KEY; using the deterministic composer")
    return Agent()


# One process-wide agent, so the graph is built once rather than per request.
_AGENT = _make_agent()

# Sessions are keyed by a client-supplied id. In-memory and bounded: this is a
# public, unauthenticated demo endpoint, so durable conversation storage would be
# a liability rather than a feature.
_SESSIONS: dict[str, Session] = {}
_MAX_SESSIONS = 500


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    session_id: str = Field(default="anonymous", max_length=80)


class CitationModel(BaseModel):
    series_key: str
    label: str
    period: str
    value: float | None = None
    source: str
    detail: str = ""


class CitationItemModel(BaseModel):
    source: str
    source_label: str
    period: str
    value: float | None = None
    value_text: str
    detail: str = ""


class CitationGroupModel(BaseModel):
    series_key: str
    label: str
    items: list[CitationItemModel]


class VerificationModel(BaseModel):
    state: str
    headline: str
    detail: str
    figures: int


class AskResponse(BaseModel):
    kind: str
    text: str
    confidence: float
    follow_up: str | None = None
    citations: list[CitationModel] = []
    unverified_numbers: list[float] = []
    evidence_series: list[str] = []
    # Added for front ends: the same grouping and verification wording the
    # Streamlit tab shows, computed once in `present` so they cannot drift. Both
    # are additive, so existing clients that ignore them keep working.
    citation_groups: list[CitationGroupModel] = []
    verification: VerificationModel | None = None


app = FastAPI(
    title="SA Insights chat",
    description="Ask questions about South African macroeconomic data.",
    version="1.0.0",
)

# The dashboard and the chat UI are served from different origins when deployed
# (Streamlit on one host, the chat frontend on another), so CORS is required for
# the browser to call this at all.
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("SA_CHAT_ORIGINS", "*").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _session(session_id: str) -> Session:
    if session_id not in _SESSIONS:
        # Evict the oldest when full. A demo endpoint accumulating sessions
        # forever is a slow memory leak; insertion order makes the oldest first.
        if len(_SESSIONS) >= _MAX_SESSIONS:
            _SESSIONS.pop(next(iter(_SESSIONS)), None)
        _SESSIONS[session_id] = Session()
    return _SESSIONS[session_id]


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness plus a real warehouse check.

    Reports whether the warehouse is readable, because a 200 from the process
    says nothing about whether answers can be produced — the same
    "configured versus working" distinction that made the MLflow chip lie.
    """
    try:
        summary = tools.data_freshness()
        totals = summary.get("totals") or {}
        return {
            "status": "ok",
            "series": totals.get("series"),
            "observations": totals.get("observations"),
            "last_updated": str(totals.get("last_updated")),
        }
    except Exception as exc:  # noqa: BLE001 - health must always answer
        return {"status": "degraded", "error": str(exc)}


@app.get("/series")
def series(category: str | None = None) -> dict[str, Any]:
    """The catalogue, so a UI can show what is askable."""
    return {
        "categories": tools.categories(),
        "series": [
            {
                "key": s.key,
                "label": s.label,
                "category": s.category,
                "unit": s.unit,
                "last_period": s.last_period,
            }
            for s in tools.list_series(category)
        ],
    }


@app.get("/suggestions")
def suggestions(has_history: bool = False) -> dict[str, list[str]]:
    """Questions worth offering as one-click chips.

    Served by the backend rather than hardcoded in each front end so the chips
    stay in step with the test suite that proves every one of them is answerable.
    """
    return {"suggestions": present.suggestions(has_history)}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """Answer a question, or explain what is missing.

    Never raises for a bad question: "I cannot answer that" is a valid response
    and must reach the user as one, not as a 500.
    """
    started = time.perf_counter()
    answer = _AGENT.ask(request.question, _session(request.session_id))
    elapsed_ms = (time.perf_counter() - started) * 1000

    # Tracking is best-effort and must never delay or fail an answer, so it is
    # fire-and-forget on a daemon thread. `log_chat_turn` already swallows its
    # own errors; the thread is about latency, not safety.
    threading.Thread(
        target=tracking.log_chat_turn,
        kwargs={
            "question": request.question,
            "answer": answer,
            "latency_ms": elapsed_ms,
            "phrasing": llm.DEFAULT_MODEL if llm.available() else "deterministic",
            "session_id": request.session_id,
        },
        daemon=True,
    ).start()

    # Visitor analytics: count unique chatters without storing what they asked.
    # Deliberately synchronous, unlike MLflow: Modal freezes the container the
    # moment the response is returned, which kills a daemon thread before its
    # POST completes. A single capture is one short HTTP call (3s timeout) and
    # never raises, so it cannot fail the answer — only add a little latency.
    analytics.log_chat_turn(
        session_id=request.session_id,
        kind=answer.kind,
        latency_ms=elapsed_ms,
        grounded=bool(answer.evidence_series),
    )

    payload = answer.as_dict()
    payload["citation_groups"] = [
        present.group_to_dict(group)
        for group in present.group_citations(payload["citations"])
    ]
    payload["verification"] = present.verification_to_dict(present.verification(answer))
    return AskResponse(**payload)


@app.post("/reset")
def reset(request: AskRequest) -> dict[str, str]:
    """Forget the conversation, so a follow-up does not inherit old context."""
    _SESSIONS.pop(request.session_id, None)
    return {"status": "cleared"}
