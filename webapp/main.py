"""
FastAPI server for the Biofloc RAG web portal — Phase A.

Endpoints:
    GET  /              - serves the chat UI
    GET  /modes         - lists the three regimes
    GET  /greeting      - greeting text for a given mode
    POST /chat          - one user turn -> assistant reply + tier + sources
    POST /reset         - clear a session
    GET  /static/*      - frontend assets

Phase A scope (per WEB_PORTAL_ARCHITECTURE.md):
    - In-memory session store (a plain dict, lost on restart)
    - LLM backend pinned to env var LLM_BACKEND (default "deepseek")
    - No rate limiting, no auth, no persistence

Run:
    uvicorn webapp.main:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import os
import sys
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Depends, Request, Response
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

# Ensure the project root is on sys.path so `import rag_query` etc. work
# regardless of where uvicorn was launched from.
_PARENT = Path(__file__).resolve().parent.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))

from webapp.handlers import (
    new_web_session,
    startup_turn,
    troubleshoot_turn,
    maintenance_turn,
    startup_regenerate,
    troubleshoot_regenerate,
    maintenance_regenerate,
    restore_snapshot,
    _reset_mode_state_after_truncation,
    _sources_preview,
    summarize_conversation_for_mode_switch,
    CancelledTurn,
    SKIP_TIER,
    CITE_AUDIT,
)
from webapp import db, auth, conversations as conv_mod
from webapp.auth import User, current_user_optional, require_user

import rag_startup as startup_mod
import troubleshoot as ts_mod
import rag_maintenance as maint_mod
import llm_backends


# ============================================================
# Configuration
# ============================================================

LLM_BACKEND_DEFAULT = os.getenv("LLM_BACKEND", "deepseek")
if LLM_BACKEND_DEFAULT not in llm_backends.MODELS:
    # Fall back if env var names something unknown — don't crash the server
    LLM_BACKEND_DEFAULT = "deepseek"
STATIC_DIR = Path(__file__).resolve().parent / "static"

# In-memory session store. Keyed by UUID. Lost on process restart — Phase B
# will migrate this to SQLite.
SESSIONS: dict[str, dict] = {}

# Per-session cancellation events. Created lazily at the start of each
# /chat / /edit_retry / /retry call, cleared before the turn runs, set
# by POST /cancel when the user clicks stop. Turn handlers check this
# event at every stage boundary and raise CancelledTurn if it's set —
# we then short-circuit out of the request without persisting.
CANCEL_EVENTS: dict[str, asyncio.Event] = {}


def _cancel_event_for(sid: str) -> asyncio.Event:
    """Get-or-create the asyncio.Event keyed by session_id."""
    ev = CANCEL_EVENTS.get(sid)
    if ev is None:
        ev = asyncio.Event()
        CANCEL_EVENTS[sid] = ev
    return ev


def _arm_cancel(sid: str, session: dict) -> asyncio.Event:
    """Reset (or create) the cancel event for sid and attach it to the
    session dict so turn handlers can poll it. Returns the event."""
    ev = _cancel_event_for(sid)
    ev.clear()
    session["_cancel_event"] = ev
    return ev


def _disarm_cancel(sid: str, session: dict) -> None:
    """Detach the cancel event from the session and remove it from the
    registry. Called on normal completion / exception in the handler's
    finally block."""
    session.pop("_cancel_event", None)
    CANCEL_EVENTS.pop(sid, None)


CITE_AUDIT_FILE = Path(os.environ.get(
    "BFGPT_CITE_AUDIT_FILE", str(_PARENT / "benchmark" / "citation_audit.jsonl")))


def _ablation_call(session: dict, mode: str, fn, *args, **kwargs):
    """Run one turn handler with the session's benchmark ablation flags.

    Normal sessions carry neither flag, so this is a plain call for real users.
    """
    import json
    skip_tok = SKIP_TIER.set(bool(session.get("_skip_tier")))
    audit_tok = CITE_AUDIT.set([] if session.get("_audit_tag") else None)
    try:
        return fn(*args, **kwargs)
    finally:
        records = CITE_AUDIT.get()
        CITE_AUDIT.reset(audit_tok)
        SKIP_TIER.reset(skip_tok)
        if records:
            CITE_AUDIT_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(CITE_AUDIT_FILE, "a", encoding="utf-8") as f:
                for i, rec in enumerate(records):
                    f.write(json.dumps({"tag": session.get("_audit_tag"), "mode": mode,
                                        "turn": len(session.get("history", [])), "check": i,
                                        **rec}, ensure_ascii=False) + "\n")

MODE_LABELS = [
    {"id": "startup",
     "label": "Startup",
     "description": "Plan a new BFT system or fish-free reactor."},
    {"id": "maintenance",
     "label": "Day-to-day maintenance",
     "description": "Operational advice for a running biofloc system."},
    {"id": "troubleshoot",
     "label": "Troubleshooting",
     "description": "Diagnose a problem in an active system."},
]


# ============================================================
# Models
# ============================================================

class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    mode: str
    message: str
    urgent: bool = False    # only honored in troubleshoot mode
    # Direct-answer mode: skip the multi-turn clarifying-question intake and
    # answer straight from the corpus on the first turn (retrieval + citations
    # + evidence tier are unchanged). Default False => the normal intake flow
    # runs for every user; only an explicit caller (e.g. the benchmark's
    # "rawcorpus" arm) opts in.
    skip_intake: bool = False
    # Benchmark-only ablations (default off). skip_tier: answer with one fixed
    # tier prompt and no evidence-based refusal or tier label. audit_tag: log the
    # answer text before and after citation checking to BFGPT_CITE_AUDIT_FILE.
    # Both are remembered on the session so /continue_in_mode keeps them.
    skip_tier: bool = False
    audit_tag: Optional[str] = None
    model: Optional[str] = None    # None => server default (env LLM_BACKEND)
    # If the user is signed in and the chat is being persisted under a
    # specific conversation, this is its id. None on the first turn of
    # a brand-new conversation; the server allocates one and returns it.
    conversation_id: Optional[int] = None
    # When the user clicks "Switch to <mode>" on an OUT_OF_SCOPE
    # suggestion, the frontend asks /switch_mode_summary for a 1-2
    # sentence summary of the prior chat and passes it here so the new
    # mode's LLM has the context (species, system details, intent)
    # without replaying the full prior history.
    prior_context: Optional[str] = None
    # When the user clicked the Switch button, this is the mode they
    # were in BEFORE the switch. Persisted in the new session as
    # `_switched_from_mode` so the scope classifier in the target
    # mode can't bounce them right back (anti-ping-pong guard).
    source_mode: Optional[str] = None


class SignupRequest(BaseModel):
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


class CreateConversationRequest(BaseModel):
    mode: str


class RenameConversationRequest(BaseModel):
    title: str


class Source(BaseModel):
    index: int
    rerank_score: float
    doi: str
    preview: str
    # Full chunk text (capped at 5000 chars) — rendered when the user
    # clicks the per-source disclosure triangle in the sources panel.
    text: str = ""
    # "research_paper" (default) or "expert_guide" (Avnimelech textbook).
    # The UI renders these differently: papers get a clickable DOI link;
    # expert chunks get a plain-text "Avnimelech (2015)…" label.
    source_type: str = "research_paper"
    section: str = "body"    # "abstract" or "body"
    # Verbatim quotes the LLM provided alongside its [n] citations that
    # were successfully substring-matched against this chunk's text.
    # Empty list means either the LLM didn't cite this chunk with a
    # quote, or the quote failed verification.
    verified_quotes: list[str] = []


class ChatResponse(BaseModel):
    session_id: str
    mode: str
    reply: str
    tier: Optional[str] = None
    phase: Optional[str] = None
    sources: list[Source] = []
    # Retrieved chunks the LLM did NOT cite. Surfaced so the user can see
    # what was retrieved even when the LLM's citation discipline chose to
    # cite zero or few chunks — transparency to avoid the "STRONG tier
    # but no visible sources" confusion.
    retrieved_not_cited: list[Source] = []
    # When signed in, this is the conversation row's primary key. The
    # frontend stores it so subsequent turns are appended to the same
    # row. None means "anonymous turn, not persisted".
    conversation_id: Optional[int] = None
    # Set when the LLM detected the user's question is out of scope for
    # the current mode and suggests switching to this mode. The frontend
    # renders a "Switch to <mode>" button. None means stay in current mode.
    suggested_mode: Optional[str] = None


class ResetRequest(BaseModel):
    session_id: str


class SwitchModeSummaryRequest(BaseModel):
    session_id: str


class CancelRequest(BaseModel):
    session_id: str


class ContinueRequest(BaseModel):
    """Body for POST /continue_in_mode. The user clicked the
    'Continue in <current mode>' button on an OUT_OF_SCOPE reply.
    """
    session_id: str
    conversation_id: Optional[int] = None
    message: str
    model: Optional[str] = None


class RetryRequest(BaseModel):
    session_id: str
    model: Optional[str] = None    # None => server default
    conversation_id: Optional[int] = None


class EditRetryRequest(BaseModel):
    session_id: str
    new_message: str
    model: Optional[str] = None
    urgent: bool = False    # only honored in troubleshoot mode
    conversation_id: Optional[int] = None
    # 0-indexed position of the user message being edited within
    # this conversation's user-message sequence. None or
    # last-position → existing single-turn rewind. Earlier
    # positions → multi-turn rewind: drop subsequent turns from
    # history + DB before the re-run.
    user_msg_position: Optional[int] = None


# ============================================================
# App
# ============================================================

app = FastAPI(title="Biofloc GPT", version="0.2.0")

# Initialize the SQLite database (users + conversations + messages tables)
# on import. Idempotent — safe across reloads.
db.init_db()


@app.get("/")
async def serve_root():
    # During rapid prototype iteration, stale cached copies of
    # index.html caused multi-revision sync issues (e.g. a Switch
    # button that never showed up because the cached append() signature
    # was the old 5-arg version). Force every page load to fetch the
    # fresh HTML so frontend changes take effect without a manual
    # hard-reload. Static assets under /static/* still cache normally
    # since the inline JS we control lives in index.html itself.
    response = FileResponse(STATIC_DIR / "index.html")
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


# ============================================================
# AUTH
# ============================================================


def _user_payload(user: User) -> dict:
    return {"id": user.id, "email": user.email}


@app.post("/auth/signup")
async def signup(req: SignupRequest):
    """Create a new account WITHOUT auto-logging the user in.

    The user must explicitly sign in afterward — this is a deliberate
    UX choice that lets the user verify their password was typed
    correctly, and avoids the surprise of being silently logged in by
    the signup form.
    """
    user = auth.create_user(req.email, req.password)
    return {"user": _user_payload(user)}


@app.post("/auth/login")
async def login(req: LoginRequest, response: Response):
    user = auth.authenticate(req.email, req.password)
    if user is None:
        # Generic message — don't leak whether the email exists.
        raise HTTPException(401, "Invalid email or password.")
    token = auth.create_auth_session(user.id)
    auth.set_auth_cookie(response, token)
    return {"user": _user_payload(user)}


@app.post("/auth/logout")
async def logout(request: Request, response: Response):
    token = request.cookies.get(auth.COOKIE_NAME)
    if token:
        auth.delete_auth_session(token)
    auth.clear_auth_cookie(response)
    return {"ok": True}


@app.get("/auth/me")
async def me(user: Optional[User] = Depends(current_user_optional)):
    if user is None:
        raise HTTPException(401, "Not signed in")
    return {"user": _user_payload(user)}


# ============================================================
# CONVERSATIONS
# ============================================================


@app.get("/conversations")
async def list_conversations_route(user: User = Depends(require_user)):
    return {"conversations": conv_mod.list_conversations(user.id)}


@app.post("/conversations")
async def create_conversation_route(
    req: CreateConversationRequest,
    user: User = Depends(require_user),
):
    if req.mode not in {"startup", "maintenance", "troubleshoot"}:
        raise HTTPException(400, f"Unknown mode: {req.mode}")
    conv_id = conv_mod.create_conversation(user.id, req.mode)
    return {"id": conv_id, "mode": req.mode}


@app.get("/conversations/{conv_id}")
async def get_conversation_route(
    conv_id: int,
    user: User = Depends(require_user),
):
    conv = conv_mod.fetch_conversation(conv_id, user.id)
    if conv is None:
        raise HTTPException(404, "Conversation not found")
    messages = conv_mod.fetch_messages(conv_id)
    # Rehydrate session state and reseed an in-memory session under a
    # fresh session_id so subsequent /chat calls continue smoothly.
    session = conv_mod.load_conversation_state(conv["session_state"], conv["mode"])
    sid = str(uuid.uuid4())
    SESSIONS[sid] = session
    return {
        "id": conv["id"],
        "mode": conv["mode"],
        "title": conv["title"],
        "created_at": conv["created_at"],
        "updated_at": conv["updated_at"],
        "messages": messages,
        "session_id": sid,
    }


@app.patch("/conversations/{conv_id}")
async def rename_conversation_route(
    conv_id: int,
    req: RenameConversationRequest,
    user: User = Depends(require_user),
):
    ok = conv_mod.rename_conversation(conv_id, user.id, req.title)
    if not ok:
        raise HTTPException(404, "Conversation not found")
    return {"ok": True}


@app.delete("/conversations/{conv_id}")
async def delete_conversation_route(
    conv_id: int,
    user: User = Depends(require_user),
):
    ok = conv_mod.delete_conversation(conv_id, user.id)
    if not ok:
        raise HTTPException(404, "Conversation not found")
    return {"ok": True}


@app.get("/modes")
async def list_modes():
    return {"modes": MODE_LABELS, "backend": LLM_BACKEND_DEFAULT}


@app.get("/models")
async def list_models():
    """Available LLM backends. The web UI populates its dropdown from this."""
    items = []
    for name, spec in llm_backends.MODELS.items():
        items.append({
            "id": name,
            "provider": spec.get("provider"),
            "model_id": spec.get("model_id"),
        })
    return {"models": items, "default": LLM_BACKEND_DEFAULT}


_GREETING_INTRO = (
    "Hello — I'm your BFT decision-support assistant, grounded in the "
    "peer-reviewed biofloc literature."
)

_GREETING_BY_MODE = {
    "startup": {
        "purpose": "Plan a new BFT system or fish-free reactor.",
        "kickoff": (
            "I support two kinds of startup:\n\n"
            "  (A) Production startup — a full BFT system to raise fish or shrimp.\n"
            "  (B) Reactor startup — a fish-free biofloc maturation system "
            "(e.g. for inoculum, research, or training).\n\n"
            "Which best matches what you're trying to plan? If you're not sure, "
            "just describe what you have in mind and I'll help you classify it."
        ),
    },
    "maintenance": {
        "purpose": "Day-to-day operational advice for a running biofloc system.",
        "kickoff": (
            "This regime handles routine questions (dosing decisions, water-"
            "quality interpretation, feeding adjustments). I'll capture your "
            "system state once and then answer follow-up questions against it.\n\n"
            "Tell me about your system to begin — anything you already know "
            "(species, volume, current water-quality readings, feed rate, days "
            "into cycle) helps me skip questions. I'll ask for anything missing."
        ),
    },
    "troubleshoot": {
        "purpose": "Differential diagnosis for a problem in an active biofloc system.",
        "kickoff": (
            "I'll work as a careful diagnostician — symptoms first, then "
            "system context, then a ranked differential with confirmatory tests.\n\n"
            "What are you seeing? Be as specific as you can about water appearance, "
            "smell, animal behavior, and any measurements. When did it start?"
        ),
    },
}


def _format_greeting(mode: str) -> str:
    """Unified greeting template. All three modes share the same shape:
    1) intro line, 2) mode label + purpose, 3) mode-specific kickoff."""
    spec = _GREETING_BY_MODE.get(mode)
    if spec is None:
        return _GREETING_INTRO
    label = {
        "startup": "Startup",
        "maintenance": "Day-to-day maintenance",
        "troubleshoot": "Troubleshooting",
    }[mode]
    return (
        f"{_GREETING_INTRO}\n\n"
        f"**Mode:** {label} — {spec['purpose']}\n\n"
        f"{spec['kickoff']}"
    )


@app.get("/greeting")
async def greeting(mode: str):
    if mode not in _GREETING_BY_MODE:
        raise HTTPException(400, f"Unknown mode: {mode}")
    return {"mode": mode, "greeting": _format_greeting(mode)}


@app.post("/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    user: Optional[User] = Depends(current_user_optional),
):
    if req.mode not in {"startup", "maintenance", "troubleshoot"}:
        raise HTTPException(400, f"Unknown mode: {req.mode}")
    if not req.message.strip():
        raise HTTPException(400, "Message cannot be empty.")

    # Resolve which LLM to use for this turn. Frontend may send `model`;
    # otherwise fall back to the env-var default. Unknown names are rejected
    # so we don't blow up inside generate().
    model = req.model or LLM_BACKEND_DEFAULT
    if model not in llm_backends.MODELS:
        raise HTTPException(400, f"Unknown model: {model}")

    # Get-or-create session. If the mode in the request differs from the
    # session's stored mode (user switched dropdown), reset the session
    # rather than mixing histories. Model changes do NOT reset the session.
    sid = req.session_id
    if sid and sid in SESSIONS and SESSIONS[sid].get("mode") == req.mode:
        session = SESSIONS[sid]
    else:
        sid = str(uuid.uuid4())
        session = new_web_session(req.mode)
        SESSIONS[sid] = session

    # Arm the per-session cancel event so the turn handler can short
    # -circuit out at any stage boundary if POST /cancel fires.
    _arm_cancel(sid, session)

    # Prior-context injection: when the user clicks "Switch to <mode>"
    # on an OUT_OF_SCOPE suggestion, the frontend forwards a 1-2 sentence
    # summary of the prior conversation. Inject it as a synthetic
    # preceding assistant turn so the new mode's LLM sees the context
    # without replaying the entire prior history. Only inject on a
    # brand-new (empty-history) session — subsequent turns don't need it.
    if (req.prior_context
            and req.prior_context.strip()
            and req.prior_context.strip().upper() != "NONE"
            and not session.get("history")):
        session["history"].append({
            "role": "assistant",
            "content": (
                f"(Context the user shared earlier: {req.prior_context.strip()}. "
                f"The user has now explicitly switched into THIS mode and wants "
                f"their next question answered here. Do not emit OUT_OF_SCOPE "
                f"on this turn — answer using this mode's capabilities, even if "
                f"the fit is imperfect.)"
            ),
        })
        # Hard guard: the turn handler will pop this flag and skip its
        # OUT_OF_SCOPE redirect for this one turn. Without this, an LLM
        # that ignores the prompt directive can still re-bounce the user
        # and suppress persistence.
        session["_suppress_oos_once"] = True
        # Anti-ping-pong: remember the source mode so the scope check
        # in this new mode can't bounce the user right back if the
        # classifier verdict flips on borderline questions. Persists
        # for the lifetime of this session.
        if req.source_mode:
            session["_switched_from_mode"] = req.source_mode

    # Direct-answer callers (skip_intake) deliberately target THIS mode and
    # want an answer now, so suppress the top-of-turn scope re-route that would
    # otherwise bounce a borderline question to a "switch mode?" prompt.
    if req.skip_intake:
        session["_suppress_oos_once"] = True
    if req.skip_tier:
        session["_skip_tier"] = True
    if req.audit_tag:
        session["_audit_tag"] = req.audit_tag

    try:
        try:
            if req.mode == "startup":
                reply, tier, chunks = _ablation_call(
                    session, req.mode, startup_turn,
                    session, req.message, model, skip_intake=req.skip_intake
                )
            elif req.mode == "troubleshoot":
                reply, tier, chunks = _ablation_call(
                    session, req.mode, troubleshoot_turn,
                    session, req.message, model, urgent=req.urgent,
                    skip_intake=req.skip_intake
                )
            else:  # maintenance
                reply, tier, chunks = _ablation_call(
                    session, req.mode, maintenance_turn,
                    session, req.message, model, skip_intake=req.skip_intake
                )
        except CancelledTurn:
            # User clicked stop; turn handler hit a checkpoint and bailed.
            # No persistence, no follow-on work — just honest cancel reply.
            return ChatResponse(
                session_id=sid,
                mode=req.mode,
                reply="(stopped — work cancelled before persisting)",
                tier=None,
                phase=session.get("maint_phase") if req.mode == "maintenance" else None,
                sources=[],
                conversation_id=req.conversation_id,
            )
        except Exception as e:
            # Surface backend exceptions as a normal reply so the UI doesn't
            # hang on a 500; the user can retry.
            return ChatResponse(
                session_id=sid,
                mode=req.mode,
                reply=f"(server error: {e})",
                tier=None,
                phase=session.get("maint_phase") if req.mode == "maintenance" else None,
                sources=[],
                conversation_id=req.conversation_id,
            )

        sources = _sources_preview(chunks)
        retrieved_not_cited = _sources_preview(
            session.get("last_chunks_not_cited", []), limit=10
        )

        # Final cancel check BEFORE persistence: if the user clicked stop
        # between the turn-handler return and now, don't write the row.
        cancel_ev = session.get("_cancel_event")
        if cancel_ev is not None and cancel_ev.is_set():
            return ChatResponse(
                session_id=sid,
                mode=req.mode,
                reply="(stopped — work cancelled before persisting)",
                tier=None,
                phase=session.get("maint_phase") if req.mode == "maintenance" else None,
                sources=[],
                conversation_id=req.conversation_id,
            )

        # OUT_OF_SCOPE marker stashed by the turn handler. We don't persist
        # this turn (it's a soft refusal, not a real conversational beat).
        suggested_mode = session.pop("_suggested_mode", None)

        # Persist for signed-in users. Best-effort — DB issues don't break chat.
        # Every turn is saved, including OUT_OF_SCOPE redirects, so the source
        # conversation retains the user's question + Switch-button reply when
        # they return to it from History.
        conv_id = req.conversation_id
        carried_context = (
            req.prior_context.strip()
            if req.prior_context
               and req.prior_context.strip()
               and req.prior_context.strip().upper() != "NONE"
            else None
        )
        if user is not None:
            try:
                if conv_id is None:
                    # Atomic: create + first save in one transaction so we
                    # never leave orphan "(untitled chat)" rows behind when
                    # serialization or DB writes hiccup. When the turn is a
                    # post-Switch first turn (prior_context present), the
                    # carried summary is persisted as a role='context'
                    # message so it re-renders on reload from History.
                    conv_id = conv_mod.create_conversation_with_turn(
                        user_id=user.id,
                        mode=req.mode,
                        user_text=req.message,
                        assistant_text=reply,
                        tier=tier,
                        sources=sources,
                        session=session,
                        prior_context=carried_context,
                    )
                else:
                    conv_mod.save_turn(
                        conversation_id=conv_id,
                        user_id=user.id,
                        user_text=req.message,
                        assistant_text=reply,
                        tier=tier,
                        sources=sources,
                        session=session,
                    )
            except Exception as e:
                print(f"[persist /chat] failed: {e}")

        return ChatResponse(
            session_id=sid,
            mode=req.mode,
            reply=reply,
            tier=tier,
            phase=session.get("maint_phase") if req.mode == "maintenance" else None,
            sources=sources,
            retrieved_not_cited=retrieved_not_cited,
            conversation_id=conv_id,
            suggested_mode=suggested_mode,
        )
    finally:
        _disarm_cancel(sid, session)


def _get_or_rehydrate_session(sid: Optional[str], conversation_id: Optional[int],
                              user: Optional[User]):
    """Find the in-memory session, OR rebuild it from the persisted
    conversation row if the in-memory entry is gone and the caller is
    signed in + owns the conversation.

    Returns (sid, session) on success — `sid` may be a freshly-allocated
    one if a rehydration occurred. Returns None when neither path works.

    Used by /edit_retry and /retry to survive server restarts: the
    browser-stored sessionId is stale, but conversation_id + the auth
    cookie are enough to reseed an equivalent in-memory session.
    """
    if sid and sid in SESSIONS:
        return sid, SESSIONS[sid]
    if conversation_id is None or user is None:
        return None
    conv = conv_mod.fetch_conversation(conversation_id, user.id)
    if conv is None:
        return None
    session = conv_mod.load_conversation_state(conv["session_state"], conv["mode"])
    new_sid = str(uuid.uuid4())
    SESSIONS[new_sid] = session
    return new_sid, session


@app.post("/reset")
async def reset(req: ResetRequest):
    SESSIONS.pop(req.session_id, None)
    return {"ok": True}


@app.post("/cancel")
async def cancel(req: CancelRequest):
    """Mark this session as cancelled. The in-flight /chat /
    /edit_retry / /retry handler (if any) sees the flag at its next
    stage checkpoint and short-circuits without persisting. A single
    in-flight LLM round-trip still completes (no provider-side stop
    signal); everything after that point is skipped."""
    ev = CANCEL_EVENTS.get(req.session_id)
    if ev is not None:
        ev.set()
    return {"ok": True}


@app.post("/continue_in_mode", response_model=ChatResponse)
async def continue_in_mode(
    req: ContinueRequest,
    user: Optional[User] = Depends(current_user_optional),
):
    """User clicked 'Continue in <current mode>' on an OUT_OF_SCOPE
    reply. Roll back the OUT_OF_SCOPE turn (restore_snapshot drops
    the user-msg append + any phase mutations the OUT_OF_SCOPE
    early-return left behind), set the scope-suppression flag, then
    re-run the turn handler with the SAME user message — this time
    in-scope. Persist via save_edited_turn so the source
    conversation's OUT_OF_SCOPE pair is replaced by the real answer.
    """
    if not req.message.strip():
        raise HTTPException(400, "message cannot be empty.")

    rehydrated = _get_or_rehydrate_session(
        req.session_id, req.conversation_id, user
    )
    if rehydrated is None:
        raise HTTPException(404, "Unknown session_id")
    sid, session = rehydrated

    model = req.model or LLM_BACKEND_DEFAULT
    if model not in llm_backends.MODELS:
        raise HTTPException(400, f"Unknown model: {model}")

    mode = session.get("mode")
    if mode not in {"startup", "maintenance", "troubleshoot"}:
        raise HTTPException(400, f"Session has unknown mode: {mode}")

    # Roll back the OUT_OF_SCOPE turn's history-append (maintenance)
    # / phase mutations. _take_snapshot was called at the start of
    # that turn. If the session was just rehydrated from SQLite,
    # there's no snapshot — fall back to popping the trailing
    # assistant + user pair so the re-run sees a clean history.
    if not restore_snapshot(session):
        history = session.get("history", [])
        if history and history[-1].get("role") == "assistant":
            history.pop()
        if history and history[-1].get("role") == "user":
            history.pop()

    # Bypass the scope check on this re-run.
    session["_suppress_oos_once"] = True

    # Arm cancel event so the user can stop this re-run mid-flight.
    _arm_cancel(sid, session)

    try:
        try:
            if mode == "startup":
                reply, tier, chunks = _ablation_call(session, mode, startup_turn,
                                                     session, req.message, model)
            elif mode == "troubleshoot":
                reply, tier, chunks = _ablation_call(session, mode, troubleshoot_turn,
                                                     session, req.message, model)
            else:
                reply, tier, chunks = _ablation_call(session, mode, maintenance_turn,
                                                     session, req.message, model)
        except CancelledTurn:
            return ChatResponse(
                session_id=sid,
                mode=mode,
                reply="(stopped — work cancelled before persisting)",
                tier=None,
                phase=session.get("maint_phase") if mode == "maintenance" else None,
                sources=[],
                conversation_id=req.conversation_id,
            )
        except HTTPException:
            raise
        except Exception as e:
            return ChatResponse(
                session_id=sid,
                mode=mode,
                reply=f"(server error: {e})",
                tier=None,
                phase=session.get("maint_phase") if mode == "maintenance" else None,
                sources=[],
                conversation_id=req.conversation_id,
            )

        sources = _sources_preview(chunks)
        retrieved_not_cited = _sources_preview(
            session.get("last_chunks_not_cited", []), limit=10
        )

        cancel_ev = session.get("_cancel_event")
        if cancel_ev is not None and cancel_ev.is_set():
            return ChatResponse(
                session_id=sid,
                mode=mode,
                reply="(stopped — work cancelled before persisting)",
                tier=None,
                phase=session.get("maint_phase") if mode == "maintenance" else None,
                sources=[],
                conversation_id=req.conversation_id,
            )

        # OUT_OF_SCOPE recovery: in the unlikely case the post-LLM
        # gate STILL emitted OUT_OF_SCOPE despite _suppress_oos_once,
        # don't replace the row with another redirect — leave the
        # original turn intact.
        suggested_mode = session.pop("_suggested_mode", None)
        if suggested_mode is not None:
            return ChatResponse(
                session_id=sid,
                mode=mode,
                reply=reply,
                tier=tier,
                phase=session.get("maint_phase") if mode == "maintenance" else None,
                sources=sources,
                retrieved_not_cited=retrieved_not_cited,
                conversation_id=req.conversation_id,
                suggested_mode=suggested_mode,
            )

        # Replace the trailing OUT_OF_SCOPE user+assistant pair in the
        # DB with the new real-answer pair.
        if user is not None and req.conversation_id is not None:
            try:
                conv_mod.save_edited_turn(
                    conversation_id=req.conversation_id,
                    user_id=user.id,
                    user_text=req.message,
                    assistant_text=reply,
                    tier=tier,
                    sources=sources,
                    session=session,
                )
            except Exception as e:
                print(f"[persist /continue_in_mode] save_edited_turn failed: {e}")

        return ChatResponse(
            session_id=sid,
            mode=mode,
            reply=reply,
            tier=tier,
            phase=session.get("maint_phase") if mode == "maintenance" else None,
            sources=sources,
            retrieved_not_cited=retrieved_not_cited,
            conversation_id=req.conversation_id,
        )
    finally:
        _disarm_cancel(sid, session)


@app.post("/switch_mode_summary")
async def switch_mode_summary(req: SwitchModeSummaryRequest):
    """Generate a 1-2 sentence summary of the active conversation that
    the frontend can carry into the new mode as `prior_context` after
    the user clicks 'Switch to <mode>'.

    Returns `{summary}` — either a brief sentence or the literal string
    "NONE" when there's no useful context to carry.
    """
    session = SESSIONS.get(req.session_id)
    if session is None:
        return {"summary": "NONE"}
    summary = summarize_conversation_for_mode_switch(session)
    return {"summary": summary}


@app.post("/edit_retry", response_model=ChatResponse)
async def edit_retry(
    req: EditRetryRequest,
    user: Optional[User] = Depends(current_user_optional),
):
    """Rewrite the most recent user message and re-run the turn.

    Rolls back the session to its pre-turn snapshot (via
    handlers.restore_snapshot) and re-invokes the appropriate <mode>_turn
    with the new user message. State that was mutated by the original
    turn is rolled back too, so for the maintenance ops-info -> implicit-
    advice flow the new ops-info text properly produces fresh advice.
    """
    if not req.new_message.strip():
        raise HTTPException(400, "new_message cannot be empty.")

    # Try to rehydrate the session from the persisted conversation if the
    # in-memory entry is gone (server restart, SESSIONS eviction, etc.).
    rehydrated = _get_or_rehydrate_session(req.session_id, req.conversation_id, user)
    if rehydrated is None:
        raise HTTPException(404, "Unknown session_id")
    sid, session = rehydrated

    model = req.model or LLM_BACKEND_DEFAULT
    if model not in llm_backends.MODELS:
        raise HTTPException(400, f"Unknown model: {model}")

    mode = session.get("mode")

    # Decide which rewind strategy applies based on whether the user
    # is editing the LATEST message (single-turn rewind) or an earlier
    # one (multi-turn rewind — drop all subsequent turns).
    history = session.get("history", [])
    user_indices = [i for i, m in enumerate(history) if m.get("role") == "user"]
    target_pos = req.user_msg_position
    is_multi_turn_rewind = (
        target_pos is not None
        and 0 <= target_pos < len(user_indices) - 1
    )

    if is_multi_turn_rewind:
        # Multi-turn: drop history from the Nth user message onward,
        # then reset per-mode flags so the re-run starts from a
        # coherent state.
        drop_from = user_indices[target_pos]
        del history[drop_from:]
        _reset_mode_state_after_truncation(session, mode)
    else:
        # Single-turn (existing behavior): roll back exactly one
        # turn via the snapshot, or fall back to popping the trailing
        # assistant + user pair when no snapshot exists (rehydrated
        # from SQLite).
        if not restore_snapshot(session):
            if history and history[-1].get("role") == "assistant":
                history.pop()
            if history and history[-1].get("role") == "user":
                history.pop()

    # Arm cancel event so the user can stop this edit-retry mid-flight.
    _arm_cancel(sid, session)
    try:
        try:
            if mode == "startup":
                reply, tier, chunks = startup_turn(session, req.new_message, model)
            elif mode == "troubleshoot":
                reply, tier, chunks = troubleshoot_turn(
                    session, req.new_message, model, urgent=req.urgent
                )
            elif mode == "maintenance":
                reply, tier, chunks = maintenance_turn(session, req.new_message, model)
            else:
                raise HTTPException(400, f"Session has unknown mode: {mode}")
        except CancelledTurn:
            return ChatResponse(
                session_id=sid,
                mode=mode or "",
                reply="(stopped — work cancelled before persisting)",
                tier=None,
                phase=session.get("maint_phase") if mode == "maintenance" else None,
                sources=[],
                conversation_id=req.conversation_id,
            )
        except HTTPException:
            raise
        except Exception as e:
            return ChatResponse(
                session_id=sid,
                mode=mode or "",
                reply=f"(server error: {e})",
                tier=None,
                phase=session.get("maint_phase") if mode == "maintenance" else None,
                sources=[],
                conversation_id=req.conversation_id,
            )

        sources = _sources_preview(chunks)
        retrieved_not_cited = _sources_preview(
            session.get("last_chunks_not_cited", []), limit=10
        )

        # Final cancel check before persistence.
        cancel_ev = session.get("_cancel_event")
        if cancel_ev is not None and cancel_ev.is_set():
            return ChatResponse(
                session_id=sid,
                mode=mode or "",
                reply="(stopped — work cancelled before persisting)",
                tier=None,
                phase=session.get("maint_phase") if mode == "maintenance" else None,
                sources=[],
                conversation_id=req.conversation_id,
            )

        if user is not None and req.conversation_id is not None:
            try:
                if is_multi_turn_rewind:
                    # Truncate the DB to before the edited user message,
                    # then insert the new user+assistant pair. All in one
                    # transaction.
                    conv_mod.save_edited_turn_at_position(
                        conversation_id=req.conversation_id,
                        user_id=user.id,
                        user_msg_position=target_pos,
                        user_text=req.new_message,
                        assistant_text=reply,
                        tier=tier,
                        sources=sources,
                        session=session,
                    )
                else:
                    conv_mod.save_edited_turn(
                        conversation_id=req.conversation_id,
                        user_id=user.id,
                        user_text=req.new_message,
                        assistant_text=reply,
                        tier=tier,
                        sources=sources,
                        session=session,
                    )
            except Exception as e:
                print(f"[persist /edit_retry] save_edited_turn failed: {e}")

        return ChatResponse(
            session_id=sid,
            mode=mode or "",
            reply=reply,
            tier=tier,
            phase=session.get("maint_phase") if mode == "maintenance" else None,
            sources=sources,
            retrieved_not_cited=retrieved_not_cited,
            conversation_id=req.conversation_id,
        )
    finally:
        _disarm_cancel(sid, session)


@app.post("/retry", response_model=ChatResponse)
async def retry(
    req: RetryRequest,
    user: Optional[User] = Depends(current_user_optional),
):
    """Regenerate the most recent assistant turn for an existing session.

    Pops the trailing assistant message (the one the user clicked ⟲ on)
    and re-runs the appropriate handler against the current state — using
    `model` if supplied, otherwise the server default. Useful when the
    backend returned an empty/broken response and the user wants to try
    a different model.
    """
    # Rehydrate from the persisted conversation if the in-memory session
    # is gone (server restart, SESSIONS eviction).
    rehydrated = _get_or_rehydrate_session(req.session_id, req.conversation_id, user)
    if rehydrated is None:
        raise HTTPException(404, "Unknown session_id")
    sid, session = rehydrated

    model = req.model or LLM_BACKEND_DEFAULT
    if model not in llm_backends.MODELS:
        raise HTTPException(400, f"Unknown model: {model}")

    # Arm cancel event so the user can stop this retry mid-flight.
    _arm_cancel(sid, session)

    mode = session.get("mode")
    try:
        try:
            if mode == "startup":
                reply, tier, chunks = startup_regenerate(session, model)
            elif mode == "troubleshoot":
                reply, tier, chunks = troubleshoot_regenerate(session, model)
            elif mode == "maintenance":
                reply, tier, chunks = maintenance_regenerate(session, model)
            else:
                raise HTTPException(400, f"Session has unknown mode: {mode}")
        except CancelledTurn:
            return ChatResponse(
                session_id=sid,
                mode=mode or "",
                reply="(stopped — work cancelled before persisting)",
                tier=None,
                phase=session.get("maint_phase") if mode == "maintenance" else None,
                sources=[],
                conversation_id=req.conversation_id,
            )
        except HTTPException:
            raise
        except Exception as e:
            return ChatResponse(
                session_id=sid,
                mode=mode or "",
                reply=f"(server error: {e})",
                tier=None,
                phase=session.get("maint_phase") if mode == "maintenance" else None,
                sources=[],
                conversation_id=req.conversation_id,
            )

        sources = _sources_preview(chunks)
        retrieved_not_cited = _sources_preview(
            session.get("last_chunks_not_cited", []), limit=10
        )

        cancel_ev = session.get("_cancel_event")
        if cancel_ev is not None and cancel_ev.is_set():
            return ChatResponse(
                session_id=sid,
                mode=mode or "",
                reply="(stopped — work cancelled before persisting)",
                tier=None,
                phase=session.get("maint_phase") if mode == "maintenance" else None,
                sources=[],
                conversation_id=req.conversation_id,
            )

        if user is not None and req.conversation_id is not None:
            try:
                conv_mod.save_regenerated_assistant(
                    conversation_id=req.conversation_id,
                    user_id=user.id,
                    assistant_text=reply,
                    tier=tier,
                    sources=sources,
                    session=session,
                )
            except Exception as e:
                print(f"[persist /retry] save_regenerated_assistant failed: {e}")

        return ChatResponse(
            session_id=sid,
            mode=mode or "",
            reply=reply,
            tier=tier,
            phase=session.get("maint_phase") if mode == "maintenance" else None,
            sources=sources,
            retrieved_not_cited=retrieved_not_cited,
            conversation_id=req.conversation_id,
        )
    finally:
        _disarm_cancel(sid, session)


# Static assets at /static/*
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
