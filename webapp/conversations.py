"""
Conversation + message persistence layer.

For signed-in users, every chat turn is mirrored into SQLite so the
conversation can be revisited later (ChatGPT-style sidebar history). The
in-memory `SESSIONS[session_id]` dict remains the source of truth during
a live conversation; this module just write-throughs to the database.

When the user clicks a history item, `load_conversation_for_session()`
rehydrates an in-memory session dict from the persisted `session_state`
JSON and reseeds `SESSIONS` under a fresh `session_id`.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any, Optional

from webapp import db

# Imported lazily where needed to avoid a circular import at module load.
import rag_maintenance as maint_mod


# Keys we persist out of the in-memory session dict. `_snapshot` and any
# other transient bookkeeping are intentionally skipped.
_PERSISTED_KEYS = (
    "history",
    "last_chunks",
    "last_chunks_not_cited",
    "has_drafted",
    "emergency_handled",
    "maint_phase",
    "maintenance_intake_complete",
    "pending_emergency_user_msg",
    "last_qa_question",
)


def _derive_title(text: str, max_chars: int = 40) -> str:
    """Auto-title from the first user message: trim whitespace, single line,
    cap at ~40 chars. Empty string falls back to '(untitled chat)'."""
    flat = " ".join((text or "").split()).strip()
    if not flat:
        return "(untitled chat)"
    if len(flat) <= max_chars:
        return flat
    return flat[: max_chars - 1].rstrip() + "…"


def _serialize_session_state(session: dict) -> str:
    """Pull persisted fields out of the in-memory session dict and JSON-encode.

    Best-effort: a malformed field (recursive object, exotic type) should
    not break the entire turn's persistence. On any failure we substitute
    an empty state blob so the conversation + messages still get saved.
    """
    try:
        out: dict[str, Any] = {}
        for k in _PERSISTED_KEYS:
            if k not in session:
                continue
            v = session[k]
            if v is None:
                continue
            # Normalize dataclass instances inside chunk-list fields so
            # they round-trip cleanly instead of stringifying to a useless
            # repr blob via the json.dumps default=str fallback.
            if k in ("last_chunks", "last_chunks_not_cited") and isinstance(v, list):
                norm = []
                for item in v:
                    if hasattr(item, "__dataclass_fields__"):
                        try:
                            norm.append(asdict(item))
                        except TypeError:
                            norm.append(str(item))
                    elif isinstance(item, dict):
                        norm.append(item)
                    else:
                        norm.append(str(item))
                out[k] = norm
            else:
                out[k] = v
        ms = session.get("maintenance_state")
        if ms is not None:
            try:
                out["maintenance_state"] = asdict(ms)
            except TypeError:
                # already a dict (shouldn't happen normally)
                out["maintenance_state"] = ms
        return json.dumps(out, ensure_ascii=False, default=str)
    except Exception as e:
        print(f"[serialize_state FAILED] err={type(e).__name__}: {e}")
        return "{}"


def _deserialize_session_state(blob: str, mode: str) -> dict:
    """Inverse of _serialize_session_state. Reconstructs a session dict
    suitable for storing in SESSIONS[sid]."""
    try:
        data = json.loads(blob) if blob else {}
    except (TypeError, ValueError):
        data = {}
    session: dict[str, Any] = {
        "mode": mode,
        "history": data.get("history", []),
        "last_chunks": data.get("last_chunks", []),
        "last_chunks_not_cited": data.get("last_chunks_not_cited", []),
        "has_drafted": data.get("has_drafted", False),
        "emergency_handled": data.get("emergency_handled", False),
        "maint_phase": data.get("maint_phase", "intake"),
        "maintenance_intake_complete": data.get("maintenance_intake_complete", False),
        "pending_emergency_user_msg": data.get("pending_emergency_user_msg"),
        "last_qa_question": data.get("last_qa_question"),
    }
    ms_dict = data.get("maintenance_state")
    if ms_dict:
        try:
            session["maintenance_state"] = maint_mod.MaintenanceState(**ms_dict)
        except TypeError:
            # Field names changed since persistence — fall back to default.
            session["maintenance_state"] = maint_mod.MaintenanceState()
    else:
        session["maintenance_state"] = maint_mod.MaintenanceState()
    return session


# ─────────────────────────────────────────────────────────────────────
# CRUD
# ─────────────────────────────────────────────────────────────────────


def create_conversation(user_id: int, mode: str) -> int:
    with db.cursor() as cur:
        cur.execute(
            "INSERT INTO conversations (user_id, mode) VALUES (?, ?)",
            (user_id, mode),
        )
        return cur.lastrowid


def list_conversations(user_id: int) -> list[dict]:
    with db.cursor() as cur:
        cur.execute(
            """
            SELECT id, mode, title, created_at, updated_at
              FROM conversations
             WHERE user_id = ?
          ORDER BY datetime(updated_at) DESC
            """,
            (user_id,),
        )
        rows = cur.fetchall()
    return [dict(r) for r in rows]


def fetch_conversation(conversation_id: int, user_id: int) -> Optional[dict]:
    with db.cursor() as cur:
        cur.execute(
            """
            SELECT id, user_id, mode, title, created_at, updated_at, session_state
              FROM conversations
             WHERE id = ? AND user_id = ?
            """,
            (conversation_id, user_id),
        )
        row = cur.fetchone()
    if row is None:
        return None
    return dict(row)


def fetch_messages(conversation_id: int) -> list[dict]:
    with db.cursor() as cur:
        cur.execute(
            """
            SELECT id, role, content, tier, sources_json, created_at
              FROM messages
             WHERE conversation_id = ?
          ORDER BY id ASC
            """,
            (conversation_id,),
        )
        rows = cur.fetchall()
    out = []
    for r in rows:
        item = dict(r)
        if item.get("sources_json"):
            try:
                item["sources"] = json.loads(item["sources_json"])
            except (TypeError, ValueError):
                item["sources"] = []
        else:
            item["sources"] = []
        del item["sources_json"]
        out.append(item)
    return out


def rename_conversation(conversation_id: int, user_id: int, title: str) -> bool:
    title_norm = (title or "").strip()
    if not title_norm:
        return False
    with db.cursor() as cur:
        cur.execute(
            """
            UPDATE conversations
               SET title = ?, updated_at = datetime('now')
             WHERE id = ? AND user_id = ?
            """,
            (title_norm[:200], conversation_id, user_id),
        )
        return cur.rowcount > 0


def delete_conversation(conversation_id: int, user_id: int) -> bool:
    with db.cursor() as cur:
        cur.execute(
            "DELETE FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        )
        return cur.rowcount > 0


# ─────────────────────────────────────────────────────────────────────
# Turn write-through
# ─────────────────────────────────────────────────────────────────────


def create_conversation_with_turn(
    user_id: int,
    mode: str,
    user_text: str,
    assistant_text: str,
    tier: Optional[str],
    sources: list,
    session: dict,
    prior_context: Optional[str] = None,
) -> int:
    """Atomic first-turn persistence: create the conversation row,
    insert the user + assistant messages, and set the auto-derived
    title — all inside one transaction. If any step raises, the
    entire transaction rolls back, so no orphan "(untitled chat)"
    rows can appear in the sidebar.

    When `prior_context` is non-empty (post-Switch first turn), a
    synthetic `role='context'` message is inserted BEFORE the
    user/assistant pair so the carried-summary quote box can be
    re-rendered on reload from History without depending on
    in-memory DOM state.

    Returns the new conversation_id.
    """
    sources_json = json.dumps(sources, ensure_ascii=False, default=str) if sources else None
    state_blob = _serialize_session_state(session)
    derived_title = _derive_title(user_text)
    try:
        with db.cursor() as cur:
            cur.execute(
                """
                INSERT INTO conversations (user_id, mode, title, session_state)
                VALUES (?, ?, ?, ?)
                """,
                (user_id, mode, derived_title, state_blob),
            )
            conv_id = cur.lastrowid
            if prior_context:
                cur.execute(
                    """
                    INSERT INTO messages (conversation_id, role, content, tier, sources_json)
                    VALUES (?, 'context', ?, NULL, NULL)
                    """,
                    (conv_id, prior_context),
                )
            cur.execute(
                """
                INSERT INTO messages (conversation_id, role, content, tier, sources_json)
                VALUES (?, 'user', ?, NULL, NULL)
                """,
                (conv_id, user_text),
            )
            cur.execute(
                """
                INSERT INTO messages (conversation_id, role, content, tier, sources_json)
                VALUES (?, 'assistant', ?, ?, ?)
                """,
                (conv_id, assistant_text, tier, sources_json),
            )
        print(
            f"[create_and_save] conv={conv_id} user={user_id} "
            f"mode={mode!r} title={derived_title!r} "
            f"prior_context={'yes' if prior_context else 'no'}"
        )
        return conv_id
    except Exception as e:
        print(
            f"[create_and_save FAILED] user={user_id} mode={mode!r} "
            f"err={type(e).__name__}: {e}"
        )
        raise


def save_turn(
    conversation_id: int,
    user_id: int,
    user_text: str,
    assistant_text: str,
    tier: Optional[str],
    sources: list,
    session: dict,
) -> None:
    """Persist a user/assistant message pair, update conversation metadata,
    serialize the live session state. Best-effort — caller catches and
    logs any exception so a DB blip doesn't break the chat response.
    """
    sources_json = json.dumps(sources, ensure_ascii=False, default=str) if sources else None
    state_blob = _serialize_session_state(session)
    derived_title = _derive_title(user_text)
    try:
        with db.cursor() as cur:
            # User message first, then assistant — matches conversation order.
            cur.execute(
                """
                INSERT INTO messages (conversation_id, role, content, tier, sources_json)
                VALUES (?, 'user', ?, NULL, NULL)
                """,
                (conversation_id, user_text),
            )
            cur.execute(
                """
                INSERT INTO messages (conversation_id, role, content, tier, sources_json)
                VALUES (?, 'assistant', ?, ?, ?)
                """,
                (conversation_id, assistant_text, tier, sources_json),
            )
            # Update conversation: bump updated_at, set title if still NULL,
            # overwrite session_state with the latest snapshot. Owner check
            # via WHERE user_id is a defensive belt — caller already gates on it.
            cur.execute(
                """
                UPDATE conversations
                   SET updated_at = datetime('now'),
                       title = COALESCE(title, ?),
                       session_state = ?
                 WHERE id = ? AND user_id = ?
                """,
                (derived_title, state_blob, conversation_id, user_id),
            )
            rows = cur.rowcount
        print(
            f"[save_turn] conv={conversation_id} user={user_id} "
            f"title_seed={derived_title!r} update_rowcount={rows}"
        )
    except Exception as e:
        print(
            f"[save_turn FAILED] conv={conversation_id} user={user_id} "
            f"err={type(e).__name__}: {e}"
        )
        raise


def save_regenerated_assistant(
    conversation_id: int,
    user_id: int,
    assistant_text: str,
    tier: Optional[str],
    sources: list,
    session: dict,
) -> None:
    """Used by /retry: replace the trailing assistant message with a fresh
    regeneration. The user message before it remains untouched.
    """
    sources_json = json.dumps(sources, ensure_ascii=False, default=str) if sources else None
    state_blob = _serialize_session_state(session)
    with db.cursor() as cur:
        # Delete the most recent assistant row for this conversation.
        cur.execute(
            """
            DELETE FROM messages WHERE id = (
                SELECT id FROM messages
                 WHERE conversation_id = ? AND role = 'assistant'
              ORDER BY id DESC LIMIT 1
            )
            """,
            (conversation_id,),
        )
        cur.execute(
            """
            INSERT INTO messages (conversation_id, role, content, tier, sources_json)
            VALUES (?, 'assistant', ?, ?, ?)
            """,
            (conversation_id, assistant_text, tier, sources_json),
        )
        cur.execute(
            """
            UPDATE conversations
               SET updated_at = datetime('now'),
                   session_state = ?
             WHERE id = ? AND user_id = ?
            """,
            (state_blob, conversation_id, user_id),
        )


def save_edited_turn_at_position(
    conversation_id: int,
    user_id: int,
    user_msg_position: int,
    user_text: str,
    assistant_text: str,
    tier: Optional[str],
    sources: list,
    session: dict,
) -> None:
    """Multi-turn rewind persistence. Find the Nth user message in
    this conversation, delete it + every message that follows it
    (assistant replies + later turns), then INSERT the new user +
    assistant pair in its place. All in one transaction so a crash
    mid-truncate can't leave half a conversation.

    If `user_msg_position` is out of range, falls back to
    `save_edited_turn` (replace-trailing-pair) so the DB never gets
    silently corrupted on a frontend/backend desync.
    """
    sources_json = json.dumps(sources, ensure_ascii=False, default=str) if sources else None
    state_blob = _serialize_session_state(session)
    try:
        with db.cursor() as cur:
            cur.execute(
                """
                SELECT id FROM messages
                 WHERE conversation_id = ? AND role = 'user'
              ORDER BY id ASC
                """,
                (conversation_id,),
            )
            user_ids = [row["id"] for row in cur.fetchall()]
            if user_msg_position < 0 or user_msg_position >= len(user_ids):
                # Out of range — defer to single-turn semantics.
                cur.connection.rollback()
                print(
                    f"[save_edited_at] position {user_msg_position} out of "
                    f"range (have {len(user_ids)} user msgs); falling back "
                    f"to save_edited_turn"
                )
                save_edited_turn(
                    conversation_id, user_id, user_text,
                    assistant_text, tier, sources, session,
                )
                return
            drop_id = user_ids[user_msg_position]
            cur.execute(
                """DELETE FROM messages
                    WHERE conversation_id = ? AND id >= ?""",
                (conversation_id, drop_id),
            )
            cur.execute(
                """
                INSERT INTO messages (conversation_id, role, content, tier, sources_json)
                VALUES (?, 'user', ?, NULL, NULL)
                """,
                (conversation_id, user_text),
            )
            cur.execute(
                """
                INSERT INTO messages (conversation_id, role, content, tier, sources_json)
                VALUES (?, 'assistant', ?, ?, ?)
                """,
                (conversation_id, assistant_text, tier, sources_json),
            )
            cur.execute(
                """
                UPDATE conversations
                   SET updated_at = datetime('now'),
                       session_state = ?
                 WHERE id = ? AND user_id = ?
                """,
                (state_blob, conversation_id, user_id),
            )
        print(
            f"[save_edited_at] conv={conversation_id} pos={user_msg_position} "
            f"dropped_from_id={drop_id}"
        )
    except Exception as e:
        print(
            f"[save_edited_at FAILED] conv={conversation_id} "
            f"pos={user_msg_position} err={type(e).__name__}: {e}"
        )
        raise


def save_edited_turn(
    conversation_id: int,
    user_id: int,
    user_text: str,
    assistant_text: str,
    tier: Optional[str],
    sources: list,
    session: dict,
) -> None:
    """Used by /edit_retry: replace the trailing user + assistant pair with
    a freshly-generated pair using the user's edited message."""
    sources_json = json.dumps(sources, ensure_ascii=False, default=str) if sources else None
    state_blob = _serialize_session_state(session)
    with db.cursor() as cur:
        # Delete the trailing assistant + the user message that preceded it.
        cur.execute(
            """
            DELETE FROM messages WHERE id IN (
                SELECT id FROM messages
                 WHERE conversation_id = ?
              ORDER BY id DESC LIMIT 2
            )
            """,
            (conversation_id,),
        )
        cur.execute(
            """
            INSERT INTO messages (conversation_id, role, content, tier, sources_json)
            VALUES (?, 'user', ?, NULL, NULL)
            """,
            (conversation_id, user_text),
        )
        cur.execute(
            """
            INSERT INTO messages (conversation_id, role, content, tier, sources_json)
            VALUES (?, 'assistant', ?, ?, ?)
            """,
            (conversation_id, assistant_text, tier, sources_json),
        )
        cur.execute(
            """
            UPDATE conversations
               SET updated_at = datetime('now'),
                   session_state = ?
             WHERE id = ? AND user_id = ?
            """,
            (state_blob, conversation_id, user_id),
        )


def load_conversation_state(blob: str, mode: str) -> dict:
    """Public re-export for /conversations/{id} route to rehydrate session."""
    return _deserialize_session_state(blob, mode)
