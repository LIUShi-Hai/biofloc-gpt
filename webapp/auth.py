"""
User-account authentication: PBKDF2-SHA256 password hashing (stdlib),
cookie-backed session tokens, and FastAPI dependencies that read the
cookie and resolve the active user (if any) for the current request.

Zero external dependencies: hashing uses `hashlib.pbkdf2_hmac` (part of
the Python standard library), so the server starts cleanly on any
Python 3 install with no `pip install` step. PBKDF2-SHA256 at 200k
iterations is what Django used as its default for years and is on
OWASP's recommended-storage list.

Cookie shape: a single HTTP-only cookie `bft_auth=<token>`, where token
is a 32-byte URL-safe random string stored in the `auth_sessions` table.
SameSite=Lax so same-origin XHRs (the chat UI) carry it automatically;
HttpOnly so JS cannot read it. Not marked Secure here so that dev over
plain http://localhost works — production deployments should set Secure
behind a reverse proxy.
"""

from __future__ import annotations

import hashlib
import hmac as hmac_mod
import secrets
from datetime import datetime, timedelta
from typing import Optional

from fastapi import Request, Response, HTTPException, status, Depends

from webapp import db


COOKIE_NAME = "bft_auth"
COOKIE_MAX_AGE_SECONDS = 60 * 60 * 24 * 30   # 30 days
SESSION_DURATION = timedelta(days=30)
MIN_PASSWORD_LEN = 8

# PBKDF2 parameters. 200k SHA-256 iterations is the research-prototype
# balance — fast enough for sub-second signup on commodity hardware,
# slow enough to make brute-force impractical against the prototype's
# expected threat model. Bump to 600k+ if/when this graduates to a
# public-facing deployment.
PBKDF2_DIGEST = "sha256"
PBKDF2_ITERATIONS = 200_000
PBKDF2_SALT_BYTES = 16


class User:
    """Lightweight user object passed around by the FastAPI dependencies."""

    __slots__ = ("id", "email", "created_at")

    def __init__(self, id: int, email: str, created_at: str):
        self.id = id
        self.email = email
        self.created_at = created_at


# ─────────────────────────────────────────────────────────────────────
# Password hashing (PBKDF2 via stdlib — no external deps)
#
# Storage format:
#   pbkdf2_<digest>$<iterations>$<salt-hex>$<derived-key-hex>
# e.g.
#   pbkdf2_sha256$200000$2a8f…$ab39…
# ─────────────────────────────────────────────────────────────────────


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(PBKDF2_SALT_BYTES)
    dk = hashlib.pbkdf2_hmac(
        PBKDF2_DIGEST, password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    )
    return f"pbkdf2_{PBKDF2_DIGEST}${PBKDF2_ITERATIONS}${salt.hex()}${dk.hex()}"


def verify_password(password: str, password_hash: str) -> bool:
    try:
        scheme, iters_s, salt_hex, dk_hex = password_hash.split("$", 3)
    except (ValueError, AttributeError):
        return False
    if not scheme.startswith("pbkdf2_"):
        return False
    digest = scheme.split("_", 1)[1]
    try:
        iters = int(iters_s)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(dk_hex)
    except ValueError:
        return False
    actual = hashlib.pbkdf2_hmac(
        digest, password.encode("utf-8"), salt, iters
    )
    return hmac_mod.compare_digest(actual, expected)


# ─────────────────────────────────────────────────────────────────────
# Auth session CRUD (cookie token <-> user_id)
# ─────────────────────────────────────────────────────────────────────


def create_auth_session(user_id: int) -> str:
    """Insert a new auth_sessions row and return the opaque token."""
    token = secrets.token_urlsafe(32)
    expires_at = (datetime.utcnow() + SESSION_DURATION).strftime("%Y-%m-%d %H:%M:%S")
    with db.cursor() as cur:
        cur.execute(
            "INSERT INTO auth_sessions (token, user_id, expires_at) VALUES (?, ?, ?)",
            (token, user_id, expires_at),
        )
    return token


def delete_auth_session(token: str) -> None:
    with db.cursor() as cur:
        cur.execute("DELETE FROM auth_sessions WHERE token = ?", (token,))


def user_for_token(token: str) -> Optional[User]:
    if not token:
        return None
    with db.cursor() as cur:
        cur.execute(
            """
            SELECT u.id, u.email, u.created_at, s.expires_at
              FROM auth_sessions s
              JOIN users u ON u.id = s.user_id
             WHERE s.token = ?
            """,
            (token,),
        )
        row = cur.fetchone()
    if row is None:
        return None
    # Expiry check — token is still in the table after expiry until it's
    # explicitly cleaned up; treat it as invalid.
    try:
        expires_at = datetime.strptime(row["expires_at"], "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None
    if expires_at < datetime.utcnow():
        return None
    return User(id=row["id"], email=row["email"], created_at=row["created_at"])


# ─────────────────────────────────────────────────────────────────────
# FastAPI dependencies
# ─────────────────────────────────────────────────────────────────────


def current_user_optional(request: Request) -> Optional[User]:
    """Read the cookie and resolve the user, or None if anonymous."""
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        return None
    return user_for_token(token)


def require_user(user: Optional[User] = Depends(current_user_optional)) -> User:
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not signed in")
    return user


# ─────────────────────────────────────────────────────────────────────
# Cookie helpers
# ─────────────────────────────────────────────────────────────────────


def set_auth_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=COOKIE_MAX_AGE_SECONDS,
        httponly=True,
        samesite="lax",
        # secure=True only when served over HTTPS. Reverse proxies set
        # this header on the way back; for plain dev over localhost we
        # omit it so the cookie still sticks.
        secure=False,
        path="/",
    )


def clear_auth_cookie(response: Response) -> None:
    response.delete_cookie(key=COOKIE_NAME, path="/")


# ─────────────────────────────────────────────────────────────────────
# User CRUD
# ─────────────────────────────────────────────────────────────────────


def create_user(email: str, password: str) -> User:
    email_norm = email.strip().lower()
    if "@" not in email_norm or "." not in email_norm.split("@", 1)[-1]:
        raise HTTPException(400, "Invalid email address.")
    if len(password) < MIN_PASSWORD_LEN:
        raise HTTPException(
            400, f"Password must be at least {MIN_PASSWORD_LEN} characters."
        )
    pw_hash = hash_password(password)
    with db.cursor() as cur:
        cur.execute(
            "SELECT 1 FROM users WHERE email = ? LIMIT 1",
            (email_norm,),
        )
        if cur.fetchone() is not None:
            raise HTTPException(409, "An account with that email already exists.")
        cur.execute(
            "INSERT INTO users (email, password_hash) VALUES (?, ?)",
            (email_norm, pw_hash),
        )
        new_id = cur.lastrowid
        cur.execute(
            "SELECT id, email, created_at FROM users WHERE id = ?",
            (new_id,),
        )
        row = cur.fetchone()
    return User(id=row["id"], email=row["email"], created_at=row["created_at"])


def authenticate(email: str, password: str) -> Optional[User]:
    email_norm = email.strip().lower()
    with db.cursor() as cur:
        cur.execute(
            "SELECT id, email, password_hash, created_at FROM users WHERE email = ?",
            (email_norm,),
        )
        row = cur.fetchone()
    if row is None:
        return None
    if not verify_password(password, row["password_hash"]):
        return None
    return User(id=row["id"], email=row["email"], created_at=row["created_at"])
