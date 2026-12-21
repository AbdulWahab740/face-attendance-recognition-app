"""Small, dependency-free password hashing and signed access tokens."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from typing import Any


PBKDF2_ROUNDS = 310_000
TOKEN_LIFETIME_SECONDS = 12 * 60 * 60
EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


class AuthenticationError(ValueError):
    """Invalid credentials, token, or auth configuration."""


def normalize_email(email: str) -> str:
    value = email.strip().casefold()
    if len(value) > 254 or not EMAIL_RE.fullmatch(value):
        raise AuthenticationError("Enter a valid email address.")
    return value


def hash_password(password: str) -> str:
    if len(password) < 12 or len(password) > 1024:
        raise AuthenticationError("Password must be between 12 and 1024 characters.")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ROUNDS)
    return "pbkdf2_sha256${}${}${}".format(
        PBKDF2_ROUNDS,
        base64.urlsafe_b64encode(salt).decode("ascii").rstrip("="),
        base64.urlsafe_b64encode(digest).decode("ascii").rstrip("="),
    )


def verify_password(password: str, encoded: str) -> bool:
    try:
        scheme, rounds_text, salt_text, digest_text = encoded.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        rounds = int(rounds_text)
        if rounds < 100_000 or rounds > 2_000_000:
            return False
        salt = base64.urlsafe_b64decode(salt_text + "=" * (-len(salt_text) % 4))
        expected = base64.urlsafe_b64decode(digest_text + "=" * (-len(digest_text) % 4))
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, rounds)
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError, UnicodeError):
        return False


def _secret() -> bytes:
    value = os.getenv("AUTH_SECRET", "")
    if len(value) < 32:
        raise AuthenticationError("Set AUTH_SECRET to a random value of at least 32 characters.")
    return value.encode("utf-8")


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def create_access_token(email: str, role: str, student_id: str | None) -> tuple[str, int]:
    now = int(time.time())
    claims = {
        "sub": email,
        "role": role,
        "student_id": student_id,
        "iat": now,
        "exp": now + TOKEN_LIFETIME_SECONDS,
    }
    body = _b64(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    payload = _b64(json.dumps(claims, separators=(",", ":")).encode())
    signing_input = f"{body}.{payload}".encode("ascii")
    signature = _b64(hmac.new(_secret(), signing_input, hashlib.sha256).digest())
    return f"{body}.{payload}.{signature}", TOKEN_LIFETIME_SECONDS


def decode_access_token(token: str) -> dict[str, Any]:
    try:
        header_text, payload_text, signature_text = token.split(".", 2)
        signing_input = f"{header_text}.{payload_text}".encode("ascii")
        expected = _b64(hmac.new(_secret(), signing_input, hashlib.sha256).digest())
        if not hmac.compare_digest(signature_text, expected):
            raise AuthenticationError("Invalid or expired access token.")
        header = json.loads(base64.urlsafe_b64decode(header_text + "=" * (-len(header_text) % 4)))
        claims = json.loads(base64.urlsafe_b64decode(payload_text + "=" * (-len(payload_text) % 4)))
        if header != {"alg": "HS256", "typ": "JWT"}:
            raise AuthenticationError("Invalid or expired access token.")
        if not isinstance(claims, dict) or int(claims.get("exp", 0)) <= int(time.time()):
            raise AuthenticationError("Invalid or expired access token.")
        if claims.get("role") not in {"admin", "student"} or not claims.get("sub"):
            raise AuthenticationError("Invalid or expired access token.")
        if claims["role"] == "student" and not claims.get("student_id"):
            raise AuthenticationError("Invalid or expired access token.")
        return claims
    except AuthenticationError:
        raise
    except (ValueError, TypeError, KeyError, UnicodeError, json.JSONDecodeError) as exc:
        raise AuthenticationError("Invalid or expired access token.") from exc
