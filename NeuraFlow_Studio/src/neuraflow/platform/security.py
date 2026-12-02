"""API keys: shown once, stored as a salted hash, looked up by a short public prefix.

A key looks like nfs_<prefix>_<secret>. The prefix (8 characters) is stored in the
clear for lookup; the secret is hashed with SHA 256 together with a server side
pepper (env NEURAFLOW_API_PEPPER, a Modal secret in production). Comparison is
constant time.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets

KEY_TAG = "nfs"


def _pepper() -> bytes:
    return os.environ.get("NEURAFLOW_API_PEPPER", "dev-pepper-change-me").encode()


def hash_secret(secret: str) -> str:
    return hmac.new(_pepper(), secret.encode(), hashlib.sha256).hexdigest()


def generate_key() -> tuple[str, str, str]:
    """Returns (full key for the user, prefix to store, hash to store)."""
    prefix = secrets.token_hex(4)
    secret = secrets.token_urlsafe(32)
    return f"{KEY_TAG}_{prefix}_{secret}", prefix, hash_secret(secret)


def parse_key(full: str) -> tuple[str, str] | None:
    parts = full.strip().split("_", 2)
    if len(parts) != 3 or parts[0] != KEY_TAG or len(parts[1]) != 8:
        return None
    return parts[1], parts[2]


def verify(secret: str, stored_hash: str) -> bool:
    return hmac.compare_digest(hash_secret(secret), stored_hash)
