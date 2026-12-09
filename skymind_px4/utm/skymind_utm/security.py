"""Passwords (bcrypt), sessions, and Ed25519 signatures on flight approvals."""
import base64
import json
import os
import secrets

import bcrypt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from . import config, db


def hash_password(pw):
    if len(pw) < 8:
        raise ValueError("password must be at least 8 characters")
    return bcrypt.hashpw(pw.encode(), bcrypt.gensalt(rounds=12)).decode()


def check_password(pw, h):
    try:
        return bcrypt.checkpw(pw.encode(), h.encode())
    except ValueError:
        return False


def new_session(conn, user_id):
    tok = secrets.token_urlsafe(32); t = db.now()
    conn.execute("INSERT INTO sessions(token, user_id, created_at, expires_at) VALUES (?,?,?,?)",
                 (tok, user_id, t, t + config.SESSION_HOURS * 3600))
    return tok


def session_user(conn, tok):
    if not tok:
        return None
    r = conn.execute("""SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id
                        WHERE s.token = ? AND s.expires_at > ? AND u.active = 1""", (tok, db.now())).fetchone()
    return db.row(r)


def end_session(conn, tok):
    conn.execute("DELETE FROM sessions WHERE token = ?", (tok,))


# ---------------------------------------------------------------- approval signatures
_key = None


def signing_key():
    global _key
    if _key is None:
        p = config.KEY_PATH
        if p.exists():
            _key = serialization.load_pem_private_key(p.read_bytes(), password=None)
        else:
            config.DATA.mkdir(parents=True, exist_ok=True)
            _key = Ed25519PrivateKey.generate()
            p.write_bytes(_key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                             serialization.NoEncryption()))
            os.chmod(p, 0o600)
    return _key


def public_key_pem():
    return signing_key().public_key().public_bytes(serialization.Encoding.PEM,
                                                   serialization.PublicFormat.SubjectPublicKeyInfo).decode()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def sign(obj):
    return base64.b64encode(signing_key().sign(canonical(obj))).decode()


def verify(obj, sig_b64, public_pem=None):
    pub = (serialization.load_pem_public_key(public_pem.encode()) if public_pem else signing_key().public_key())
    assert isinstance(pub, Ed25519PublicKey)
    try:
        pub.verify(base64.b64decode(sig_b64), canonical(obj))
        return True
    except Exception:
        return False
