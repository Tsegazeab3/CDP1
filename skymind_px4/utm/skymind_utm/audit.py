"""Append-only, hash-chained audit log: any edit or deletion breaks the chain and is detected by verify()."""
import hashlib

from . import db

GENESIS = "0" * 64


def _h(prev, t, actor, kind, subject, detail):
    return hashlib.sha256(f"{prev}|{t:.6f}|{actor}|{kind}|{subject}|{detail}".encode()).hexdigest()


def log(conn, actor, kind, subject=None, **detail):
    """Call inside the caller's transaction when the logged change is part of one. Outside a transaction the entry is
    written in its own BEGIN IMMEDIATE transaction, so two writers can never link to the same previous entry."""
    if not conn.in_transaction:
        with db.tx(conn):
            return log(conn, actor, kind, subject, **detail)
    last = conn.execute("SELECT hash FROM audit ORDER BY id DESC LIMIT 1").fetchone()
    prev = last["hash"] if last else GENESIS
    t = db.now(); d = db.dumps(detail); s = "" if subject is None else str(subject)
    h = _h(prev, t, actor, kind, s, d)
    conn.execute("INSERT INTO audit(t, actor, kind, subject, detail, prev_hash, hash) VALUES (?,?,?,?,?,?,?)",
                 (t, actor, kind, s, d, prev, h))
    return h


def verify(conn):
    prev = GENESIS; n = 0
    for r in conn.execute("SELECT * FROM audit ORDER BY id"):
        if r["prev_hash"] != prev or _h(prev, r["t"], r["actor"], r["kind"], r["subject"], r["detail"]) != r["hash"]:
            return dict(ok=False, entries=n, broken_at=r["id"])
        prev = r["hash"]; n += 1
    return dict(ok=True, entries=n, broken_at=None)
