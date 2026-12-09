import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "vendor"), str(ROOT)]
os.environ["SKYMIND_DATA"] = tempfile.mkdtemp(prefix="skymind_test_")
os.environ["SKYMIND_NO_BACKGROUND"] = "1"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from skymind_utm import config, db, seed  # noqa: E402
from skymind_utm.app import app  # noqa: E402


@pytest.fixture(scope="session")
def creds():
    return {role: (u, pw) for role, u, pw in seed.run(quiet=True)}


def _client(creds, role):
    c = TestClient(app)
    c.__enter__()
    u, pw = creds[role]
    r = c.post("/api/login", json={"username": u, "password": pw})
    assert r.status_code == 200, r.text
    return c


@pytest.fixture(scope="session")
def authority(creds):
    return _client(creds, "authority")


@pytest.fixture(scope="session")
def operator(creds):
    return _client(creds, "operator")


@pytest.fixture(scope="session")
def customer(creds):
    return _client(creds, "customer")


@pytest.fixture
def anon(creds):
    with TestClient(app) as c:
        yield c
