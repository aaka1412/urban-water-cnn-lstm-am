import os
import sys

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Fresh data store (DB, signing key) per test; real outputs/ model artifacts."""
    monkeypatch.setenv("WATER_DATA_STORE", str(tmp_path / "store"))
    monkeypatch.delenv("WATER_OUTPUTS_DIR", raising=False)

    from fastapi.testclient import TestClient
    from api.dashboard_app import app
    from dashboard import auth, db

    db.init_db()
    auth._FAILS.clear()

    with TestClient(app) as c:
        yield c
