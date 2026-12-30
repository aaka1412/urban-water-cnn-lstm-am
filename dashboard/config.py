"""Environment-driven configuration. Nothing here is hard-coded to a machine path."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TOKEN_HOURS = float(os.getenv("WATER_TOKEN_HOURS", "8"))


def data_store() -> Path:
    """Folder for the SQLite DB and the signing key (default: <project>/instance)."""
    path = Path(os.getenv("WATER_DATA_STORE", ROOT / "instance"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def db_path() -> Path:
    return data_store() / "dashboard.sqlite3"


def outputs_dir() -> Path:
    return Path(os.getenv("WATER_OUTPUTS_DIR", ROOT / "outputs"))


def jwt_secret() -> str:
    """WATER_JWT_SECRET if set; otherwise a random key generated once and kept in the data store."""
    env = os.getenv("WATER_JWT_SECRET")
    if env:
        return env
    key_file = data_store() / "secret.key"
    if not key_file.exists():
        key_file.write_text(secrets.token_hex(32))
        try:
            key_file.chmod(0o600)
        except OSError:
            pass
    return key_file.read_text().strip()
