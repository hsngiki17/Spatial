"""Shared test setup: every test runs against a temporary SQLite database, never your real one.

pytest loads this file before any test module, so the address is set before app.database reads it.
"""

import os
from pathlib import Path

Path("test_api.db").unlink(missing_ok=True)              # Start from an empty test database
os.environ["DATABASE_URL"] = "sqlite:///./test_api.db"
os.environ.pop("GOOGLE_API_KEY", None)                   # Tests never call a real LLM
os.environ.pop("LLM_MODEL", None)
os.environ.pop("API_KEY", None)                          # Tests run without the secret key
