"""Application configuration — env vars + project paths."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Resolve project root (two levels up from this file: src/insightforge/config.py)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env", override=True)

OPENAI_API_KEY: str = os.environ.get("OPENAI_API_KEY", "")
OPENAI_MODEL: str = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

DATA_DIR: Path = PROJECT_ROOT / "data"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
CSV_PATH: Path = DATA_DIR / "sales_data.csv"
METRICS_PATH: Path = ARTIFACTS_DIR / "metrics.json"
DOCS_PATH: Path = ARTIFACTS_DIR / "docs.jsonl"
