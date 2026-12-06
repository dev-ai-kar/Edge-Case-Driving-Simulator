"""Paths and secrets. Keys are never printed or committed."""
import os
from pathlib import Path

ROOT = Path(__file__).parent
CSV_PATH = ROOT / "NHSTA Data" / "SGO-2021-01_Incident_Reports_ADS.csv"
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
KEY_FILE = ROOT / "docs" / "Openai_HCAI_key.txt"

EMBED_MODEL = "text-embedding-3-small"
DECIDE_MODEL = "sonnet"
RERANK_MODEL = "haiku"


def openai_key() -> str:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key and KEY_FILE.exists():
        key = KEY_FILE.read_text(encoding="utf-8").strip().splitlines()[0].strip()
    if not key:
        raise RuntimeError("No OpenAI key: set OPENAI_API_KEY or add docs/Openai_HCAI_key.txt")
    return key
