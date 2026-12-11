"""
Configuration module for Campus Policy Helpdesk.
Loads environment variables safely without hardcoding any API keys.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", str(DATA_DIR / "uploaded_pdfs")))
CHROMA_PERSIST_DIR = Path(os.getenv("CHROMA_PERSIST_DIR", str(DATA_DIR / "chroma_db")))
SQLITE_DB_PATH = Path(os.getenv("SQLITE_DB_PATH", str(DATA_DIR / "helpdesk.db")))
SAMPLE_DOCS_DIR = BASE_DIR / "sample_docs"

for d in (DATA_DIR, UPLOAD_DIR, CHROMA_PERSIST_DIR, SAMPLE_DOCS_DIR):
    d.mkdir(parents=True, exist_ok=True)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

CATEGORIES = ["Attendance", "Examinations", "Library", "Scholarships", "Other"]

INSUFFICIENT_EVIDENCE_MSG = (
    "The available college documents do not provide sufficient information "
    "to answer this question. This query requires administrative verification."
)


def get_google_api_key() -> str:
    """Return GOOGLE_API_KEY from environment if configured."""
    key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not key or key.startswith("your_"):
        return ""
    return key
