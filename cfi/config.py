"""Runtime settings, read once from the environment (and the project's .env)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def _int(name, default):
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


ROLES = ("adjuster", "siu", "legal")
MAX_QUESTION_CHARS = _int("CFI_MAX_QUESTION_CHARS", 500)
MAX_UPLOAD_MB = _int("CFI_MAX_UPLOAD_MB", 200)
MAX_SENTENCE_CHARS = _int("CFI_MAX_SENTENCE_CHARS", 2000)
CORS_ORIGINS = [o.strip() for o in os.getenv("CFI_CORS_ORIGINS", "").split(",") if o.strip()]
