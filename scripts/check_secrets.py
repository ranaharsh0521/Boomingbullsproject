"""Regex-based secret scanner & pre-commit check for LiquidationAI."""

import pathlib
import re
import sys
from typing import Dict, List, Pattern, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent

SECRET_PATTERNS: Dict[str, Pattern[str]] = {
    "supabase_key": re.compile(r"sb_(?:secret|publishable)_[A-Za-z0-9_-]{12,}"),
    "jwt_token": re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    "gemini_key": re.compile(r"(?:AIza[0-9A-Za-z_-]{20,}|AQ\.[A-Za-z0-9_-]{20,})"),
    "upstash_token": re.compile(r"UPSTASH_REDIS_REST_TOKEN\s*=\s*['\"]?[A-Za-z0-9=_-]{16,}"),
    "telegram_token": re.compile(r"\b\d{8,10}:[A-Za-z0-9_-]{30,}\b"),
    "discord_webhook": re.compile(r"https://discord\.com/api/webhooks/\d+/[A-Za-z0-9_-]+"),
    "delta_key_inline": re.compile(r"DELTA_API_(?:KEY|SECRET)\s*=\s*['\"]?[A-Za-z0-9]{16,}"),
}

SKIP_DIRS = {".venv", "venv", "node_modules", ".pytest_cache", "__pycache__", ".git"}
SKIP_SUFFIXES = {".joblib", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".csv", ".db", ".sqlite", ".parquet"}
ALLOW_FILENAMES = {"package-lock.json"}
IGNORED_SECRET_PATHS = {"backend/.env", ".env"}

# Files that legitimately contain test-only dummy keys (never real credentials)
TEST_KEY_ALLOWLIST = {
    "backend/tests/test_api_and_store.py",
    "backend/tests/test_exchanges.py",
    "backend/tests/test_ml_engine.py",
    "backend/tests/test_security.py",
    "scripts/check_secrets.py",
}


def scan_repository(root: pathlib.Path = ROOT, include_dist: bool = True) -> List[Tuple[str, int, str]]:
    """Returns list of (relative_path, line_number, rule_name) findings."""
    findings: List[Tuple[str, int, str]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        parts = set(path.relative_to(root).parts)
        if parts & SKIP_DIRS:
            continue
        if not include_dist and "dist" in parts:
            continue
        if path.suffix.lower() in SKIP_SUFFIXES or path.name in ALLOW_FILENAMES:
            continue
        if rel in IGNORED_SECRET_PATHS:
            continue

        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        # Check frontend never references SUPABASE_SERVICE_KEY
        if rel.startswith("frontend/") and "SUPABASE_SERVICE_KEY" in text:
            line_no = text[: text.index("SUPABASE_SERVICE_KEY")].count("\n") + 1
            findings.append((rel, line_no, "frontend_service_key_leak"))

        if rel in TEST_KEY_ALLOWLIST:
            continue

        for name, rx in SECRET_PATTERNS.items():
            for match in rx.finditer(text):
                line_no = text[: match.start()].count("\n") + 1
                findings.append((rel, line_no, name))

    return findings


def main() -> int:
    findings = scan_repository(ROOT)
    if findings:
        print("Secret scan FAILED:")
        for rel, line_no, rule in findings:
            print(f"  - {rel}:{line_no} [{rule}]")
        return 1
    print("Secret scan PASSED: 0 leaked secrets or frontend service-key references found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
