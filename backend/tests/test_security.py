"""Security tests for secret scanning, gitignore rules, frontend isolation, and startup env validation."""

import pathlib

import pytest

from backend.config import validate_startup_env
from scripts.check_secrets import scan_repository

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


def test_gitignore_covers_env_models_and_data_files():
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for required in (".env", "backend/.env", "*.joblib", "*.csv", "*.db", "*.sqlite", "*.parquet"):
        assert required in gitignore


def test_no_leaked_secrets_and_no_service_key_in_frontend():
    findings = scan_repository(ROOT, include_dist=True)
    assert findings == [], f"Unexpected secret/service-key findings: {findings}"


def test_startup_env_validation_fails_clearly(monkeypatch):
    monkeypatch.setenv("EXCHANGE_PROVIDER", "coinglass")
    monkeypatch.delenv("COINGLASS_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="COINGLASS_API_KEY is required"):
        validate_startup_env(strict_cloud=False)

    monkeypatch.setenv("EXCHANGE_PROVIDER", "multi")
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_KEY", raising=False)
    monkeypatch.delenv("UPSTASH_REDIS_URL", raising=False)
    with pytest.raises(RuntimeError, match="REQUIRE_CLOUD_ENV=1"):
        validate_startup_env(strict_cloud=True)
