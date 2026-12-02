"""Environment validation and configuration helpers."""

import os
from typing import List, Optional

SUPPORTED_PROVIDERS = {
    "multi",
    "binance",
    "bybit",
    "okx",
    "delta",
    "shark",
    "coinglass",
    "custom",
}


def validate_startup_env(strict_cloud: Optional[bool] = None) -> List[str]:
    """Validates required and paired environment variables on startup; raises RuntimeError on error."""
    errors: List[str] = []

    provider = os.getenv("EXCHANGE_PROVIDER", "multi").strip().lower() or "multi"
    if provider not in SUPPORTED_PROVIDERS:
        errors.append(
            f"EXCHANGE_PROVIDER='{provider}' is invalid (supported: {', '.join(sorted(SUPPORTED_PROVIDERS))})"
        )

    if provider == "coinglass" and not os.getenv("COINGLASS_API_KEY", "").strip():
        errors.append("COINGLASS_API_KEY is required when EXCHANGE_PROVIDER=coinglass")
    if provider == "custom" and not os.getenv("CUSTOM_EXCHANGE_REST_URL", "").strip():
        errors.append("CUSTOM_EXCHANGE_REST_URL is required when EXCHANGE_PROVIDER=custom")
    if provider == "delta" and (
        not os.getenv("DELTA_API_KEY", "").strip()
        or not os.getenv("DELTA_API_SECRET", "").strip()
    ):
        errors.append("DELTA_API_KEY and DELTA_API_SECRET are required when EXCHANGE_PROVIDER=delta")
    if provider == "shark" and (
        not os.getenv("SHARK_API_KEY", "").strip()
        or not os.getenv("SHARK_API_SECRET", "").strip()
    ):
        errors.append("SHARK_API_KEY and SHARK_API_SECRET are required when EXCHANGE_PROVIDER=shark")

    supa_url = (os.getenv("SUPABASE_URL") or os.getenv("NEXT_PUBLIC_SUPABASE_URL") or "").strip()
    supa_key = (
        os.getenv("SUPABASE_SERVICE_KEY")
        or os.getenv("SUPABASE_PUBLISHABLE_KEY")
        or os.getenv("NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY")
        or ""
    ).strip()
    if supa_url and not supa_key:
        errors.append("SUPABASE_SERVICE_KEY is required when SUPABASE_URL is configured")

    redis_url = os.getenv("UPSTASH_REDIS_URL", "").strip()
    redis_token = os.getenv("UPSTASH_REDIS_REST_TOKEN", "").strip()
    if redis_url.startswith(("https://", "http://")) and not redis_token:
        errors.append("UPSTASH_REDIS_REST_TOKEN is required when UPSTASH_REDIS_URL uses http(s)://")

    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if tg_token and not tg_chat:
        errors.append("TELEGRAM_CHAT_ID is required when TELEGRAM_BOT_TOKEN is configured")

    require_cloud = (
        strict_cloud
        if strict_cloud is not None
        else os.getenv("REQUIRE_CLOUD_ENV", "").strip().lower() in ("1", "true", "yes")
    )
    if require_cloud:
        for var in ("SUPABASE_URL", "SUPABASE_SERVICE_KEY", "UPSTASH_REDIS_URL"):
            if not os.getenv(var, "").strip():
                errors.append(f"{var} is required when REQUIRE_CLOUD_ENV=1")

    if errors:
        raise RuntimeError("Startup environment check failed:\n- " + "\n- ".join(errors))
    return errors
