"""Upstash Redis sliding-window and cooldown persistence layer with in-memory fallback."""

from collections import defaultdict, deque
import json
import os
import time
from typing import Any, Dict, List, Optional

import httpx
import redis.asyncio as redis


class UpstashStateStore:
    """Stores rolling OI/price history, 15m rolling liquidation buckets, and AI cooldown locks."""

    def __init__(
        self,
        redis_url: Optional[str] = None,
        rest_token: Optional[str] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ):
        resolved_url = (
            redis_url if redis_url is not None else os.getenv("UPSTASH_REDIS_URL", "")
        ).strip()
        resolved_token = (
            rest_token if rest_token is not None else os.getenv("UPSTASH_REDIS_REST_TOKEN", "")
        ).strip()

        self.client: Optional[redis.Redis] = None
        self.rest_url: str = ""
        self.rest_token: str = ""
        self._http_client: Optional[httpx.AsyncClient] = http_client
        self._owns_http_client: bool = False

        if resolved_url.startswith(("https://", "http://")):
            if resolved_token:
                self.rest_url = resolved_url.rstrip("/")
                self.rest_token = resolved_token
            else:
                print(
                    "[UpstashStateStore] HTTP UPSTASH_REDIS_URL provided without "
                    "UPSTASH_REDIS_REST_TOKEN; falling back to in-memory storage."
                )
        elif resolved_url:
            try:
                self.client = redis.from_url(resolved_url, decode_responses=True)
            except Exception as exc:
                print(
                    f"[UpstashStateStore] Invalid Redis URL ({exc}); "
                    "falling back to in-memory storage."
                )
                self.client = None

        self._mem_history: Dict[str, deque] = {}
        self._mem_liqs: Dict[str, Dict[str, float]] = defaultdict(
            lambda: {"LONG": 0.0, "SHORT": 0.0}
        )
        self._mem_cooldowns: Dict[str, float] = {}
        self._mem_kv: Dict[str, str] = {}

    @property
    def uses_redis(self) -> bool:
        return self.client is not None or bool(self.rest_url and self.rest_token)

    @property
    def uses_rest(self) -> bool:
        return bool(self.rest_url and self.rest_token)

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=8.0)
            self._owns_http_client = True
        return self._http_client

    async def _rest_command(self, *args: Any) -> Any:
        client = self._get_http_client()
        res = await client.post(
            self.rest_url,
            headers={"Authorization": f"Bearer {self.rest_token}"},
            json=list(args),
        )
        if res.status_code >= 300:
            raise RuntimeError(f"Upstash REST HTTP {res.status_code}: {res.text}")
        payload = res.json()
        if isinstance(payload, dict) and payload.get("error"):
            raise RuntimeError(f"Upstash REST error: {payload['error']}")
        return payload.get("result") if isinstance(payload, dict) else payload

    async def _rest_pipeline(self, commands: List[List[Any]]) -> List[Any]:
        client = self._get_http_client()
        res = await client.post(
            f"{self.rest_url}/pipeline",
            headers={"Authorization": f"Bearer {self.rest_token}"},
            json=commands,
        )
        if res.status_code >= 300:
            raise RuntimeError(f"Upstash REST pipeline HTTP {res.status_code}: {res.text}")
        items = res.json()
        results: List[Any] = []
        for item in items:
            if isinstance(item, dict) and item.get("error"):
                raise RuntimeError(f"Upstash REST pipeline error: {item['error']}")
            results.append(item.get("result") if isinstance(item, dict) else item)
        return results

    @staticmethod
    def _parse_hgetall_result(raw: Any) -> Dict[str, float]:
        if isinstance(raw, dict):
            return {
                "LONG": float(raw.get("LONG", 0.0) or 0.0),
                "SHORT": float(raw.get("SHORT", 0.0) or 0.0),
            }
        if isinstance(raw, list):
            parsed: Dict[str, float] = {"LONG": 0.0, "SHORT": 0.0}
            for idx in range(0, len(raw) - 1, 2):
                field = str(raw[idx])
                if field in parsed:
                    parsed[field] = float(raw[idx + 1] or 0.0)
            return parsed
        return {"LONG": 0.0, "SHORT": 0.0}

    def _evict_expired_mem_liqs(self, current_bucket: int, window_minutes: int = 15) -> None:
        cutoff = current_bucket - (window_minutes - 1)
        expired = []
        for key in self._mem_liqs:
            try:
                bucket = int(key.rsplit(":", 1)[1])
                if bucket < cutoff:
                    expired.append(key)
            except (IndexError, ValueError):
                expired.append(key)
        for key in expired:
            del self._mem_liqs[key]

    def append_metric_point_local(
        self,
        symbol: str,
        oi_usd: float,
        price: float,
        max_points: int = 240,
        extra: Optional[Dict[str, Any]] = None,
    ) -> List[Dict]:
        """Fast in-memory rolling window update used during 500-symbol bulk scans."""
        point: Dict[str, Any] = {"ts": int(time.time()), "oi": oi_usd, "p": price}
        if extra:
            point.update(extra)
        if symbol not in self._mem_history or self._mem_history[symbol].maxlen != max_points:
            self._mem_history[symbol] = deque(
                list(self._mem_history.get(symbol, [])), maxlen=max_points
            )
        self._mem_history[symbol].append(point)
        return list(self._mem_history[symbol])

    def get_15m_liquidations_local(self, symbol: str) -> Dict[str, float]:
        current_bucket = int(time.time() // 60)
        self._evict_expired_mem_liqs(current_bucket)
        totals = {"LONG": 0.0, "SHORT": 0.0}
        for b in range(current_bucket - 14, current_bucket + 1):
            mem = self._mem_liqs.get(f"sq:liq:{symbol}:{b}")
            if mem:
                totals["LONG"] += float(mem.get("LONG", 0.0))
                totals["SHORT"] += float(mem.get("SHORT", 0.0))
        return totals

    async def append_metric_point(
        self,
        symbol: str,
        oi_usd: float,
        price: float,
        max_points: int = 240,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Stores a 1-hour rolling window (240 points @ 15s interval) in Redis or Upstash REST."""
        point: Dict[str, Any] = {"ts": int(time.time()), "oi": oi_usd, "p": price}
        if extra:
            point.update(extra)
        key = f"sq:hist:{symbol}"
        encoded = json.dumps(point)

        if self.client is not None:
            try:
                async with self.client.pipeline(transaction=True) as pipe:
                    pipe.rpush(key, encoded)
                    pipe.ltrim(key, -max_points, -1)
                    pipe.expire(key, 7200)
                    await pipe.execute()
                return
            except Exception as exc:
                print(f"[UpstashStateStore] Redis append fallback ({symbol}): {exc}")
        elif self.uses_rest:
            try:
                await self._rest_pipeline(
                    [
                        ["RPUSH", key, encoded],
                        ["LTRIM", key, -max_points, -1],
                        ["EXPIRE", key, 7200],
                    ]
                )
                return
            except Exception as exc:
                print(f"[UpstashStateStore] Upstash REST append fallback ({symbol}): {exc}")

        if symbol not in self._mem_history or self._mem_history[symbol].maxlen != max_points:
            self._mem_history[symbol] = deque(
                list(self._mem_history.get(symbol, [])), maxlen=max_points
            )
        self._mem_history[symbol].append(point)

    async def get_history(self, symbol: str) -> List[Dict]:
        key = f"sq:hist:{symbol}"
        if self.client is not None:
            try:
                raw = await self.client.lrange(key, 0, -1)
                return [json.loads(item) for item in raw]
            except Exception as exc:
                print(f"[UpstashStateStore] Redis history fallback ({symbol}): {exc}")
        elif self.uses_rest:
            try:
                raw = await self._rest_command("LRANGE", key, 0, -1)
                return [json.loads(item) for item in (raw or [])]
            except Exception as exc:
                print(f"[UpstashStateStore] Upstash REST history fallback ({symbol}): {exc}")
        return list(self._mem_history.get(symbol, []))

    async def record_liquidation(
        self, symbol: str, side: str, usd_notional: float
    ) -> None:
        """Increments 1-minute liquidation bucket for a rolling 15-minute window."""
        if side not in ("LONG", "SHORT") or usd_notional <= 0:
            return

        bucket = int(time.time() // 60)
        key = f"sq:liq:{symbol}:{bucket}"
        self._evict_expired_mem_liqs(bucket)
        self._mem_liqs[key][side] += usd_notional

        if self.client is not None:
            try:
                async with self.client.pipeline(transaction=True) as pipe:
                    pipe.hincrbyfloat(key, side, usd_notional)
                    pipe.expire(key, 1200)
                    await pipe.execute()
                return
            except Exception as exc:
                print(f"[UpstashStateStore] Redis liq fallback ({symbol}): {exc}")
        elif self.uses_rest:
            try:
                await self._rest_pipeline(
                    [
                        ["HINCRBYFLOAT", key, side, str(usd_notional)],
                        ["EXPIRE", key, 1200],
                    ]
                )
                return
            except Exception as exc:
                print(f"[UpstashStateStore] Upstash REST liq fallback ({symbol}): {exc}")

    async def get_15m_liquidations(self, symbol: str) -> Dict[str, float]:
        current_bucket = int(time.time() // 60)
        keys = [f"sq:liq:{symbol}:{b}" for b in range(current_bucket - 14, current_bucket + 1)]

        if self.client is not None:
            try:
                async with self.client.pipeline(transaction=False) as pipe:
                    for key in keys:
                        pipe.hgetall(key)
                    results = await pipe.execute()
                totals = {"LONG": 0.0, "SHORT": 0.0}
                for data in results:
                    parsed = self._parse_hgetall_result(data)
                    totals["LONG"] += parsed["LONG"]
                    totals["SHORT"] += parsed["SHORT"]
                return totals
            except Exception as exc:
                print(f"[UpstashStateStore] Redis get_15m_liquidations fallback ({symbol}): {exc}")
        elif self.uses_rest:
            try:
                results = await self._rest_pipeline([["HGETALL", key] for key in keys])
                totals = {"LONG": 0.0, "SHORT": 0.0}
                for data in results:
                    parsed = self._parse_hgetall_result(data)
                    totals["LONG"] += parsed["LONG"]
                    totals["SHORT"] += parsed["SHORT"]
                return totals
            except Exception as exc:
                print(
                    f"[UpstashStateStore] Upstash REST get_15m_liquidations fallback ({symbol}): {exc}"
                )

        self._evict_expired_mem_liqs(current_bucket)
        totals = {"LONG": 0.0, "SHORT": 0.0}
        for key in keys:
            mem = self._mem_liqs.get(key)
            if mem:
                totals["LONG"] += float(mem.get("LONG", 0.0))
                totals["SHORT"] += float(mem.get("SHORT", 0.0))
        return totals

    async def can_send_ai_alert(self, symbol: str, cooldown_sec: int = 900) -> bool:
        """Atomic cooldown lock so Gemini Flash free quota is never spammed."""
        key = f"sq:cooldown:{symbol}"
        if self.client is not None:
            try:
                acquired = await self.client.set(key, "1", ex=cooldown_sec, nx=True)
                return bool(acquired)
            except Exception as exc:
                print(f"[UpstashStateStore] Redis cooldown fallback ({symbol}): {exc}")
        elif self.uses_rest:
            try:
                result = await self._rest_command("SET", key, "1", "EX", cooldown_sec, "NX")
                return result == "OK"
            except Exception as exc:
                print(f"[UpstashStateStore] Upstash REST cooldown fallback ({symbol}): {exc}")

        now = time.time()
        expires_at = self._mem_cooldowns.get(symbol, 0.0)
        if now >= expires_at:
            self._mem_cooldowns[symbol] = now + cooldown_sec
            return True
        return False

    async def get_config_value(self, key: str) -> Optional[str]:
        redis_key = f"sq:cfg:{key}"
        if self.client is not None:
            try:
                return await self.client.get(redis_key)
            except Exception as exc:
                print(f"[UpstashStateStore] Redis get_config fallback ({key}): {exc}")
        elif self.uses_rest:
            try:
                val = await self._rest_command("GET", redis_key)
                return str(val) if val is not None else None
            except Exception as exc:
                print(f"[UpstashStateStore] Upstash REST get_config fallback ({key}): {exc}")
        return self._mem_kv.get(redis_key)

    async def set_config_value(self, key: str, value: str) -> None:
        redis_key = f"sq:cfg:{key}"
        if self.client is not None:
            try:
                await self.client.set(redis_key, value)
                return
            except Exception as exc:
                print(f"[UpstashStateStore] Redis set_config fallback ({key}): {exc}")
        elif self.uses_rest:
            try:
                await self._rest_command("SET", redis_key, value)
                return
            except Exception as exc:
                print(f"[UpstashStateStore] Upstash REST set_config fallback ({key}): {exc}")
        self._mem_kv[redis_key] = value

    async def get_watchlist(self, default_symbols: List[str]) -> List[str]:
        raw = await self.get_config_value("watchlist")
        if not raw:
            return list(default_symbols)
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list) and parsed:
                return [str(s).strip().upper() for s in parsed if str(s).strip()]
        except Exception:
            pass
        return list(default_symbols)

    async def save_watchlist(self, symbols: List[str]) -> None:
        await self.set_config_value("watchlist", json.dumps(list(symbols)))

    async def get_alert_threshold(self, default_threshold: float = 75.0) -> float:
        raw = await self.get_config_value("alert_threshold")
        if raw is None:
            return default_threshold
        try:
            return float(raw)
        except ValueError:
            return default_threshold

    async def save_alert_threshold(self, threshold: float) -> None:
        await self.set_config_value("alert_threshold", str(threshold))

    async def close(self) -> None:
        if self.client is not None:
            await self.client.aclose()
        if self._owns_http_client and self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None
            self._owns_http_client = False
