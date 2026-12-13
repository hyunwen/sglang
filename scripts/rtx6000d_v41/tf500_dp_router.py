"""Multi-protocol prefix-sticky Data-Parallel (DP) router for SGLang TP8+DP8.

Routes multi-turn Agent requests with shared conversation prefixes to the same
SGLang DP rank via ``X-Data-Parallel-Rank`` / ``x-override-routed-dp-rank`` so
per-rank RadixCache stays hot across all OpenAI & Anthropic protocols:

- ``/v1/chat/completions`` (OpenAI Chat / Kilo / Pi / Cline / OpenCode)
- ``/v1/messages`` (Anthropic Messages / Claude Code)
- ``/v1/responses`` (OpenAI Responses / Codex)
- ``/v1/completions`` (Legacy Completions)

Key fixes vs. naive chat-only prefix hashing
--------------------------------------------
1. Includes ``/v1/messages`` in ``ROUTABLE_PATHS`` and normalizes trailing ``/``.
2. Strips rolling volatile fields before hashing (Anthropic ``cache_control`` on
   messages & tools; Responses item ``status`` and message ``id``).
3. Canonicalizes plain string content ``"..."`` and single text blocks
   ``[{"type": "text"|"input_text"|"output_text", "text": "..."}]`` so Turn-1
   string ``input`` aligns with Turn-2 list ``input`` on ``/v1/responses`` (up
   to 512 items).
4. Uses 4-tier affinity lookup (longest prefix wins, skipping pure
   ``system``/``developer`` prefixes to avoid Rank-0 hotspots):
   (1) ``previous_response_id`` pinned response ID (``resp_...`` / ``resp-...``)
   (2) Primary prefix hashes (with canonicalized ``tools``)
   (3) Explicit per-session keys (``prompt_cache_key``, ``conversation``,
       Claude Code ``metadata.user_id`` containing ``_session_``, and HTTP
       ``session_id`` / ``x-session-id`` / ``x-conversation-id`` / ``x-thread-id``)
   (4) Tool-agnostic prefix hashes (rescues dynamic tool growth such as
       Claude Code ``ToolSearch`` / ``tool_addition`` mid-session)
5. Progressive prefix boundaries (256, 1024, 4096...) for ``/v1/completions``.

Environment variables
---------------------
  TF500_PROXY_STICKY_DP           "1" (default) enables sticky routing; "0" disables.
  TF500_PROXY_DP_SIZE             Number of DP ranks (default "8"). <= 1 disables.
  TF500_PROXY_STICKY_MAX_ENTRIES  Max LRU entries (default "100000").
  TF500_PROXY_STICKY_TTL_S        LRU entry TTL in seconds (default "7200").
  TF500_PROXY_STICKY_MAX_INFLIGHT Hard inflight cap per rank before fallback (default "8").
  TF500_PROXY_STICKY_MAX_SKEW     Max inflight skew vs least-loaded rank (default "4").
  TF500_PROXY_STICKY_MISS_POLICY  "least_loaded" (default) or "hash" (deterministic anchor hash on miss).
  TF500_PROXY_STICKY_NOKEY_RANK   Fixed rank for keyless requests ("-1" default = least_loaded; or 0..dp_size-1).
  TF500_PROXY_STICKY_FALLBACK_MIGRATE "0" (default, do not migrate LRU on overload_fallback) or "1" (legacy).

Proxy integration notes
-----------------------
- Run the API proxy as a single process (in-memory LRU is not shared across workers).
- When deciding whether to parse >64 KB request bodies for routing, check
  ``path.rstrip("/") in ROUTABLE_PATHS``.
- Pass ``response_id=extract_response_id(raw_resp)`` (or SSE-captured id) into
  ``router.release(lease, ok=..., response_id=...)`` for ``previous_response_id`` pinning.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json
import os
import threading
import time

ROUTABLE_PATHS = {
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/messages",
}
HEADER_DP_RANK = "X-Data-Parallel-Rank"
HEADER_OVERRIDE_DP_RANK = "x-override-routed-dp-rank"
SYSTEM_ROLES = {"system", "developer"}

VOLATILE_CONTENT_KEYS = frozenset({"cache_control"})
VOLATILE_RESP_ITEM_KEYS = frozenset({"cache_control", "status"})
SESSION_HEADER_NAMES = frozenset({
    "session_id",
    "x-session-id",
    "x-conversation-id",
    "x-thread-id",
})


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() not in ("0", "false", "off", "no")


def _env_int(name: str, default: int, minimum: int | None = 0) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return max(minimum, value) if minimum is not None else value


def _env_miss_policy(name: str, default: str = "least_loaded") -> str:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    return val if val in ("least_loaded", "hash") else default


def _canonical_bytes(value) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _step_hash(prev: bytes, payload: bytes) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    h.update(prev)
    h.update(b"\x00")
    h.update(payload)
    return h.digest()


def _strip_volatile(value, drop_keys: frozenset[str] = VOLATILE_CONTENT_KEYS):
    if isinstance(value, dict):
        return {k: _strip_volatile(v, drop_keys) for k, v in value.items() if k not in drop_keys}
    if isinstance(value, list):
        return [_strip_volatile(item, drop_keys) for item in value]
    return value


def _normalize_content(content):
    cleaned = _strip_volatile(content, VOLATILE_CONTENT_KEYS)
    if isinstance(cleaned, list):
        norm_blocks = []
        for block in cleaned:
            if (
                isinstance(block, dict)
                and block.get("type") in ("text", "input_text", "output_text")
                and isinstance(block.get("text"), str)
            ):
                b = dict(block)
                b["type"] = "text"
                norm_blocks.append(b)
            else:
                norm_blocks.append(block)
        if (
            len(norm_blocks) == 1
            and isinstance(norm_blocks[0], dict)
            and norm_blocks[0].get("type") == "text"
            and set(norm_blocks[0].keys()) == {"type", "text"}
        ):
            return norm_blocks[0]["text"]
        return norm_blocks
    return cleaned


def _normalize_chat_msg(msg: dict) -> tuple[str, dict]:
    role = str(msg.get("role") or "").lower()
    norm = {"role": role, "content": _normalize_content(msg.get("content"))}
    for opt_key in ("name", "tool_call_id", "tool_calls"):
        if msg.get(opt_key) is not None:
            norm[opt_key] = _strip_volatile(msg.get(opt_key), VOLATILE_CONTENT_KEYS)
    return role, norm


def _normalize_response_item(item) -> tuple[str, dict] | None:
    if isinstance(item, str):
        return "user", {"role": "user", "content": item}
    if not isinstance(item, dict):
        return None
    if item.get("role") is not None and item.get("type") in (None, "message"):
        role = str(item.get("role") or "").lower()
        return role, {"role": role, "content": _normalize_content(item.get("content"))}
    cleaned = _strip_volatile(item, VOLATILE_RESP_ITEM_KEYS)
    return str(cleaned.get("role") or "").lower(), cleaned


def _progressive_boundaries(total: int, initial: tuple[int, ...], step: int) -> list[int]:
    bounds = [b for b in initial if b < total]
    last = bounds[-1] if bounds else 0
    cur = step if (last < step and total > step) else (last + step)
    while cur < total:
        bounds.append(cur)
        cur += step
    bounds.append(total)
    return bounds


def _hash_messages(messages: list, *, seed: bytes, tools=None, include_tools: bool = True) -> list[bytes]:
    if include_tools:
        clean_tools = _strip_volatile(tools, VOLATILE_CONTENT_KEYS) if tools is not None else None
        digest = _step_hash(seed, _canonical_bytes(clean_tools) if clean_tools is not None else b"")
    else:
        digest = seed
    eligible: list[bytes] = []
    seen_non_system = False
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role, norm = _normalize_chat_msg(msg)
        digest = _step_hash(digest, _canonical_bytes(norm))
        if role not in SYSTEM_ROLES:
            seen_non_system = True
        if seen_non_system:
            eligible.append(digest)
    return eligible


def _hash_response_items(items: list, *, seed: bytes, tools=None, include_tools: bool = True) -> list[bytes]:
    if include_tools:
        clean_tools = _strip_volatile(tools, VOLATILE_CONTENT_KEYS) if tools is not None else None
        digest = _step_hash(seed, _canonical_bytes(clean_tools) if clean_tools is not None else b"")
    else:
        digest = seed
    eligible: list[bytes] = []
    seen_non_system = False
    for raw_item in items[:512]:
        parsed = _normalize_response_item(raw_item)
        if parsed is None:
            continue
        role, norm = parsed
        digest = _step_hash(digest, _canonical_bytes(norm))
        if role not in SYSTEM_ROLES:
            seen_non_system = True
        if seen_non_system:
            eligible.append(digest)
    return eligible


def extract_prefix_hashes(payload: dict, path: str) -> list[bytes]:
    """Compute cumulative prefix digests across Chat, Anthropic Messages, Responses, and Completions."""
    if not isinstance(payload, dict):
        return []
    norm_path = path.rstrip("/") if isinstance(path, str) else ""

    messages = payload.get("messages")
    if isinstance(messages, list) and messages:
        return _hash_messages(messages, seed=b"chat:v1", tools=payload.get("tools"), include_tools=True)

    prompt = payload.get("prompt")
    if prompt is None and norm_path == "/v1/responses":
        prompt = payload.get("input")

    if norm_path == "/v1/responses":
        if isinstance(prompt, str) and prompt:
            return _hash_response_items([prompt], seed=b"resp:v1", tools=payload.get("tools"), include_tools=True)
        if isinstance(prompt, list) and prompt and any(isinstance(x, (dict, str)) for x in prompt[:4]):
            return _hash_response_items(prompt, seed=b"resp:v1", tools=payload.get("tools"), include_tools=True)

    if isinstance(prompt, list) and prompt and all(isinstance(x, dict) for x in prompt[:4]):
        return _hash_response_items(prompt, seed=b"resp:v1", tools=payload.get("tools"), include_tools=True)

    if isinstance(prompt, str) and len(prompt) >= 64:
        bounds = _progressive_boundaries(len(prompt), (256, 1024, 4096), 4096)
        digest = b"prompt:str:v1"
        eligible: list[bytes] = []
        prev = 0
        for end in bounds:
            digest = _step_hash(digest, prompt[prev:end].encode("utf-8", "replace"))
            eligible.append(digest)
            prev = end
        return eligible

    if isinstance(prompt, list) and prompt and all(isinstance(x, int) for x in prompt[:16]):
        if len(prompt) < 64:
            return []
        bounds = _progressive_boundaries(len(prompt), (64, 256, 1024), 1024)
        digest = b"prompt:ids:v1"
        eligible = []
        prev = 0
        for end in bounds:
            digest = _step_hash(digest, _canonical_bytes(prompt[prev:end]))
            eligible.append(digest)
            prev = end
        return eligible

    return []


def extract_response_id(raw_body: bytes | None) -> str | None:
    """Extract `/v1/responses` response ID (`resp_...` or `resp-...`) from JSON or SSE payload."""
    if not raw_body:
        return None
    try:
        parsed = json.loads(raw_body)
        if isinstance(parsed, dict):
            rid = parsed.get("id")
            if isinstance(rid, str) and rid and (
                parsed.get("object") == "response" or rid.startswith(("resp_", "resp-"))
            ):
                return rid
            resp = parsed.get("response")
            if isinstance(resp, dict) and isinstance(resp.get("id"), str) and resp["id"]:
                return resp["id"]
    except ValueError:
        pass
    for line in raw_body.splitlines():
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        chunk = line[5:].lstrip(b" ")
        if not chunk or chunk == b"[DONE]":
            continue
        if b'"response"' not in chunk and b'"resp_' not in chunk and b'"resp-' not in chunk:
            continue
        try:
            evt = json.loads(chunk)
        except ValueError:
            continue
        if isinstance(evt, dict):
            resp = evt.get("response")
            if isinstance(resp, dict) and isinstance(resp.get("id"), str) and resp["id"]:
                return resp["id"]
    return None


def extract_routing_keys(
    payload: dict | None,
    path: str,
    headers=None,
) -> tuple[list[bytes], list[bytes], list[bytes], list[bytes]]:
    """Return tiered affinity keys: (pinned_keys, primary_hashes, session_keys, fallback_hashes)."""
    pinned_keys: list[bytes] = []
    session_keys: list[bytes] = []
    fallback_hashes: list[bytes] = []
    primary_hashes = extract_prefix_hashes(payload, path) if isinstance(payload, dict) else []
    if isinstance(payload, dict):
        prev_resp = payload.get("previous_response_id")
        if isinstance(prev_resp, str) and prev_resp.strip():
            pinned_keys.append(_step_hash(b"resp_id:v1", prev_resp.strip().encode("utf-8")))
        pcache_key = payload.get("prompt_cache_key")
        if isinstance(pcache_key, str) and pcache_key.strip():
            session_keys.append(_step_hash(b"pcache_key:v1", pcache_key.strip().encode("utf-8")))
        conv = payload.get("conversation")
        if isinstance(conv, str) and conv.strip():
            session_keys.append(_step_hash(b"conv:v1", conv.strip().encode("utf-8")))
        elif isinstance(conv, dict) and isinstance(conv.get("id"), str) and conv["id"].strip():
            session_keys.append(_step_hash(b"conv:v1", conv["id"].strip().encode("utf-8")))
        meta = payload.get("metadata")
        if isinstance(meta, dict):
            uid = meta.get("user_id")
            if isinstance(uid, str) and "_session_" in uid:
                session_keys.append(_step_hash(b"cc_sess:v1", uid.strip().encode("utf-8")))
        norm_path = path.rstrip("/") if isinstance(path, str) else ""
        messages = payload.get("messages")
        if isinstance(messages, list) and messages:
            fallback_hashes = _hash_messages(messages, seed=b"chat_notools:v1", include_tools=False)
        elif norm_path == "/v1/responses":
            inp = payload.get("input")
            if isinstance(inp, str) and inp:
                fallback_hashes = _hash_response_items([inp], seed=b"resp_notools:v1", include_tools=False)
            elif isinstance(inp, list) and inp and any(isinstance(x, (dict, str)) for x in inp[:4]):
                fallback_hashes = _hash_response_items(inp, seed=b"resp_notools:v1", include_tools=False)
    if headers:
        items = headers.items() if hasattr(headers, "items") else ()
        for k, v in items:
            if isinstance(k, str) and k.lower() in SESSION_HEADER_NAMES and isinstance(v, str) and v.strip():
                session_keys.append(_step_hash(b"hdr_sess:v1", f"{k.lower()}:{v.strip()}".encode("utf-8")))
    return pinned_keys, primary_hashes, session_keys, fallback_hashes


def extract_client_dp_rank(headers: dict, payload: dict | None, dp_size: int) -> int | None:
    """Return explicit client-requested DP rank if valid, else None."""
    if dp_size <= 0:
        return None
    if headers:
        for name, value in headers.items():
            low = name.lower()
            if low in ("x-data-parallel-rank", "x-override-routed-dp-rank"):
                try:
                    rank = int(str(value).strip())
                except (TypeError, ValueError):
                    continue
                if 0 <= rank < dp_size:
                    return rank
    if isinstance(payload, dict) and payload.get("routed_dp_rank") is not None:
        try:
            rank = int(payload["routed_dp_rank"])
        except (TypeError, ValueError):
            return None
        if 0 <= rank < dp_size:
            return rank
    return None


@dataclass
class RouteLease:
    rank: int | None
    reason: str
    inject_headers: bool = False
    hashes: list[bytes] = field(default_factory=list)
    extra_keys: list[bytes] = field(default_factory=list)
    est_tokens: int = 0
    tracked: bool = False
    released: bool = False


class PrefixStickyDPRouter:
    """Thread-safe multi-protocol prefix-sticky DP router with anti-hotspot & overload guard."""

    def __init__(
        self,
        dp_size: int | None = None,
        max_entries: int | None = None,
        ttl_s: float | None = None,
        max_inflight: int | None = None,
        max_skew: int | None = None,
        enabled: bool | None = None,
        miss_policy: str | None = None,
        nokey_rank: int | None = None,
        fallback_migrate: bool | None = None,
        clock=time.monotonic,
    ):
        self._explicit_enabled = enabled
        self._explicit_dp_size = dp_size
        self.dp_size = dp_size if dp_size is not None else _env_int("TF500_PROXY_DP_SIZE", 8, 1)
        self.max_entries = max_entries if max_entries is not None else _env_int("TF500_PROXY_STICKY_MAX_ENTRIES", 100000, 16)
        self.ttl_s = float(ttl_s if ttl_s is not None else _env_int("TF500_PROXY_STICKY_TTL_S", 7200, 1))
        self.max_inflight = max_inflight if max_inflight is not None else _env_int("TF500_PROXY_STICKY_MAX_INFLIGHT", 8, 1)
        self.max_skew = max_skew if max_skew is not None else _env_int("TF500_PROXY_STICKY_MAX_SKEW", 4, 1)
        raw_policy = (miss_policy or "").strip().lower() if miss_policy is not None else _env_miss_policy("TF500_PROXY_STICKY_MISS_POLICY", "least_loaded")
        self.miss_policy = raw_policy if raw_policy in ("least_loaded", "hash") else "least_loaded"
        raw_nokey = nokey_rank if nokey_rank is not None else _env_int("TF500_PROXY_STICKY_NOKEY_RANK", -1, None)
        self.nokey_rank = raw_nokey if 0 <= raw_nokey < self.dp_size else -1
        self.fallback_migrate = (
            bool(fallback_migrate)
            if fallback_migrate is not None
            else _env_bool("TF500_PROXY_STICKY_FALLBACK_MIGRATE", False)
        )
        self._clock = clock

        self._lock = threading.Lock()
        self._lru: OrderedDict[bytes, tuple[int, float]] = OrderedDict()
        self._inflight_reqs: list[int] = [0] * self.dp_size
        self._inflight_tokens: list[int] = [0] * self.dp_size
        self._rr_cursor: int = 0

        self._hits = 0
        self._misses = 0
        self._overload_fallbacks = 0
        self._client_overrides = 0
        self._disabled_count = 0

    def is_enabled(self) -> bool:
        if self._explicit_enabled is not None:
            return bool(self._explicit_enabled) and self.dp_size > 1
        return _env_bool("TF500_PROXY_STICKY_DP", True) and self.dp_size > 1

    def reset(self) -> None:
        with self._lock:
            self._lru.clear()
            self._inflight_reqs = [0] * self.dp_size
            self._inflight_tokens = [0] * self.dp_size
            self._rr_cursor = 0
            self._hits = 0
            self._misses = 0
            self._overload_fallbacks = 0
            self._client_overrides = 0
            self._disabled_count = 0

    def _pick_least_loaded_locked(self) -> int:
        n = self.dp_size
        cursor = self._rr_cursor
        best_rank = cursor
        best_key = (self._inflight_reqs[cursor], self._inflight_tokens[cursor], 0)
        for offset in range(1, n):
            r = (cursor + offset) % n
            key = (self._inflight_reqs[r], self._inflight_tokens[r], offset)
            if key < best_key:
                best_key = key
                best_rank = r
        self._rr_cursor = (best_rank + 1) % n
        return best_rank

    def _lookup_longest_locked(self, hashes: list[bytes], now: float) -> int | None:
        for h in reversed(hashes):
            entry = self._lru.get(h)
            if entry is None:
                continue
            rank, ts = entry
            if now - ts > self.ttl_s:
                del self._lru[h]
                continue
            if 0 <= rank < self.dp_size:
                self._lru.move_to_end(h)
                return rank
        return None

    def _record_hashes_locked(self, hashes: list[bytes], rank: int, now: float) -> None:
        if not hashes or not (0 <= rank < self.dp_size):
            return
        for h in hashes:
            self._lru[h] = (rank, now)
            self._lru.move_to_end(h)
        while len(self._lru) > self.max_entries:
            self._lru.popitem(last=False)

    def acquire(
        self,
        path: str,
        headers: dict,
        payload: dict | None,
        raw_len: int = 0,
    ) -> RouteLease:
        norm_path = path.rstrip("/") if isinstance(path, str) else ""
        if norm_path not in ROUTABLE_PATHS:
            return RouteLease(rank=None, reason="passthrough")

        est_tokens = max(1, int(raw_len) // 4) if raw_len > 0 else 1
        pinned_keys, hashes, session_keys, fallback_hashes = extract_routing_keys(
            payload, norm_path, headers=headers
        )

        client_rank = extract_client_dp_rank(headers, payload, self.dp_size)
        if client_rank is not None:
            with self._lock:
                self._inflight_reqs[client_rank] += 1
                self._inflight_tokens[client_rank] += est_tokens
                self._client_overrides += 1
            return RouteLease(
                rank=client_rank,
                reason="client_override",
                inject_headers=False,
                hashes=hashes,
                extra_keys=session_keys + fallback_hashes,
                est_tokens=est_tokens,
                tracked=True,
            )

        if not self.is_enabled():
            with self._lock:
                self._disabled_count += 1
            return RouteLease(rank=None, reason="disabled")

        now = self._clock()
        has_any_key = bool(pinned_keys or hashes or session_keys or fallback_hashes)
        # Stable anchor for deterministic hash-on-miss: prefer explicit session key, else first non-system prefix hash.
        anchor_key = (
            session_keys[0]
            if session_keys
            else (hashes[0] if hashes else (fallback_hashes[0] if fallback_hashes else None))
        )
        with self._lock:
            hit_rank = self._lookup_longest_locked(pinned_keys, now)
            if hit_rank is None:
                hit_rank = self._lookup_longest_locked(hashes, now)
            if hit_rank is None:
                hit_rank = self._lookup_longest_locked(session_keys, now)
            if hit_rank is None:
                hit_rank = self._lookup_longest_locked(fallback_hashes, now)

            min_reqs = min(self._inflight_reqs)
            if hit_rank is not None:
                overloaded = (
                    self._inflight_reqs[hit_rank] >= self.max_inflight
                    or (self._inflight_reqs[hit_rank] - min_reqs) >= self.max_skew
                )
                if overloaded:
                    rank = self._pick_least_loaded_locked()
                    reason = "overload_fallback"
                    self._overload_fallbacks += 1
                else:
                    rank = hit_rank
                    reason = "sticky_hit"
                    self._hits += 1
            elif not has_any_key and self.nokey_rank >= 0:
                target = self.nokey_rank
                overloaded = (
                    self._inflight_reqs[target] >= self.max_inflight
                    or (self._inflight_reqs[target] - min_reqs) >= self.max_skew
                )
                if overloaded:
                    rank = self._pick_least_loaded_locked()
                    reason = "overload_fallback"
                    self._overload_fallbacks += 1
                else:
                    rank = target
                    reason = "nokey_pinned"
                    self._misses += 1
            elif self.miss_policy == "hash" and anchor_key is not None:
                target = int.from_bytes(anchor_key[:8], "big") % self.dp_size
                overloaded = (
                    self._inflight_reqs[target] >= self.max_inflight
                    or (self._inflight_reqs[target] - min_reqs) >= self.max_skew
                )
                if overloaded:
                    rank = self._pick_least_loaded_locked()
                    reason = "overload_fallback"
                    self._overload_fallbacks += 1
                else:
                    rank = target
                    reason = "hash_miss"
                    self._misses += 1
            else:
                rank = self._pick_least_loaded_locked()
                reason = "least_loaded"
                self._misses += 1

            self._inflight_reqs[rank] += 1
            self._inflight_tokens[rank] += est_tokens

        return RouteLease(
            rank=rank,
            reason=reason,
            inject_headers=True,
            hashes=hashes,
            extra_keys=session_keys + fallback_hashes,
            est_tokens=est_tokens,
            tracked=True,
        )

    def release(
        self,
        lease: RouteLease | None,
        ok: bool = True,
        *,
        response_id: str | None = None,
    ) -> None:
        if lease is None or lease.released or not lease.tracked or lease.rank is None:
            return
        lease.released = True
        now = self._clock()
        with self._lock:
            r = lease.rank
            if 0 <= r < self.dp_size:
                self._inflight_reqs[r] = max(0, self._inflight_reqs[r] - 1)
                self._inflight_tokens[r] = max(0, self._inflight_tokens[r] - lease.est_tokens)
                if ok:
                    migrate = (lease.reason != "overload_fallback") or self.fallback_migrate
                    if migrate:
                        if lease.extra_keys:
                            self._record_hashes_locked(lease.extra_keys, r, now)
                        if lease.hashes:
                            self._record_hashes_locked(lease.hashes, r, now)
                    if isinstance(response_id, str) and response_id.strip():
                        resp_key = _step_hash(b"resp_id:v1", response_id.strip().encode("utf-8"))
                        self._record_hashes_locked([resp_key], r, now)

    def stats(self) -> dict:
        with self._lock:
            routed = self._hits + self._misses + self._overload_fallbacks
            hit_rate = round(100.0 * self._hits / routed, 1) if routed > 0 else 0.0
            return {
                "enabled": self.is_enabled(),
                "dp_size": self.dp_size,
                "miss_policy": self.miss_policy,
                "nokey_rank": self.nokey_rank,
                "fallback_migrate": self.fallback_migrate,
                "lru_size": len(self._lru),
                "inflight_reqs": list(self._inflight_reqs),
                "hits": self._hits,
                "misses": self._misses,
                "overload_fallbacks": self._overload_fallbacks,
                "client_overrides": self._client_overrides,
                "disabled_count": self._disabled_count,
                "sticky_hit_rate_pct": hit_rate,
            }


def _self_test() -> None:
    router = PrefixStickyDPRouter(dp_size=8, enabled=True)

    # 1. Anthropic /v1/messages: rolling cache_control + dynamic tool growth + trailing slash
    m1 = {
        "model": "DeepSeek-V4.1-Flash-1017",
        "system": [{"type": "text", "text": "Shared system", "cache_control": {"type": "ephemeral"}}],
        "tools": [{"name": "Bash", "cache_control": {"type": "ephemeral"}}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Inspect bug", "cache_control": {"type": "ephemeral"}}]},
        ],
    }
    l1 = router.acquire("/v1/messages", {}, m1, raw_len=1000)
    assert l1.reason == "least_loaded" and l1.rank is not None
    router.release(l1, ok=True)

    m2 = {
        "model": "DeepSeek-V4.1-Flash-1017",
        "system": [{"type": "text", "text": "Shared system"}],
        "tools": [{"name": "Bash"}, {"name": "Grep", "cache_control": {"type": "ephemeral"}}],
        "messages": [
            {"role": "user", "content": "Inspect bug"},
            {"role": "assistant", "content": [{"type": "text", "text": "Checking"}]},
            {"role": "user", "content": [{"type": "text", "text": "Fix it", "cache_control": {"type": "ephemeral"}}]},
        ],
    }
    l2 = router.acquire("/v1/messages/", {}, m2, raw_len=1500)
    assert l2.reason == "sticky_hit" and l2.rank == l1.rank
    router.release(l2, ok=True)

    # 2. OpenAI /v1/responses: Turn-1 str -> Turn-2 list + prompt_cache_key + previous_response_id
    r1 = router.acquire(
        "/v1/responses",
        {},
        {"model": "DeepSeek-V4.1-Flash-1017", "prompt_cache_key": "codex-sess-1", "input": "Solve task"},
        raw_len=800,
    )
    assert r1.reason == "least_loaded" and r1.rank is not None
    resp_id = extract_response_id(b'{"id":"resp-738c22cb-1","object":"response"}')
    assert resp_id == "resp-738c22cb-1"
    router.release(r1, ok=True, response_id=resp_id)

    r2 = router.acquire(
        "/v1/responses",
        {},
        {
            "model": "DeepSeek-V4.1-Flash-1017",
            "input": [
                {"id": "msg_1", "status": "completed", "type": "message", "role": "user", "content": [{"type": "input_text", "text": "Solve task"}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Next step"}]},
            ],
        },
        raw_len=1200,
    )
    assert r2.reason == "sticky_hit" and r2.rank == r1.rank
    router.release(r2, ok=True)

    r3 = router.acquire("/v1/responses", {}, {"previous_response_id": resp_id, "input": "Fresh"}, raw_len=200)
    assert r3.reason == "sticky_hit" and r3.rank == r1.rank
    router.release(r3, ok=True)

    r4 = router.acquire("/v1/responses", {}, {"prompt_cache_key": "codex-sess-1", "input": "Compacted"}, raw_len=200)
    assert r4.reason == "sticky_hit" and r4.rank == r1.rank
    router.release(r4, ok=True)

    # 3. /v1/completions: <4096-char growing string
    base = "def kernel(x):\n" + ("    x += 1\n" * 30)
    c1 = router.acquire("/v1/completions", {}, {"prompt": base}, raw_len=len(base))
    assert c1.reason == "least_loaded"
    router.release(c1, ok=True)
    c2 = router.acquire("/v1/completions", {}, {"prompt": base + "    return x\n" * 20}, raw_len=len(base) + 300)
    assert c2.reason == "sticky_hit" and c2.rank == c1.rank
    router.release(c2, ok=True)

    # 4. Anti-system-hotspot: different sessions sharing system/tools spread to different ranks
    s1 = router.acquire(
        "/v1/chat/completions",
        {},
        {"messages": [{"role": "system", "content": "Huge shared sys"}, {"role": "user", "content": "Session A"}]},
        raw_len=400,
    )
    router.release(s1, ok=True)
    s2 = router.acquire(
        "/v1/chat/completions",
        {},
        {"messages": [{"role": "system", "content": "Huge shared sys"}, {"role": "user", "content": "Session B"}]},
        raw_len=400,
    )
    assert s2.reason == "least_loaded" and s2.rank != s1.rank
    router.release(s2, ok=True)

    # 5. overload_fallback does NOT migrate session ownership by default (fallback_migrate=False)
    fb_router = PrefixStickyDPRouter(dp_size=4, max_inflight=4, max_skew=2, enabled=True)
    f0 = fb_router.acquire("/v1/chat/completions", {}, {"messages": [{"role": "user", "content": "long-sess"}]}, raw_len=1000)
    home = f0.rank
    fb_router.release(f0, ok=True)
    blockers = [
        fb_router.acquire("/v1/chat/completions", {"X-Data-Parallel-Rank": str(home)}, {"messages": [{"role": "user", "content": f"blk-{i}"}]}, raw_len=200)
        for i in range(2)
    ]
    f1 = fb_router.acquire(
        "/v1/chat/completions",
        {},
        {"messages": [{"role": "user", "content": "long-sess"}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "turn2"}]},
        raw_len=1200,
    )
    assert f1.reason == "overload_fallback" and f1.rank != home
    fb_router.release(f1, ok=True)
    for b in blockers:
        fb_router.release(b, ok=True)
    f2 = fb_router.acquire(
        "/v1/chat/completions",
        {},
        {"messages": [{"role": "user", "content": "long-sess"}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "turn2"}, {"role": "assistant", "content": "done"}, {"role": "user", "content": "turn3"}]},
        raw_len=1500,
    )
    assert f2.reason == "sticky_hit" and f2.rank == home
    fb_router.release(f2, ok=True)

    # 6. miss_policy="hash": deterministic across concurrent cold burst & proxy restart (empty LRU)
    h_router = PrefixStickyDPRouter(dp_size=8, enabled=True, miss_policy="hash")
    hp1 = {"messages": [{"role": "user", "content": "concurrent-root"}]}
    hl1 = h_router.acquire("/v1/chat/completions", {}, hp1, raw_len=500)
    hl2 = h_router.acquire("/v1/chat/completions", {}, hp1, raw_len=500)
    assert hl1.reason == "hash_miss" and hl2.reason == "hash_miss" and hl1.rank == hl2.rank
    h_router.release(hl1, ok=True)
    h_router.release(hl2, ok=True)
    h_router.reset()  # Simulate proxy restart (empty LRU)
    hl3 = h_router.acquire(
        "/v1/chat/completions",
        {},
        {"messages": [{"role": "user", "content": "concurrent-root"}, {"role": "assistant", "content": "r1"}, {"role": "user", "content": "turn2"}]},
        raw_len=900,
    )
    assert hl3.reason == "hash_miss" and hl3.rank == hl1.rank
    h_router.release(hl3, ok=True)

    # 7. nokey_rank pins keyless / system-only requests to fixed rank
    nk_router = PrefixStickyDPRouter(dp_size=8, enabled=True, nokey_rank=3)
    nkl = nk_router.acquire("/v1/chat/completions", {}, {"messages": [{"role": "system", "content": "sys only"}]}, raw_len=100)
    assert nkl.reason == "nokey_pinned" and nkl.rank == 3
    nk_router.release(nkl, ok=True)

    print("tf500_dp_router self-test: PASS", router.stats())


if __name__ == "__main__":
    _self_test()
