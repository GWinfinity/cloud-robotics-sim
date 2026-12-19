"""Redis queue worker with legacy and lease-based reliable consumption modes.

Legacy mode preserves ``BRPOP`` + ``RPUSH`` semantics for callers whose client
only implements those operations. Reliable mode is used automatically for real
Redis clients (or explicitly via ``reliable=True``): tasks move atomically from
the ready list to ``<queue>:processing`` with attempt-token leases, cooperative
cancellation, retries/DLQ and bounded Redis result messages. Large results live
in an ``ArtifactStore`` and are referenced by sha256.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import os
import re
import signal
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from cloud_robotics_sim.runtime.artifacts import (
    ArtifactError,
    ArtifactRef,
    ArtifactStore,
    validate_artifact_key,
    validate_sha256,
)
from cloud_robotics_sim.runtime.skills import SkillError

logger = logging.getLogger(__name__)

DEFAULT_QUEUE = "sim-tasks-cpu"
RESULTS_KEY = "sim-results"
DEFAULT_POLL_INTERVAL = 2.0
MAX_TASK_PAYLOAD_BYTES = 256 * 1024
MAX_ERROR_CHARS = 4000
DEFAULT_INLINE_RESULT_BYTES = 4096
DEFAULT_MAX_RESULT_MESSAGE_BYTES = 16 * 1024
DEFAULT_DONE_TTL_S = 7 * 24 * 3600
CLAIM_SCRIPT = """
local function short_hash(text)
  local h = 0
  for i = 1, #text do
    h = (h * 131 + string.byte(text, i)) % 2147483647
  end
  return string.format("%x", h)
end
local lease_ms = tonumber(ARGV[1])
local worker_id = ARGV[2]
local attempt_ttl = tonumber(ARGV[3])
local token = ARGV[4]
local lease_prefix = ARGV[5]
local lock_prefix = ARGV[6]
local candidates = redis.call("LRANGE", KEYS[1], -64, -1)
for i = #candidates, 1, -1 do
  local raw = candidates[i]
  local ok, decoded = pcall(cjson.decode, raw)
  local task_id = nil
  local idem = nil
  if ok and type(decoded) == "table" then
    task_id = decoded.task_id
    idem = decoded.idempotency_key
  end
  if type(task_id) ~= "string" or task_id == "" then
    task_id = "anon-" .. short_hash(raw)
    idem = "anon-input:" .. #raw .. ":" .. short_hash(raw)
  elseif type(idem) ~= "string" or idem == "" then
    idem = "task:" .. task_id
  end
  local lock_key = lock_prefix .. idem
  if redis.call("SET", lock_key, token, "NX", "PX", lease_ms) then
    local attempt = redis.call("HINCRBY", KEYS[3], task_id, 1)
    redis.call("EXPIRE", KEYS[3], attempt_ttl)
    local wrapper = cjson.encode({
      token = token,
      raw = raw,
      task_id = task_id,
      idem_key = idem,
      attempt = attempt,
      worker_id = worker_id
    })
    redis.call("LREM", KEYS[1], 1, raw)
    redis.call("RPUSH", KEYS[2], wrapper)
    redis.call("SET", lease_prefix .. token, worker_id, "PX", lease_ms)
    return wrapper
  end
end
return false
"""

RENEW_SCRIPT = """
if redis.call("GET", KEYS[1]) == ARGV[2]
   and redis.call("GET", KEYS[2]) == ARGV[1] then
  local lease_ms = tonumber(ARGV[3])
  redis.call("PEXPIRE", KEYS[1], lease_ms)
  redis.call("PEXPIRE", KEYS[2], lease_ms)
  return 1
end
return 0
"""

ACK_SCRIPT = """
if redis.call("GET", KEYS[3]) ~= ARGV[3]
   or redis.call("GET", KEYS[4]) ~= ARGV[1] then
  return 0
end
local removed = redis.call("LREM", KEYS[1], 1, ARGV[2])
if removed == 0 then
  return 0
end
redis.call("DEL", KEYS[3])
redis.call("DEL", KEYS[4])
redis.call("HDEL", KEYS[7], ARGV[8])
redis.call("RPUSH", KEYS[2], ARGV[4])
local result_limit = tonumber(ARGV[7])
if result_limit > 0 then
  redis.call("LTRIM", KEYS[2], -result_limit, -1)
end
local done_ttl = tonumber(ARGV[6])
redis.call("SET", KEYS[5], ARGV[4], "EX", done_ttl)
redis.call("SET", KEYS[6], ARGV[5], "EX", done_ttl)
return 1
"""

REQUEUE_SCRIPT = """
if redis.call("GET", KEYS[5]) ~= ARGV[3]
   or redis.call("GET", KEYS[6]) ~= ARGV[1] then
  return 0
end
local removed = redis.call("LREM", KEYS[2], 1, ARGV[2])
if removed == 0 then
  return 0
end
redis.call("DEL", KEYS[5])
redis.call("DEL", KEYS[6])
if ARGV[4] == "retry" then
  redis.call("LPUSH", KEYS[1], ARGV[5])
  return 1
end
redis.call("HDEL", KEYS[9], ARGV[12])
redis.call("RPUSH", KEYS[3], ARGV[7])
local dlq_limit = tonumber(ARGV[11])
if dlq_limit > 0 then
  redis.call("LTRIM", KEYS[3], -dlq_limit, -1)
end
redis.call("RPUSH", KEYS[4], ARGV[6])
local result_limit = tonumber(ARGV[10])
if result_limit > 0 then
  redis.call("LTRIM", KEYS[4], -result_limit, -1)
end
if ARGV[13] == "1" then
  local done_ttl = tonumber(ARGV[9])
  redis.call("SET", KEYS[7], ARGV[6], "EX", done_ttl)
  redis.call("SET", KEYS[8], ARGV[8], "EX", done_ttl)
end
return 1
"""

REAP_SCRIPT = """
if redis.call("EXISTS", KEYS[3]) == 1 then
  return 0
end
local removed = redis.call("LREM", KEYS[2], 1, ARGV[1])
if removed == 0 then
  return 0
end
if redis.call("GET", KEYS[4]) == ARGV[3] then
  redis.call("DEL", KEYS[4])
end
redis.call("LPUSH", KEYS[1], ARGV[2])
return 1
"""


class TaskError(Exception):
    """Raised when a task spec is invalid or its execution fails permanently."""


class RetryableTaskError(TaskError):
    """Raised for a task failure that may succeed on another attempt."""


@dataclass
class TaskSpec:
    """Parsed simulation task with optional reliable-delivery metadata."""

    task_id: str
    type: str
    params: dict[str, Any] = field(default_factory=dict)
    idempotency_key: str | None = None
    priority: int = 0
    artifact_refs: list[dict[str, Any]] = field(default_factory=list)
    required_capabilities: list[str] = field(default_factory=list)
    timeout_s: float | None = None
    max_attempts: int | None = None


@dataclass
class TaskContext:
    """Context passed to handlers that accept a second parameter."""

    spec: TaskSpec
    cancel_event: threading.Event
    artifact_store: ArtifactStore | None
    attempt: int = 1
    worker_id: str = ""
    queue: str = ""
    input_fingerprint: str = ""


@dataclass(frozen=True)
class HandlerMetadata:
    """Capability and credential metadata for a registered handler."""

    requires_gpu: bool = False
    requires_network: bool = False
    needs_llm_secret: bool = False
    uses_context: bool = False


_TASK_HANDLERS: dict[str, Callable[..., dict[str, Any]]] = {}
_HANDLER_META: dict[str, HandlerMetadata] = {}


def _reject_non_finite(name: str) -> Any:
    """``json`` parse hook rejecting the non-standard NaN/Infinity literals."""
    raise ValueError(f"non-finite literal {name!r} is not allowed in task payload")


def _reject_non_finite_float(raw: str) -> float:
    """``json`` parse hook rejecting floats that overflow to inf."""
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"non-finite number {raw!r} is not allowed in task payload")
    return value


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_artifact_refs(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise TaskError("'artifact_refs' must be a list")
    result: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise TaskError("each artifact reference must be an object")
        key = item.get("key")
        digest = item.get("sha256")
        if not isinstance(key, str) or not isinstance(digest, str):
            raise TaskError("artifact reference requires string key and sha256")
        try:
            validate_artifact_key(key)
            normalized_sha = validate_sha256(digest)
        except ArtifactError as exc:
            raise TaskError(str(exc)) from exc
        normalized: dict[str, Any] = {"key": key, "sha256": normalized_sha}
        if "size_bytes" in item:
            size = item["size_bytes"]
            if not _is_int(size) or size < 0:
                raise TaskError("artifact size_bytes must be a non-negative integer")
            normalized["size_bytes"] = size
        if "content_type" in item:
            content_type = item["content_type"]
            if not isinstance(content_type, str) or not content_type:
                raise TaskError("artifact content_type must be a non-empty string")
            normalized["content_type"] = content_type
        result.append(normalized)
    return result


def parse_task(raw: bytes | str) -> TaskSpec:
    """Parse and validate a raw task payload.

    Raises:
        TaskError: If the payload is too large, invalid JSON, or violates field types.
    """
    raw_bytes = raw.encode("utf-8") if isinstance(raw, str) else raw
    if not isinstance(raw_bytes, bytes):
        raise TaskError("task payload must be bytes or str")
    if len(raw_bytes) > MAX_TASK_PAYLOAD_BYTES:
        raise TaskError(f"task payload exceeds {MAX_TASK_PAYLOAD_BYTES} bytes")
    try:
        text = raw_bytes.decode("utf-8")
        data = json.loads(
            text,
            parse_constant=_reject_non_finite,
            parse_float=_reject_non_finite_float,
        )
    except UnicodeDecodeError as exc:
        raise TaskError(f"invalid UTF-8 task payload: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise TaskError(f"invalid JSON task payload: {exc}") from exc
    except ValueError as exc:
        raise TaskError(f"invalid JSON task payload: {exc}") from exc
    if not isinstance(data, dict):
        raise TaskError("task payload must be a JSON object")
    task_type = data.get("type")
    if not isinstance(task_type, str) or not task_type:
        raise TaskError("task payload missing 'type'")
    params = data.get("params", {})
    if not isinstance(params, dict):
        raise TaskError("'params' must be a JSON object")
    task_id = data.get("task_id")
    if not isinstance(task_id, str) or not task_id:
        task_id = uuid.uuid4().hex

    idem = data.get("idempotency_key")
    if idem is not None:
        if not isinstance(idem, str) or not idem.strip() or len(idem) > 512:
            raise TaskError("'idempotency_key' must be a non-empty string <= 512 chars")

    priority = data.get("priority", 0)
    if not _is_int(priority):
        raise TaskError("'priority' must be an integer")

    capabilities = data.get("required_capabilities", [])
    if not isinstance(capabilities, list) or any(
        not isinstance(item, str) or not item for item in capabilities
    ):
        raise TaskError("'required_capabilities' must be a list of strings")

    timeout_s = data.get("timeout_s")
    if timeout_s is not None:
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
            raise TaskError("'timeout_s' must be a positive finite number")
        timeout_s = float(timeout_s)
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise TaskError("'timeout_s' must be a positive finite number")

    max_attempts = data.get("max_attempts")
    if max_attempts is not None:
        if not _is_int(max_attempts) or max_attempts < 1 or max_attempts > 100:
            raise TaskError("'max_attempts' must be an integer in [1, 100]")

    return TaskSpec(
        task_id=task_id,
        type=task_type,
        params=params,
        idempotency_key=idem,
        priority=priority,
        artifact_refs=_validate_artifact_refs(data.get("artifact_refs")),
        required_capabilities=list(capabilities),
        timeout_s=timeout_s,
        max_attempts=max_attempts,
    )


def input_fingerprint(spec: TaskSpec) -> str:
    """Hash canonical type, params and input artifact digests for idempotency."""
    payload = json.dumps(
        {
            "type": spec.type,
            "params": spec.params,
            "artifact_refs": spec.artifact_refs,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _run_patent(params: dict[str, Any]) -> dict[str, Any]:
    """Run a classic patent simulation headlessly (shared with skills)."""
    from cloud_robotics_sim.runtime.skills import run_patent_task

    try:
        return run_patent_task(params)
    except SkillError as exc:
        raise TaskError(str(exc)) from exc


def register_task_handler(
    task_type: str,
    fn: Callable[..., dict[str, Any]] | None = None,
    *,
    requires_gpu: bool = False,
    requires_network: bool = False,
    needs_llm_secret: bool = False,
) -> Any:
    """Register a task handler directly or as a decorator.

    Handlers with signature ``(params, context)`` receive ``TaskContext``;
    single-parameter handlers keep ``(params)`` and therefore remain compatible
    with the original ``execute_task`` contract.
    """
    if not isinstance(task_type, str) or not task_type:
        raise ValueError("task_type must be a non-empty string")

    def decorator(func: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
        parameters = list(inspect.signature(func).parameters.values())
        uses_context = len(parameters) >= 2
        _TASK_HANDLERS[task_type] = func
        _HANDLER_META[task_type] = HandlerMetadata(
            requires_gpu=requires_gpu,
            requires_network=requires_network,
            needs_llm_secret=needs_llm_secret,
            uses_context=uses_context,
        )
        return func

    if fn is None:
        return decorator
    return decorator(fn)


def register_builtin_handlers() -> None:
    """Register built-in handlers idempotently."""
    register_task_handler("patent", _run_patent)


register_builtin_handlers()


def execute_task(spec: TaskSpec, context: TaskContext | None = None) -> dict[str, Any]:
    """Execute a parsed task and return its result payload.

    Raises:
        TaskError: For unknown task types, invalid parameters or permanent failures.
    """
    handler = _TASK_HANDLERS.get(spec.type)
    if handler is None:
        known = ", ".join(sorted(_TASK_HANDLERS))
        raise TaskError(f"unknown task type: {spec.type!r} (known: {known})")
    meta = _HANDLER_META.get(spec.type)
    if meta is not None and meta.uses_context:
        ctx = context or TaskContext(
            spec=spec,
            cancel_event=threading.Event(),
            artifact_store=None,
            attempt=1,
        )
        return handler(spec.params, ctx)
    return handler(spec.params)


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def redact_redis_url(redis_url: str) -> str:
    """Return a Redis URL without userinfo credentials, query or fragment."""
    try:
        parts = urlsplit(redis_url)
        if not parts.scheme or not parts.hostname:
            return "<redacted-redis-url>"
        host = parts.hostname
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = f":{parts.port}" if parts.port is not None else ""
        return f"{parts.scheme}://{host}{port}{parts.path}"
    except ValueError:
        return "<redacted-redis-url>"


_SECRET_QUERY_RE = re.compile(
    r"((?:[?&]|\b)[^=\s&]*(?:signature|token|password|credential|secret)[^=\s&]*=)[^&\s]+",
    re.IGNORECASE,
)
_USERINFO_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)[^/@\s]+@")


def redact_sensitive_text(value: str) -> str:
    """Remove credentials and signed query parameters from log/error text."""
    text = _USERINFO_RE.sub(r"\1<redacted>@", value)
    return _SECRET_QUERY_RE.sub(r"\1***", text)


def _get_client(redis_url: str) -> Any:
    try:
        import redis
    except ImportError as exc:
        raise RuntimeError(
            "the 'redis' package is required for the queue worker; "
            "install it with: pip install cloud-robotics-sim[k8s]"
        ) from exc
    return redis.Redis.from_url(redis_url)


def _record_result(
    client: Any,
    *,
    spec: TaskSpec | None,
    status: str,
    worker_id: str,
    queue: str,
    result: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    """Legacy result writer kept byte-compatible for existing callers."""
    payload = {
        "task_id": spec.task_id if spec else None,
        "type": spec.type if spec else None,
        "status": status,
        "result": result,
        "error": (redact_sensitive_text(error)[:MAX_ERROR_CHARS] if error else None),
        "worker_id": worker_id,
        "queue": queue,
        "finished_at": time.time(),
    }
    client.rpush(RESULTS_KEY, json.dumps(payload, ensure_ascii=False))
    logger.info(
        "task %s finished with status=%s", spec.task_id if spec else "?", status
    )


def _install_signal_handler(on_stop: Callable[[], None]) -> None:
    if threading.current_thread() is not threading.main_thread():
        return

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.info("received signal %s, stopping worker intake", signum)
        on_stop()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)


def _run_worker_legacy(
    *,
    queue: str,
    poll_interval: float,
    worker_id: str,
    once: bool,
    client: Any,
) -> int:
    stopping = False

    def stop() -> None:
        nonlocal stopping
        stopping = True

    _install_signal_handler(stop)
    processed = 0
    while not stopping:
        item = client.brpop(queue, timeout=int(poll_interval))
        if item is None:
            if once:
                break
            continue
        _queue, raw = item
        try:
            spec = parse_task(raw)
        except TaskError as exc:
            logger.error("dropping malformed task: %s", exc)
            _record_result(
                client,
                spec=None,
                status="error",
                worker_id=worker_id,
                queue=queue,
                error=str(exc),
            )
            continue
        try:
            result = execute_task(spec)
        except Exception as exc:  # noqa: BLE001 - worker must not crash on task errors
            logger.exception("task %s failed", spec.task_id)
            _record_result(
                client,
                spec=spec,
                status="error",
                worker_id=worker_id,
                queue=queue,
                error=str(exc),
            )
        else:
            _record_result(
                client,
                spec=spec,
                status="ok",
                worker_id=worker_id,
                queue=queue,
                result=result,
            )
        processed += 1
        if once:
            break
    logger.info("worker %s stopped (processed=%d)", worker_id, processed)
    return 0


class ReliableQueue:
    """Lease-based Redis state machine with idempotent completion."""

    def __init__(
        self,
        client: Any,
        queue: str,
        *,
        results_key: str = RESULTS_KEY,
        lease_seconds: float = 60.0,
        done_ttl_s: float = DEFAULT_DONE_TTL_S,
        result_limit: int = 1000,
        dlq_limit: int = 1000,
    ) -> None:
        self.client = client
        self.queue = queue
        self.results_key = results_key
        self.processing_key = f"{queue}:processing"
        self.dlq_key = f"{queue}:dlq"
        self.attempts_key = f"{queue}:attempts"
        self.lease_prefix = f"{queue}:lease:"
        self.lock_prefix = f"{queue}:inflight:"
        self.lease_seconds = float(lease_seconds)
        if not math.isfinite(self.lease_seconds) or self.lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive and finite")
        self.done_ttl_s = int(done_ttl_s)
        self.result_limit = int(result_limit)
        self.dlq_limit = int(dlq_limit)

    def _eval(self, script: str, keys: list[str], args: list[Any]) -> Any:
        return self.client.eval(script, len(keys), *keys, *args)

    def _lock_key(self, idem_key: str) -> str:
        return f"{self.lock_prefix}{idem_key}"

    def _lease_key(self, token: str) -> str:
        return f"{self.lease_prefix}{token}"

    def _done_keys(self, idem_key: str) -> tuple[str, str]:
        digest = hashlib.sha256(idem_key.encode("utf-8")).hexdigest()
        return (
            f"{self.queue}:done:{digest}:result",
            f"{self.queue}:done:{digest}:fingerprint",
        )

    def claim(self, worker_id: str) -> str | None:
        """Atomically claim one ready delivery and create its lease."""
        token = uuid.uuid4().hex
        result = self._eval(
            CLAIM_SCRIPT,
            [self.queue, self.processing_key, self.attempts_key],
            [
                str(max(1, int(round(self.lease_seconds * 1000)))),
                worker_id,
                str(self.done_ttl_s),
                token,
                self.lease_prefix,
                self.lock_prefix,
            ],
        )
        return None if result in (None, False) else _text(result)

    def renew(self, wrapper: str, worker_id: str) -> bool:
        """Extend lease and in-flight lock only for the current token owner."""
        data = json.loads(wrapper)
        token = str(data["token"])
        result = self._eval(
            RENEW_SCRIPT,
            [self._lease_key(token), self._lock_key(str(data["idem_key"]))],
            [token, worker_id, str(max(1, int(self.lease_seconds * 1000)))],
        )
        return int(result or 0) == 1

    def lookup_done(
        self, idem_key: str, fingerprint: str
    ) -> tuple[str, dict[str, Any] | None]:
        """Return (hit/miss/conflict, cached envelope) for an idempotency key."""
        data_key, fp_key = self._done_keys(idem_key)
        data = self.client.get(data_key)
        fp = self.client.get(fp_key)
        if data is None or fp is None:
            return "miss", None
        stored_fp = _text(fp)
        if stored_fp != fingerprint:
            return "conflict", None
        envelope = json.loads(_text(data))
        return "hit", envelope

    def ack(
        self,
        wrapper: str,
        worker_id: str,
        result_envelope: dict[str, Any],
    ) -> bool:
        """Atomically remove current delivery and publish its bounded result."""
        data = json.loads(wrapper)
        token = str(data["token"])
        result_json = json.dumps(result_envelope, ensure_ascii=False, allow_nan=False)
        data_key, fp_key = self._done_keys(str(data["idem_key"]))
        result = self._eval(
            ACK_SCRIPT,
            [
                self.processing_key,
                self.results_key,
                self._lease_key(token),
                self._lock_key(str(data["idem_key"])),
                data_key,
                fp_key,
                self.attempts_key,
            ],
            [
                token,
                wrapper,
                worker_id,
                result_json,
                str(result_envelope["input_fingerprint"]),
                str(self.done_ttl_s),
                str(self.result_limit),
                str(data["task_id"]),
            ],
        )
        return int(result or 0) == 1

    def requeue_or_fail(
        self,
        wrapper: str,
        *,
        worker_id: str,
        raw: str,
        retry: bool,
        result_envelope: dict[str, Any] | None,
        dlq_entry: dict[str, Any] | None,
        cache_done: bool,
    ) -> bool:
        """Requeue a failed attempt or atomically write final result + DLQ."""
        data = json.loads(wrapper)
        token = str(data["token"])
        data_key, fp_key = self._done_keys(str(data["idem_key"]))
        result_json = json.dumps(
            result_envelope or {}, ensure_ascii=False, allow_nan=False
        )
        dlq_json = json.dumps(dlq_entry or {}, ensure_ascii=False, allow_nan=False)
        result = self._eval(
            REQUEUE_SCRIPT,
            [
                self.queue,
                self.processing_key,
                self.dlq_key,
                self.results_key,
                self._lease_key(token),
                self._lock_key(str(data["idem_key"])),
                data_key,
                fp_key,
                self.attempts_key,
            ],
            [
                token,
                wrapper,
                worker_id,
                "retry" if retry else "fail",
                raw,
                result_json,
                dlq_json,
                str((result_envelope or {}).get("input_fingerprint", "")),
                str(self.done_ttl_s),
                str(self.result_limit),
                str(self.dlq_limit),
                str(data["task_id"]),
                "1" if cache_done else "0",
            ],
        )
        return int(result or 0) == 1

    def reap_once(self) -> int:
        """Requeue orphan processing entries whose lease keys have expired."""
        items = self.client.lrange(self.processing_key, 0, -1)
        requeued = 0
        for item in items:
            wrapper = _text(item)
            try:
                data = json.loads(wrapper)
                raw = str(data["raw"])
                token = str(data["token"])
            except (ValueError, KeyError, TypeError):
                continue
            result = self._eval(
                REAP_SCRIPT,
                [
                    self.queue,
                    self.processing_key,
                    self._lease_key(token),
                    self._lock_key(str(data["idem_key"])),
                ],
                [wrapper, raw, token],
            )
            requeued += int(result or 0)
        return requeued

    def pending_counts(self) -> dict[str, int]:
        """Return ready, unacked processing and total pending counts."""
        ready = int(self.client.llen(self.queue))
        processing = int(self.client.llen(self.processing_key))
        return {"ready": ready, "processing": processing, "pending": ready + processing}


def _default_artifact_store() -> ArtifactStore:
    from cloud_robotics_sim.runtime.artifacts import artifact_store_from_env

    return artifact_store_from_env()


def _compact_error(exc: BaseException | str) -> str:
    text = str(exc) if isinstance(exc, BaseException) else exc
    return redact_sensitive_text(text)[:MAX_ERROR_CHARS]


def _result_envelope(
    *,
    task_id: str | None,
    task_type: str | None,
    status: str,
    worker_id: str,
    queue: str,
    attempt: int,
    fingerprint: str,
    result: dict[str, Any] | None = None,
    error: str | None = None,
    error_kind: str | None = None,
    artifact_refs: list[dict[str, Any]] | None = None,
    max_message_bytes: int,
) -> dict[str, Any]:
    envelope: dict[str, Any] = {
        "task_id": task_id,
        "type": task_type,
        "status": status,
        "result": result,
        "artifact_refs": artifact_refs or [],
        "error": error,
        "error_kind": error_kind,
        "attempt": attempt,
        "input_fingerprint": fingerprint,
        "worker_id": worker_id,
        "queue": queue,
        "finished_at": time.time(),
    }
    encoded = json.dumps(envelope, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) > max_message_bytes and envelope["result"] is not None:
        envelope["result"] = None
        encoded = json.dumps(envelope, ensure_ascii=False, allow_nan=False).encode(
            "utf-8"
        )
    if len(encoded) > max_message_bytes:
        raise ArtifactError(
            f"result envelope exceeds {max_message_bytes} bytes even without inline data"
        )
    return envelope


def _externalize_result(
    result: dict[str, Any],
    *,
    spec: TaskSpec,
    fingerprint: str,
    artifact_store: ArtifactStore,
    inline_result_bytes: int,
    max_message_bytes: int,
) -> dict[str, Any]:
    if not isinstance(result, dict):
        raise TaskError("task handler result must be a dict")
    try:
        raw = json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise TaskError(f"task result is not JSON-serializable: {exc}") from exc
    ref = artifact_store.put_bytes(
        f"results/{spec.task_id}/{hashlib.sha256(raw).hexdigest()}.json",
        raw,
        content_type="application/json",
    )
    inline = result if len(raw) <= inline_result_bytes else None
    return _result_envelope(
        task_id=spec.task_id,
        task_type=spec.type,
        status="ok",
        worker_id="",
        queue="",
        attempt=0,
        fingerprint=fingerprint,
        result=inline,
        artifact_refs=[ref.to_dict()],
        max_message_bytes=max_message_bytes,
    )


def _run_reliable_worker(
    *,
    queue: str,
    poll_interval: float,
    worker_id: str,
    once: bool,
    client: Any,
    artifact_store: ArtifactStore | None,
    max_attempts: int,
    lease_seconds: float,
    task_timeout_s: float,
    done_ttl_s: float,
    result_limit: int,
    dlq_limit: int,
    inline_result_bytes: int,
    max_result_message_bytes: int,
    reaper_interval_s: float,
) -> int:
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    store = artifact_store or _default_artifact_store()
    reliable = ReliableQueue(
        client,
        queue,
        lease_seconds=lease_seconds,
        done_ttl_s=done_ttl_s,
        result_limit=result_limit,
        dlq_limit=dlq_limit,
    )
    stopping = False
    active_cancel: list[threading.Event | None] = [None]

    def stop() -> None:
        nonlocal stopping
        stopping = True
        if active_cancel[0] is not None:
            active_cancel[0].set()

    _install_signal_handler(stop)
    logger.info(
        "worker %s listening on queue=%s (reliable lease mode)",
        worker_id,
        queue,
    )
    processed = 0
    last_reap = 0.0

    while not stopping:
        now = time.monotonic()
        if once or now - last_reap >= reaper_interval_s:
            requeued = reliable.reap_once()
            if requeued:
                logger.info("reaper requeued %d expired-lease tasks", requeued)
            last_reap = now

        wrapper = reliable.claim(worker_id)
        if wrapper is None:
            if once:
                break
            time.sleep(max(0.01, min(poll_interval, 1.0)))
            continue

        info = json.loads(wrapper)
        raw = str(info["raw"])
        attempt = int(info["attempt"])
        idem_key = str(info["idem_key"])
        spec: TaskSpec | None
        try:
            spec = parse_task(raw)
            spec.task_id = str(info["task_id"])
            fingerprint = input_fingerprint(spec)
        except TaskError as exc:
            spec = None
            fingerprint = hashlib.sha256(raw.encode("utf-8")).hexdigest()
            err_envelope = _result_envelope(
                task_id=str(info["task_id"]),
                task_type=None,
                status="error",
                worker_id=worker_id,
                queue=queue,
                attempt=attempt,
                fingerprint=fingerprint,
                error=_compact_error(exc),
                error_kind="permanent",
                max_message_bytes=max_result_message_bytes,
            )
            reliable.requeue_or_fail(
                wrapper,
                worker_id=worker_id,
                raw=raw,
                retry=False,
                result_envelope=err_envelope,
                dlq_entry={
                    "task_id": info["task_id"],
                    "raw": raw,
                    "error": err_envelope["error"],
                    "error_kind": "permanent",
                    "attempt": attempt,
                },
                cache_done=False,
            )
            processed += 1
            if once:
                break
            continue

        done_state, done_envelope = reliable.lookup_done(idem_key, fingerprint)
        if done_state == "hit" and done_envelope is not None:
            reliable.ack(wrapper, worker_id, done_envelope)
            processed += 1
            if once:
                break
            continue
        if done_state == "conflict":
            conflict_envelope = _result_envelope(
                task_id=spec.task_id,
                task_type=spec.type,
                status="error",
                worker_id=worker_id,
                queue=queue,
                attempt=attempt,
                fingerprint=fingerprint,
                error="idempotency key conflict: input fingerprint differs",
                error_kind="permanent",
                max_message_bytes=max_result_message_bytes,
            )
            reliable.requeue_or_fail(
                wrapper,
                worker_id=worker_id,
                raw=raw,
                retry=False,
                result_envelope=conflict_envelope,
                dlq_entry={
                    "task_id": spec.task_id,
                    "type": spec.type,
                    "attempt": attempt,
                    "input_fingerprint": fingerprint,
                    "error": conflict_envelope["error"],
                    "error_kind": "permanent",
                },
                cache_done=False,
            )
            processed += 1
            if once:
                break
            continue

        cancel_event = threading.Event()
        active_cancel[0] = cancel_event
        lease_stop = threading.Event()
        lease_lost = threading.Event()
        timed_out = threading.Event()
        timeout_s = spec.timeout_s if spec.timeout_s is not None else task_timeout_s

        def lease_loop() -> None:
            while not lease_stop.wait(max(0.05, lease_seconds / 3.0)):
                try:
                    if not reliable.renew(wrapper, worker_id):
                        lease_lost.set()
                        cancel_event.set()
                        return
                except Exception as exc:  # noqa: BLE001 - retry transient Redis errors
                    logger.warning("lease renewal failed: %s", type(exc).__name__)

        def on_timeout() -> None:
            timed_out.set()
            cancel_event.set()

        lease_thread = threading.Thread(target=lease_loop, daemon=True)
        lease_thread.start()
        timer = threading.Timer(max(0.01, timeout_s), on_timeout)
        timer.daemon = True
        timer.start()

        ctx = TaskContext(
            spec=spec,
            cancel_event=cancel_event,
            artifact_store=store,
            attempt=attempt,
            worker_id=worker_id,
            queue=queue,
            input_fingerprint=fingerprint,
        )
        result: dict[str, Any] = {}
        err: BaseException | None = None
        try:
            result = execute_task(spec, ctx)
            if timed_out.is_set():
                raise RetryableTaskError(f"task timed out after {timeout_s:.3f}s")
            if lease_lost.is_set() or cancel_event.is_set():
                raise RetryableTaskError("task lease lost or worker shutdown requested")
        except Exception as exc:  # noqa: BLE001 - classify task errors below
            err = exc
        finally:
            timer.cancel()
            lease_stop.set()
            lease_thread.join(timeout=2.0)
            active_cancel[0] = None

        if err is None:
            try:
                envelope = _externalize_result(
                    result,
                    spec=spec,
                    fingerprint=fingerprint,
                    artifact_store=store,
                    inline_result_bytes=inline_result_bytes,
                    max_message_bytes=max_result_message_bytes,
                )
                envelope.update(
                    worker_id=worker_id,
                    queue=queue,
                    attempt=attempt,
                )
                encoded = json.dumps(
                    envelope, ensure_ascii=False, allow_nan=False
                ).encode("utf-8")
                if len(encoded) > max_result_message_bytes:
                    envelope["result"] = None
                    json.dumps(envelope, ensure_ascii=False, allow_nan=False)
                    if (
                        len(
                            json.dumps(
                                envelope, ensure_ascii=False, allow_nan=False
                            ).encode("utf-8")
                        )
                        > max_result_message_bytes
                    ):
                        raise ArtifactError("result envelope exceeds byte limit")
                if not reliable.ack(wrapper, worker_id, envelope):
                    logger.warning(
                        "stale attempt token lost completion for task %s", spec.task_id
                    )
            except Exception as exc:  # noqa: BLE001 - storage/serialization failure
                err = RetryableTaskError(str(exc))

        if err is not None:
            retry_limit = spec.max_attempts or max_attempts
            permanent = isinstance(err, TaskError) and not isinstance(
                err, RetryableTaskError
            )
            can_retry = not permanent and attempt < retry_limit and not stopping
            error_text = _compact_error(err)
            if can_retry:
                reliable.requeue_or_fail(
                    wrapper,
                    worker_id=worker_id,
                    raw=raw,
                    retry=True,
                    result_envelope=None,
                    dlq_entry=None,
                    cache_done=False,
                )
            else:
                err_envelope = _result_envelope(
                    task_id=spec.task_id,
                    task_type=spec.type,
                    status="error",
                    worker_id=worker_id,
                    queue=queue,
                    attempt=attempt,
                    fingerprint=fingerprint,
                    error=error_text,
                    error_kind="permanent" if permanent else "retryable",
                    max_message_bytes=max_result_message_bytes,
                )
                reliable.requeue_or_fail(
                    wrapper,
                    worker_id=worker_id,
                    raw=raw,
                    retry=False,
                    result_envelope=err_envelope,
                    dlq_entry={
                        "task_id": spec.task_id,
                        "type": spec.type,
                        "params": spec.params,
                        "attempt": attempt,
                        "input_fingerprint": fingerprint,
                        "error": error_text,
                        "error_kind": err_envelope["error_kind"],
                    },
                    cache_done=permanent,
                )

        processed += 1
        if once:
            break

    logger.info("worker %s stopped (processed=%d)", worker_id, processed)
    return 0


def run_worker(
    redis_url: str | None = None,
    queue: str | None = None,
    poll_interval: float | None = None,
    worker_id: str | None = None,
    once: bool = False,
    client: Any | None = None,
    *,
    reliable: bool | None = None,
    artifact_store: ArtifactStore | None = None,
    max_attempts: int = 2,
    lease_seconds: float = 60.0,
    task_timeout_s: float = 600.0,
    done_ttl_s: float = DEFAULT_DONE_TTL_S,
    result_limit: int = 1000,
    dlq_limit: int = 1000,
    inline_result_bytes: int = DEFAULT_INLINE_RESULT_BYTES,
    max_result_message_bytes: int = DEFAULT_MAX_RESULT_MESSAGE_BYTES,
    reaper_interval_s: float = 30.0,
) -> int:
    """Run the blocking worker loop.

    Real Redis clients use reliable lease mode by default. Minimal test doubles
    implementing only ``brpop``/``rpush`` keep legacy semantics unless
    ``reliable=True`` is explicitly requested with a full test double.
    """
    redis_url = redis_url or os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    queue = queue or os.environ.get("QUEUE_NAME", DEFAULT_QUEUE)
    poll_interval = (
        poll_interval
        if poll_interval is not None
        else float(os.environ.get("POLL_INTERVAL", DEFAULT_POLL_INTERVAL))
    )
    worker_id = (
        worker_id or os.environ.get("WORKER_ID") or os.environ.get("HOSTNAME", "worker")
    )
    if client is None:
        client = _get_client(redis_url)

    use_reliable = (
        callable(getattr(client, "eval", None)) if reliable is None else reliable
    )
    if not use_reliable:
        logger.info(
            "worker %s listening on queue=%s (redis=%s)",
            worker_id,
            queue,
            redact_redis_url(redis_url),
        )
        return _run_worker_legacy(
            queue=queue,
            poll_interval=poll_interval,
            worker_id=worker_id,
            once=once,
            client=client,
        )

    logger.info(
        "worker %s listening on queue=%s (redis=%s, reliable lease mode)",
        worker_id,
        queue,
        redact_redis_url(redis_url),
    )
    return _run_reliable_worker(
        queue=queue,
        poll_interval=poll_interval,
        worker_id=worker_id,
        once=once,
        client=client,
        artifact_store=artifact_store,
        max_attempts=max_attempts,
        lease_seconds=lease_seconds,
        task_timeout_s=task_timeout_s,
        done_ttl_s=done_ttl_s,
        result_limit=result_limit,
        dlq_limit=dlq_limit,
        inline_result_bytes=inline_result_bytes,
        max_result_message_bytes=max_result_message_bytes,
        reaper_interval_s=reaper_interval_s,
    )


__all__ = [
    "DEFAULT_QUEUE",
    "RESULTS_KEY",
    "ArtifactRef",
    "ArtifactStore",
    "HandlerMetadata",
    "ReliableQueue",
    "RetryableTaskError",
    "TaskContext",
    "TaskError",
    "TaskSpec",
    "execute_task",
    "input_fingerprint",
    "parse_task",
    "redact_redis_url",
    "redact_sensitive_text",
    "register_task_handler",
    "register_builtin_handlers",
    "run_worker",
]
