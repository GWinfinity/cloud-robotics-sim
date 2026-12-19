"""Offline tests for lease-based queue semantics and optional real Lua eval."""

from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any

import pytest

from cloud_robotics_sim.runtime import queue_worker as qw
from cloud_robotics_sim.runtime.artifacts import LocalDirArtifactStore, sha256_bytes
from tests.optional_deps import fakeredis_lua_only


def _as_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


class ScriptedRedis:
    """In-memory Redis subset that mirrors the five Lua scripts in queue_worker."""

    def __init__(self) -> None:
        self.lists: dict[str, list[str]] = {}
        self.strings: dict[str, str] = {}
        self.hashes: dict[str, dict[str, str]] = {}
        self.expiry: dict[str, float] = {}
        self.now = time.time()

    def advance(self, seconds: float) -> None:
        self.now += seconds
        self._sweep()

    def _sweep(self) -> None:
        expired = [key for key, deadline in self.expiry.items() if deadline <= self.now]
        for key in expired:
            self.expiry.pop(key, None)
            self.strings.pop(key, None)
            self.hashes.pop(key, None)

    def _set_string(
        self,
        key: str,
        value: str,
        ex: int | float | None = None,
        *,
        milliseconds: bool = False,
    ) -> None:
        self._sweep()
        self.strings[key] = value
        if ex is not None:
            seconds = ex / 1000.0 if milliseconds else ex
            self.expiry[key] = self.now + seconds
        else:
            self.expiry.pop(key, None)

    def _get_string(self, key: str) -> str | None:
        self._sweep()
        return self.strings.get(key)

    def _del_key(self, key: str) -> None:
        self.strings.pop(key, None)
        self.hashes.pop(key, None)
        self.expiry.pop(key, None)

    def _rpush(self, key: str, value: str) -> int:
        self.lists.setdefault(key, []).append(value)
        return len(self.lists[key])

    def _lpush(self, key: str, value: str) -> int:
        self.lists.setdefault(key, []).insert(0, value)
        return len(self.lists[key])

    def _lrem(self, key: str, value: str) -> int:
        items = self.lists.get(key, [])
        if value in items:
            items.remove(value)
            return 1
        return 0

    def _ltrim(self, key: str, start: int, stop: int) -> None:
        items = self.lists.get(key, [])
        self.lists[key] = self._slice(items, start, stop)

    @staticmethod
    def _slice(items: list[str], start: int, stop: int) -> list[str]:
        size = len(items)
        if size == 0:
            return []
        begin = start if start >= 0 else size + start
        end = stop if stop >= 0 else size + stop
        begin = max(0, begin)
        end = min(size - 1, end)
        if begin >= size or begin > end:
            return []
        return list(items[begin : end + 1])

    def lrange(self, key: str, start: int, stop: int) -> list[str]:
        self._sweep()
        return self._slice(self.lists.get(key, []), start, stop)

    def llen(self, key: str) -> int:
        self._sweep()
        return len(self.lists.get(key, []))

    def get(self, key: str) -> str | None:
        return self._get_string(key)

    def lpush(self, key: str, value: str) -> int:
        return self._lpush(key, value)

    def hgetall(self, key: str) -> dict[str, str]:
        self._sweep()
        return dict(self.hashes.get(key, {}))

    def eval(self, script: str, numkeys: int, *kv: Any) -> Any:
        keys = [_as_str(item) for item in kv[:numkeys]]
        args = [_as_str(item) for item in kv[numkeys:]]
        assert len(keys) == numkeys
        if script == qw.CLAIM_SCRIPT:
            return self._claim(keys, args)
        if script == qw.RENEW_SCRIPT:
            return self._renew(keys, args)
        if script == qw.ACK_SCRIPT:
            return self._ack(keys, args)
        if script == qw.REQUEUE_SCRIPT:
            return self._requeue(keys, args)
        if script == qw.REAP_SCRIPT:
            return self._reap(keys, args)
        raise AssertionError("unexpected Lua script")

    def _claim(self, keys: list[str], args: list[str]) -> str | bool:
        lease_ms = int(float(args[0]))
        worker_id = args[1]
        attempt_ttl = int(float(args[2]))
        token = args[3]
        lease_prefix = args[4]
        lock_prefix = args[5]
        for raw in reversed(self.lrange(keys[0], -64, -1)):
            try:
                decoded = json.loads(raw)
            except ValueError:
                decoded = None
            task_id = decoded.get("task_id") if isinstance(decoded, dict) else None
            idem = decoded.get("idempotency_key") if isinstance(decoded, dict) else None
            digest_input = raw.encode("utf-8")
            h = 0
            for byte in digest_input:
                h = (h * 131 + byte) % 2147483647
            short_hash = format(h, "x")
            raw_len = len(digest_input)
            if not isinstance(task_id, str) or not task_id:
                task_id = f"anon-{short_hash}"
                idem = f"anon-input:{raw_len}:{short_hash}"
            elif not isinstance(idem, str) or not idem:
                idem = f"task:{task_id}"
            lock_key = lock_prefix + idem
            if self._get_string(lock_key) is None:
                self._set_string(lock_key, token, lease_ms, milliseconds=True)
                attempts = self.hashes.setdefault(keys[2], {})
                attempt = int(attempts.get(task_id, "0")) + 1
                attempts[task_id] = str(attempt)
                self.expiry[keys[2]] = self.now + attempt_ttl
                wrapper = json.dumps(
                    {
                        "token": token,
                        "raw": raw,
                        "task_id": task_id,
                        "idem_key": idem,
                        "attempt": attempt,
                        "worker_id": worker_id,
                    },
                    separators=(",", ":"),
                )
                self._lrem(keys[0], raw)
                self._rpush(keys[1], wrapper)
                self._set_string(
                    lease_prefix + token, worker_id, lease_ms, milliseconds=True
                )
                return wrapper
        return False

    def _renew(self, keys: list[str], args: list[str]) -> int:
        lease_ms = int(float(args[2]))
        if (
            self._get_string(keys[0]) == args[1]
            and self._get_string(keys[1]) == args[0]
        ):
            self.expiry[keys[0]] = self.now + lease_ms / 1000.0
            self.expiry[keys[1]] = self.now + lease_ms / 1000.0
            return 1
        return 0

    def _ack(self, keys: list[str], args: list[str]) -> int:
        token, wrapper, worker_id, result_json = args[:4]
        fingerprint, done_ttl, result_limit, task_id = args[4:8]
        if self._get_string(keys[2]) != worker_id or self._get_string(keys[3]) != token:
            return 0
        if self._lrem(keys[0], wrapper) == 0:
            return 0
        self._del_key(keys[2])
        self._del_key(keys[3])
        self.hashes.get(keys[6], {}).pop(task_id, None)
        self._rpush(keys[1], result_json)
        self._ltrim(keys[1], -int(float(result_limit)), -1)
        self._set_string(keys[4], result_json, int(float(done_ttl)))
        self._set_string(keys[5], fingerprint, int(float(done_ttl)))
        return 1

    def _requeue(self, keys: list[str], args: list[str]) -> int:
        token, wrapper, worker_id = args[:3]
        decision, raw, result_json, dlq_json = args[3:7]
        fingerprint, done_ttl, result_limit, dlq_limit = args[7:11]
        task_id, cache_done = args[11:13]
        if self._get_string(keys[4]) != worker_id or self._get_string(keys[5]) != token:
            return 0
        if self._lrem(keys[1], wrapper) == 0:
            return 0
        self._del_key(keys[4])
        self._del_key(keys[5])
        if decision == "retry":
            self._lpush(keys[0], raw)
            return 1
        self.hashes.get(keys[8], {}).pop(task_id, None)
        self._rpush(keys[2], dlq_json)
        self._ltrim(keys[2], -int(float(dlq_limit)), -1)
        self._rpush(keys[3], result_json)
        self._ltrim(keys[3], -int(float(result_limit)), -1)
        if cache_done == "1":
            self._set_string(keys[6], result_json, int(float(done_ttl)))
            self._set_string(keys[7], fingerprint, int(float(done_ttl)))
        return 1

    def _reap(self, keys: list[str], args: list[str]) -> int:
        wrapper, raw, token = args
        if self._get_string(keys[2]) is not None:
            return 0
        if self._lrem(keys[1], wrapper) == 0:
            return 0
        if self._get_string(keys[3]) == token:
            self._del_key(keys[3])
        self._lpush(keys[0], raw)
        return 1


def _task(task_id: str, task_type: str, **params: Any) -> str:
    return json.dumps(
        {"task_id": task_id, "type": task_type, "params": params},
        separators=(",", ":"),
    )


@pytest.fixture()
def register() -> Any:
    """Register temporary handlers and remove them on teardown."""
    created: list[str] = []

    def add(name: str | None = None, fn: Any = None, **meta: Any):
        task_type = name or f"test-{uuid.uuid4().hex}"
        qw.register_task_handler(task_type, fn, **meta)
        created.append(task_type)
        return task_type

    yield add
    for task_type in created:
        qw._TASK_HANDLERS.pop(task_type, None)
        qw._HANDLER_META.pop(task_type, None)


def _run_worker(
    client: Any,
    queue: str,
    store: LocalDirArtifactStore,
    **kwargs: Any,
) -> int:
    options: dict[str, Any] = {
        "reliable": True,
        "once": True,
        "poll_interval": 0.01,
        "lease_seconds": 2.0,
        "task_timeout_s": 5.0,
        "max_attempts": 2,
        "artifact_store": store,
    }
    options.update(kwargs)
    return qw.run_worker(
        redis_url="redis://worker:redacted@localhost:6379/0",
        queue=queue,
        worker_id="worker-test",
        client=client,
        **options,
    )


def _expire_time(client: Any, seconds: float) -> None:
    if isinstance(client, ScriptedRedis):
        client.advance(seconds)
    else:
        time.sleep(seconds)


def _exercise_reliable(
    client: Any, store: LocalDirArtifactStore, register: Any
) -> None:
    queue = f"q-{uuid.uuid4().hex[:8]}"
    crash_type = register()
    order_seen: list[int] = []

    def crash_handler(p: dict[str, Any], _ctx: Any) -> dict[str, Any]:
        order_seen.append(p["order"])
        return {"order": p["order"]}

    qw.register_task_handler(crash_type, crash_handler)
    crash_queue = f"{queue}-crash"
    client.lpush(crash_queue, _task("crash", crash_type, order=99))
    rq = qw.ReliableQueue(client, crash_queue, lease_seconds=0.5)
    crash_wrapper = rq.claim("dead-worker")
    assert crash_wrapper is not None
    assert rq.pending_counts() == {"ready": 0, "processing": 1, "pending": 1}

    _expire_time(client, 0.7)
    crash_result = _run_worker(
        client,
        crash_queue,
        store,
        artifact_store=store,
        lease_seconds=1.0,
    )
    assert crash_result == 0
    assert order_seen == [99]
    stale_ack = rq.ack(
        crash_wrapper,
        "dead-worker",
        {"task_id": "stale", "input_fingerprint": "stale"},
    )
    assert stale_ack is False
    assert rq.pending_counts()["pending"] == 0

    rq = qw.ReliableQueue(client, queue)
    fifo_type = register(fn=crash_handler)
    for index in range(3):
        client.lpush(queue, _task(f"f{index}", fifo_type, order=index))
    for _ in range(3):
        _run_worker(client, queue, store)
    assert order_seen[-3:] == [0, 1, 2]
    assert rq.pending_counts()["pending"] == 0

    calls = {"n": 0}
    flaky_type = register()

    def flaky(_p: dict[str, Any], _ctx: Any) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise qw.RetryableTaskError("temporary object storage timeout")
        return {"recovered": True}

    qw.register_task_handler(flaky_type, flaky)
    client.lpush(queue, _task("flaky-1", flaky_type))
    _run_worker(client, queue, store)
    assert client.llen(rq.dlq_key) == 0
    _run_worker(client, queue, store)
    assert calls["n"] == 2

    fail_type = register(
        fn=lambda p, ctx: (_ for _ in ()).throw(qw.RetryableTaskError("still down"))
    )
    client.lpush(queue, _task("always", fail_type))
    _run_worker(client, queue, store, max_attempts=2)
    assert client.llen(rq.dlq_key) == 0
    _run_worker(client, queue, store, max_attempts=2)
    assert client.llen(rq.dlq_key) == 1
    last_error = json.loads(_as_str(client.lrange(qw.RESULTS_KEY, -1, -1)[0]))
    assert last_error["status"] == "error"
    assert last_error["error_kind"] == "retryable"

    before_dlq = client.llen(rq.dlq_key)
    client.lpush(queue, _task("bad-type", "does-not-exist-pr2"))
    _run_worker(client, queue, store)
    assert client.llen(rq.dlq_key) == before_dlq + 1
    client.lpush(queue, "{not-json")
    _run_worker(client, queue, store)
    assert client.llen(rq.dlq_key) == before_dlq + 2

    # Large results are stored in ArtifactStore, not Redis messages.
    big_type = register(fn=lambda p, ctx: {"blob": "z" * 600_000})
    client.lpush(queue, _task("big", big_type))
    _run_worker(client, queue, store, inline_result_bytes=1024)
    last_raw = _as_str(client.lrange(qw.RESULTS_KEY, -1, -1)[0])
    assert len(last_raw.encode("utf-8")) < 16_384
    last = json.loads(last_raw)
    assert last["result"] is None and last["status"] == "ok"
    ref = last["artifact_refs"][0]
    blob = json.loads(store.get_bytes(ref["key"]).decode("utf-8"))
    assert len(blob["blob"]) == 600_000


def test_artifacts_fixture_reference_roundtrip(tmp_path: Path) -> None:
    """Guard that helper reference digests used by tests remain consistent."""
    data = b"abc"
    ref = LocalDirArtifactStore(tmp_path).put_bytes(
        "a", data, sha256=sha256_bytes(data)
    )
    assert ref.size_bytes == 3


def test_simulated_redis_full_reliable_suite(tmp_path: Path, register: Any) -> None:
    """FIFO, crash requeue, retries, DLQ and large outputs pass in-memory."""
    _exercise_reliable(ScriptedRedis(), LocalDirArtifactStore(tmp_path), register)


def test_idempotency_replay_and_conflict(tmp_path: Path, register: Any) -> None:
    """Duplicate inputs replay without execution and conflicts are rejected."""
    client = ScriptedRedis()
    store = LocalDirArtifactStore(tmp_path)
    queue = "idem-q"
    calls: list[dict[str, Any]] = []
    idem_type = register(fn=lambda p, ctx: calls.append(p) or {"seen": p["v"]})

    first = json.dumps(
        {
            "task_id": "one",
            "type": idem_type,
            "params": {"v": 1},
            "idempotency_key": "shared-idem",
        }
    )
    second = json.dumps(
        {
            "task_id": "two",
            "type": idem_type,
            "params": {"v": 1},
            "idempotency_key": "shared-idem",
        }
    )
    client.lpush(queue, first)
    client.lpush(queue, second)
    _run_worker(client, queue, store)
    _run_worker(client, queue, store)
    assert len(calls) == 1
    assert client.llen(f"{queue}:processing") == 0

    conflict = json.dumps(
        {
            "task_id": "three",
            "type": idem_type,
            "params": {"v": 2},
            "idempotency_key": "shared-idem",
        }
    )
    client.lpush(queue, conflict)
    _run_worker(client, queue, store)
    assert len(calls) == 1
    last = json.loads(client.lrange(qw.RESULTS_KEY, -1, -1)[0])
    assert last["status"] == "error"
    assert "idempotency" in last["error"]

    replay = json.dumps(
        {
            "task_id": "four",
            "type": idem_type,
            "params": {"v": 1},
            "idempotency_key": "shared-idem",
        }
    )
    client.lpush(queue, replay)
    _run_worker(client, queue, store)
    assert len(calls) == 1


def test_lease_renewal_timeout_and_result_retention(
    tmp_path: Path, register: Any
) -> None:
    """Renewed leases survive, timeouts cancel and results are trimmed."""
    client = ScriptedRedis()
    store = LocalDirArtifactStore(tmp_path)
    queue = "lease-q"
    rq = qw.ReliableQueue(client, queue, lease_seconds=1.0, result_limit=2)
    client.lpush(queue, _task("renew", "unused"))
    wrapper = rq.claim("w-renew")
    assert wrapper is not None
    client.advance(0.7)
    assert rq.renew(wrapper, "w-renew") is True
    client.advance(0.7)
    assert rq.reap_once() == 0
    assert rq.ack(wrapper, "w-renew", {"input_fingerprint": "fp"}) is True

    events: list[bool] = []
    timeouts_type = register()
    attempts = {"n": 0}

    def cancellable(_p: dict[str, Any], ctx: Any) -> dict[str, Any]:
        attempts["n"] += 1
        if attempts["n"] == 1:
            deadline = time.monotonic() + 1.0
            while not ctx.cancel_event.is_set() and time.monotonic() < deadline:
                time.sleep(0.005)
            events.append(ctx.cancel_event.is_set())
            return {"late": True}
        return {"on_time": True}

    qw.register_task_handler(timeouts_type, cancellable)
    client.lpush(queue, _task("timeout", timeouts_type))
    _run_worker(client, queue, store, task_timeout_s=0.05)
    assert events == [True]
    assert client.llen(queue) == 1
    _run_worker(client, queue, store, task_timeout_s=0.05)
    last = json.loads(client.lrange(qw.RESULTS_KEY, -1, -1)[0])
    assert last["status"] == "ok"

    keep_type = register(fn=lambda p, ctx: {"ok": p.get("i", 0)})
    for index in range(3):
        client.lpush(queue, _task(f"keep{index}", keep_type, i=index))
        _run_worker(client, queue, store, result_limit=2)
    assert len(client.lrange(qw.RESULTS_KEY, 0, -1)) == 2


def test_parse_and_idempotency_field_validation() -> None:
    """Optional task fields reject wrong types, bounds and large payloads."""
    with pytest.raises(qw.TaskError, match="max_attempts"):
        qw.parse_task('{"type":"x","max_attempts":0}')
    with pytest.raises(qw.TaskError, match="max_attempts"):
        qw.parse_task('{"type":"x","max_attempts":true}')
    with pytest.raises(qw.TaskError, match="timeout_s"):
        qw.parse_task('{"type":"x","timeout_s":0}')
    with pytest.raises(qw.TaskError, match="artifact"):
        qw.parse_task(
            '{"type":"x","artifact_refs":[{"key":"../a","sha256":"' + "a" * 64 + '"}]}'
        )
    with pytest.raises(qw.TaskError, match="exceeds"):
        qw.parse_task("x" * (qw.MAX_TASK_PAYLOAD_BYTES + 1))

    base = qw.TaskSpec(task_id="same", type="x", params={"b": 2, "a": 1})
    same = qw.TaskSpec(task_id="other", type="x", params={"a": 1, "b": 2})
    assert qw.input_fingerprint(base) == qw.input_fingerprint(same)


def test_secret_redaction_and_legacy_log_safety(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Redis passwords and signed query tokens never appear in logs."""
    url = "redis://user:s3cr%40t@localhost:6379/0?X-Amz-Signature=supersecretvalue"
    assert "s3cr" not in qw.redact_redis_url(url)
    text = qw.redact_sensitive_text(f"connect failed for {url} password=topsecret")
    assert (
        "s3cr" not in text
        and "supersecretvalue" not in text
        and "topsecret" not in text
    )

    class LegacyClient:
        def brpop(self, _queue: str, timeout: int) -> None:
            return None

        def rpush(self, _key: str, _value: str) -> None:
            raise AssertionError("no result expected")

    caplog.set_level(logging.INFO, logger="cloud_robotics_sim.runtime.queue_worker")
    qw.run_worker(
        redis_url="redis://default:s3cr%40t@127.0.0.1:6379/0",
        client=LegacyClient(),
        once=True,
        poll_interval=0.01,
    )
    assert "s3cr" not in caplog.text
    assert "s3cr%40t" not in caplog.text


@fakeredis_lua_only
def test_real_lua_scripts_with_fakeredis(tmp_path: Path, register: Any) -> None:
    """Execute the exact production Lua strings through lupa-backed fakeredis."""
    import fakeredis

    client = fakeredis.FakeRedis()
    try:
        _exercise_reliable(client, LocalDirArtifactStore(tmp_path), register)
    finally:
        client.close()
