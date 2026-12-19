#!/usr/bin/env python
"""Submit a simulation task to a Redis queue (Kubernetes/KEDA deployment).

Pairs with ``cloud-robotics-sim worker`` and KEDA's ready/processing triggers.
Large inputs are referenced by artifact key and sha256 rather than placed in
Redis messages.

Example:
    python scripts/k8s_submit_task.py --queue sim-tasks-cpu \
        --type patent --param run=US821393 --param steps=500 \
        --idempotency-key demo-run-1 --artifact mesh=sha256:<64-hex-digest>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import uuid
from typing import Any

from cloud_robotics_sim.runtime.artifacts import (
    ArtifactError,
    validate_artifact_key,
    validate_sha256,
)


def parse_param_items(items: list[str]) -> dict[str, Any]:
    """Parse repeatable ``KEY=VALUE`` strings into task parameters."""
    params: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--param must be KEY=VALUE, got: {item!r}")
        key, raw_value = item.split("=", 1)
        if not key:
            raise ValueError(f"--param key must be non-empty: {item!r}")
        value: Any = raw_value
        try:
            value = int(raw_value)
        except ValueError:
            try:
                candidate = float(raw_value)
            except ValueError:
                candidate = raw_value
            if isinstance(candidate, float):
                if not math.isfinite(candidate):
                    raise ValueError(f"--param value must be finite: {item!r}")
                value = candidate
        params[key] = value
    return params


def parse_artifact_argument(value: str) -> dict[str, Any]:
    """Parse ``key=sha256:<hex>`` (or ``key=<hex>``) into an artifact reference."""
    key, sep, digest_spec = value.partition("=")
    if not sep or not digest_spec:
        raise ValueError(f"--artifact must be KEY=sha256:<64-hex>, got {value!r}")
    digest = digest_spec[7:] if digest_spec.startswith("sha256:") else digest_spec
    try:
        validate_artifact_key(key)
        normalized_sha = validate_sha256(digest)
    except ArtifactError as exc:
        raise ValueError(str(exc)) from exc
    return {"key": key, "sha256": normalized_sha}


def build_task_payload(
    *,
    task_type: str,
    params: dict[str, Any],
    task_id: str | None = None,
    idempotency_key: str | None = None,
    artifact_refs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a JSON-ready task envelope with optional reliability metadata."""
    task: dict[str, Any] = {
        "task_id": task_id or uuid.uuid4().hex,
        "type": task_type,
        "params": params,
    }
    if idempotency_key is not None:
        if not idempotency_key.strip() or len(idempotency_key) > 512:
            raise ValueError("idempotency_key must be non-empty and <= 512 chars")
        task["idempotency_key"] = idempotency_key
    if artifact_refs:
        task["artifact_refs"] = artifact_refs
    return task


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--redis-url",
        default="redis://localhost:6379/0",
        help="Redis connection URL (default: %(default)s)",
    )
    parser.add_argument(
        "--queue",
        default="sim-tasks-cpu",
        help="Queue (Redis list) to push to (default: %(default)s)",
    )
    parser.add_argument(
        "--type",
        required=True,
        help="Task type, e.g. 'patent'",
    )
    parser.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Task parameter (repeatable); numbers are parsed automatically",
    )
    parser.add_argument(
        "--idempotency-key",
        default=None,
        help="Stable deduplication key for retries of the same logical submission",
    )
    parser.add_argument(
        "--artifact",
        action="append",
        default=[],
        metavar="KEY=sha256:HEX",
        help="Input artifact reference (repeatable): key=sha256:<64-hex-digest>",
    )
    args = parser.parse_args(argv)

    try:
        params = parse_param_items(args.param)
        artifact_refs = [parse_artifact_argument(item) for item in args.artifact]
        task = build_task_payload(
            task_type=args.type,
            params=params,
            idempotency_key=args.idempotency_key,
            artifact_refs=artifact_refs,
        )
    except ValueError as exc:
        parser.error(str(exc))

    try:
        import redis
    except ImportError:
        print(
            "error: the 'redis' package is required; "
            "install it with: pip install cloud-robotics-sim[k8s]",
            file=sys.stderr,
        )
        return 1

    client = redis.Redis.from_url(args.redis_url)
    client.lpush(args.queue, json.dumps(task, ensure_ascii=False))
    print(
        f"submitted task {task['task_id']} to {args.queue} "
        f"(type={task['type']}, idempotency_key={task.get('idempotency_key')})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
