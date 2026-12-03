"""Deterministic bundle manifests have no clock or traversal-order inputs."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from efe_import.contract import BundleManifest, load_bundle_schema, validate_schema  # noqa: E402
from efe_import.pipeline import bundle_entries, write_bundle  # noqa: E402
from efe_import.verify import verify_bundle  # noqa: E402


def _file(path: str, payload: str) -> dict[str, object]:
    import hashlib

    data = payload.encode("utf-8")
    return {"path": path, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def test_manifest_is_order_independent_and_timestamp_free() -> None:
    files = [_file("b.yaml", "b"), _file("a.yaml", "a")]
    first = BundleManifest("test", "0.1.0", files, {"files": 2}).to_dict()
    second = BundleManifest("test", "0.1.0", list(reversed(files)), {"files": 2}).to_dict()
    assert first["files"][0]["path"] == "a.yaml"
    assert first["digest"] == second["digest"]
    assert "timestamp" not in first
    assert validate_schema(first, load_bundle_schema()) == []


def _checkout(root: Path) -> None:
    files = {
        "configs/tasks/efe/demo/demo-a.yaml": "task: a\n",
        "data/suites/efe_demo.yaml": "tasks: [demo-a]\n",
        "data/efe/compile/demo.yaml": "suite: demo\n",
        "data/efe/tasks/demo.json": '{"tasks": []}\n',
        "configs/tasks/efe/other/other-a.yaml": "task: other\n",
        "data/suites/efe_other.yaml": "tasks: [other-a]\n",
    }
    for relative, payload in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8")


def test_bundle_writer_is_byte_deterministic(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _checkout(root)
    first, payload = write_bundle(root, tmp_path / "out-a", "efe-test")
    second, _ = write_bundle(root, tmp_path / "out-b", "efe-test")
    assert first.read_bytes() == second.read_bytes()
    assert verify_bundle(first) == []
    assert payload["counts"] == {"task_configs": 2, "suites": 2, "compile_kbs": 1, "inventories": 1}


def test_suite_filter_keeps_only_suite_artifacts(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _checkout(root)
    paths = [item["path"] for item in bundle_entries(root, "demo")]
    assert paths == [
        "configs/tasks/efe/demo/demo-a.yaml",
        "data/efe/compile/demo.yaml",
        "data/efe/tasks/demo.json",
        "data/suites/efe_demo.yaml",
    ]
