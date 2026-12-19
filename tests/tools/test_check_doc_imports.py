"""Tests for the offline Markdown repository-import checker."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.check_doc_imports import (
    FILE_IGNORE_REASONS,
    check_documents,
)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _repo(tmp_path: Path) -> Path:
    _write(
        tmp_path / "src/cloud_robotics_sim/__init__.py",
        "try:\n"
        "    from .core.thing import RealThing\n"
        "except ImportError:\n"
        "    pass\n",
    )
    _write(
        tmp_path / "src/cloud_robotics_sim/core/thing.py",
        "class RealThing:\n    pass\n",
    )
    _write(tmp_path / "plugins/demo/__init__.py", "VALUE = 3\n")
    return tmp_path


def _check(root: Path, documents: list[Path], **kwargs):
    return check_documents(
        root, documents, ignored_files={}, dynamic_exports={}, **kwargs
    )


def test_valid_internal_and_third_party_imports(tmp_path: Path) -> None:
    """Explicit guarded re-exports, submodules and optional imports resolve."""
    root = _repo(tmp_path)
    doc = _write(
        root / "README.md",
        "# Demo\n\n"
        "```python\n"
        "from cloud_robotics_sim import RealThing\n"
        "from cloud_robotics_sim.core import thing\n"
        "import plugins.demo\n"
        "from third_party_optional import MissingThirdParty\n"
        "```\n",
    )
    report = _check(root, [doc])
    assert report.issues == ()
    assert report.files_scanned == 1
    assert report.blocks_checked == 1
    assert report.syntax_errors == ()


def test_missing_module_symbol_and_legacy_prefix_reported(tmp_path: Path) -> None:
    """Missing targets fail with source document line numbers."""
    root = _repo(tmp_path)
    doc = _write(
        root / "docs/bad.md",
        "# Bad\n\n"
        "```python\n"
        "from cloud_robotics_sim import MissingSymbol\n"
        "import cloud_robotics_sim.no_such_module\n"
        "from genesis_cloud_sim.plugins import demo\n"
        "```\n",
    )
    report = _check(root, [doc])
    assert len(report.issues) == 3
    assert {issue.line for issue in report.issues} == {4, 5, 6}
    assert {issue.document for issue in report.issues} == {"docs/bad.md"}


def test_bom_module_and_bom_document_are_supported(tmp_path: Path) -> None:
    """UTF-8 BOM files behave the same as Python's own UTF-8 import parser."""
    root = _repo(tmp_path)
    bom_module = root / "src/cloud_robotics_sim/core/bom_mod.py"
    bom_module.parent.mkdir(parents=True, exist_ok=True)
    bom_module.write_bytes("class BomThing:\n    pass\n".encode("utf-8-sig"))
    doc = root / "README.md"
    doc.write_bytes(
        "```python\nfrom cloud_robotics_sim.core.bom_mod import BomThing\n```\n".encode(
            "utf-8-sig"
        )
    )

    report = _check(root, [doc])
    assert report.issues == ()
    assert report.blocks_checked == 1


def test_getattr_requires_specific_approved_exception(tmp_path: Path) -> None:
    """PEP 562 exports are rejected unless explicitly whitelisted with a reason."""
    root = _repo(tmp_path)
    _write(
        root / "src/cloud_robotics_sim/dynamic.py",
        "def __getattr__(name):\n    return object()\n",
    )
    doc = _write(
        root / "README.md",
        "```python\nfrom cloud_robotics_sim.dynamic import LazyThing\n```\n",
    )
    assert "unapproved __getattr__" in _check(root, [doc]).issues[0].reason

    approved = {
        ("src/cloud_robotics_sim/dynamic.py", "LazyThing"): "reviewed lazy export"
    }
    report = check_documents(root, [doc], ignored_files={}, dynamic_exports=approved)
    assert report.issues == ()

    with pytest.raises(ValueError, match="blank dynamic-export reason"):
        check_documents(
            root,
            [doc],
            ignored_files={},
            dynamic_exports={("x.py", "Y"): ""},
        )


def test_file_ignore_requires_reason_and_non_stale_key(tmp_path: Path) -> None:
    """File-level exemptions are explicit, non-empty and cannot go stale."""
    root = _repo(tmp_path)
    doc = _write(
        root / "README.md",
        "```python\nfrom cloud_robotics_sim.missing import Nope\n```\n",
    )
    ignored = check_documents(
        root,
        [doc],
        ignored_files={"README.md": "historical pseudocode"},
        dynamic_exports={},
    )
    assert ignored.issues == ()
    assert ignored.ignored_files == 1

    with pytest.raises(ValueError, match="blank ignore reason"):
        check_documents(
            root,
            [doc],
            ignored_files={"README.md": " "},
            dynamic_exports={},
        )
    with pytest.raises(ValueError, match="stale ignored documents"):
        check_documents(
            root,
            None,
            ignored_files={"docs/removed.md": "old document"},
            dynamic_exports={},
        )


def test_all_alone_does_not_create_missing_export_and_indented_blocks_checked(
    tmp_path: Path,
) -> None:
    """``__all__`` alone is not an export and indented fences are inspected."""
    root = _repo(tmp_path)
    _write(
        root / "src/cloud_robotics_sim/all_only.py",
        '__all__ = ["Ghost"]\n',
    )
    doc = _write(
        root / "README.md",
        "- Example:\n\n  ```python\n  from cloud_robotics_sim.all_only import Ghost\n  ```\n",
    )
    report = _check(root, [doc])
    assert len(report.issues) == 1
    assert report.issues[0].line == 4
    assert report.blocks_checked == 1


def test_non_parseable_fragment_counted_and_bad_module_parse_distinguished(
    tmp_path: Path,
) -> None:
    """Pseudocode is counted separately; real module syntax errors are explicit."""
    root = _repo(tmp_path)
    _write(
        root / "src/cloud_robotics_sim/broken.py",
        "def broken(:\n    pass\n",
    )
    doc = _write(
        root / "README.md",
        "```python\ndef fragment(:\n```\n"
        "```python\nfrom cloud_robotics_sim.broken import X\n```\n",
    )
    report = _check(root, [doc])
    assert len(report.syntax_errors) == 1
    assert len(report.issues) == 1
    assert "module source cannot be parsed" in report.issues[0].reason


def test_repository_document_imports_have_zero_violations() -> None:
    """The checked-in PR-1 documentation set passes with zero ignored files."""
    root = Path(__file__).resolve().parents[2]
    report = check_documents(root, ignored_files=FILE_IGNORE_REASONS)
    assert FILE_IGNORE_REASONS == {}
    assert report.issues == ()
    assert report.ignored_files == 0
    assert report.files_scanned >= 100
    assert report.blocks_checked >= 200
