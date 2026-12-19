#!/usr/bin/env python3
"""Statically validate repository-module imports in Markdown Python blocks.

Only repository prefixes are checked (``cloud_robotics_sim``, ``plugins`` and the
legacy ``genesis_cloud_sim`` prefix). Third-party imports are never installed or
imported. Code blocks are parsed with :mod:`ast`, never executed.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
import textwrap
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

REPOSITORY_PREFIXES = frozenset({"cloud_robotics_sim", "plugins", "genesis_cloud_sim"})

# Explicit exceptions for historical/design documents. Every entry needs a reason.
FILE_IGNORE_REASONS: dict[str, str] = {}

# (module file POSIX path, symbol) -> reason for reviewed PEP 562 exports.
DYNAMIC_EXPORT_REASONS: dict[tuple[str, str], str] = {}

_FENCE_RE = re.compile(
    r"^[ \t]*```([^\n]*)\n(.*?)^[ \t]*```[ \t]*$",
    re.MULTILINE | re.DOTALL,
)


@dataclass(frozen=True)
class ImportIssue:
    """One unresolved repository import found in a document."""

    document: str
    line: int
    target: str
    reason: str

    def format(self) -> str:
        """Return a compact human-readable diagnostic."""
        return f"{self.document}:{self.line}: {self.target} ({self.reason})"


@dataclass(frozen=True)
class DocumentImportReport:
    """Aggregate result of checking a set of Markdown documents."""

    issues: tuple[ImportIssue, ...]
    files_scanned: int
    ignored_files: int
    blocks_checked: int
    syntax_errors: tuple[str, ...]


@dataclass(frozen=True)
class _ModuleLocation:
    dotted: str
    file: Path | None
    is_package: bool


def default_documents(root: Path) -> list[Path]:
    """Return README, docs Markdown and plugin README documents under root."""
    documents = [root / "README.md"]
    docs_dir = root / "docs"
    plugins_dir = root / "plugins"
    if docs_dir.is_dir():
        documents.extend(sorted(docs_dir.glob("**/*.md")))
    if plugins_dir.is_dir():
        documents.extend(sorted(plugins_dir.glob("**/README.md")))
    unique: dict[str, Path] = {}
    for document in documents:
        if document.is_file():
            unique[document.resolve().as_posix()] = document
    return [unique[key] for key in sorted(unique)]


def _display_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _resolve_module(root: Path, dotted: str) -> _ModuleLocation | None:
    parts = dotted.split(".")
    if not parts or parts[0] not in REPOSITORY_PREFIXES:
        return None
    if parts[0] == "genesis_cloud_sim":
        return None
    if parts[0] == "cloud_robotics_sim":
        base = root / "src" / "cloud_robotics_sim"
    else:
        base = root / "plugins"
    candidate = base.joinpath(*parts[1:])
    init_file = candidate / "__init__.py"
    if candidate.is_dir() and init_file.is_file():
        return _ModuleLocation(dotted, init_file, True)
    module_file = candidate.with_suffix(".py")
    if module_file.is_file():
        return _ModuleLocation(dotted, module_file, False)
    if candidate.is_dir():
        return _ModuleLocation(dotted, None, True)
    return None


def _iter_runtime_statements(statements: Iterable[ast.stmt]) -> Iterator[ast.stmt]:
    """Yield module statements, expanding import guards but skipping functions/classes."""
    for statement in statements:
        yield statement
        if isinstance(statement, ast.If):
            if (
                isinstance(statement.test, ast.Name)
                and statement.test.id == "TYPE_CHECKING"
            ):
                yield from _iter_runtime_statements(statement.orelse)
            else:
                yield from _iter_runtime_statements(statement.body)
                yield from _iter_runtime_statements(statement.orelse)
        elif isinstance(statement, (ast.For, ast.AsyncFor, ast.While)):
            yield from _iter_runtime_statements(statement.body)
            yield from _iter_runtime_statements(statement.orelse)
        elif isinstance(statement, (ast.With, ast.AsyncWith)):
            yield from _iter_runtime_statements(statement.body)
        elif isinstance(statement, ast.Try):
            yield from _iter_runtime_statements(statement.body)
            for handler in statement.handlers:
                yield from _iter_runtime_statements(handler.body)
            yield from _iter_runtime_statements(statement.orelse)
            yield from _iter_runtime_statements(statement.finalbody)


class _ModuleSourceError(Exception):
    pass


def _static_exports(module: _ModuleLocation) -> tuple[set[str], bool]:
    """Return explicit module exports and whether the module defines ``__getattr__``."""
    if module.file is None:
        return set(), False
    try:
        tree = ast.parse(module.file.read_text(encoding="utf-8-sig"))
    except (SyntaxError, UnicodeDecodeError) as exc:
        raise _ModuleSourceError(str(exc)) from exc
    exports: set[str] = set()
    has_getattr = False
    for node in _iter_runtime_statements(tree.body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == "__getattr__":
                has_getattr = True
            else:
                exports.add(node.name)
        elif isinstance(node, ast.ClassDef):
            exports.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    exports.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            exports.add(node.target.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                exports.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    exports.add(alias.asname or alias.name)
    return exports, has_getattr


def _symbol_issue(
    root: Path,
    module: _ModuleLocation,
    symbol: str,
    dynamic_exports: Mapping[tuple[str, str], str],
) -> str | None:
    if symbol == "*":
        return None
    try:
        exports, has_getattr = _static_exports(module)
    except _ModuleSourceError as exc:
        return f"module source cannot be parsed ({exc})"
    if symbol in exports:
        return None
    if (
        module.is_package
        and _resolve_module(root, f"{module.dotted}.{symbol}") is not None
    ):
        return None
    module_key = _display_path(module.file, root) if module.file else module.dotted
    if (module_key, symbol) in dynamic_exports:
        return None
    if has_getattr:
        return "only provided by unapproved __getattr__ dynamic export"
    return "symbol is not statically exported or a submodule"


def check_documents(
    root: Path,
    documents: Iterable[Path] | None = None,
    *,
    ignored_files: Mapping[str, str] | None = None,
    dynamic_exports: Mapping[tuple[str, str], str] | None = None,
) -> DocumentImportReport:
    """Check repository imports in Python fenced blocks of Markdown files.

    Args:
        root: Repository root containing ``src/`` and ``plugins/``.
        documents: Markdown files to check; defaults to the standard PR-1 set.
        ignored_files: Relative POSIX document paths mapped to non-empty reasons.
        dynamic_exports: Reviewed ``(module_file, symbol)`` PEP 562 export exceptions.

    Returns:
        Structured issues and scan counts. Unparseable Python fragments are
        counted in ``syntax_errors`` for CLI reporting and are never executed.
    """
    root = root.resolve()
    ignore = dict(FILE_IGNORE_REASONS if ignored_files is None else ignored_files)
    dynamic = dict(
        DYNAMIC_EXPORT_REASONS if dynamic_exports is None else dynamic_exports
    )
    for path_key, reason in ignore.items():
        if not str(reason).strip():
            raise ValueError(f"blank ignore reason for {path_key!r}")
    for key, reason in dynamic.items():
        if not str(reason).strip():
            raise ValueError(f"blank dynamic-export reason for {key!r}")

    selected = list(default_documents(root) if documents is None else documents)
    selected_rel = {_display_path(path, root) for path in selected}
    stale = sorted(set(ignore) - selected_rel) if documents is None else []
    if stale:
        raise ValueError(
            f"stale ignored documents (remove or update): {', '.join(stale)}"
        )

    issues: list[ImportIssue] = []
    syntax_errors: list[str] = []
    ignored_count = 0
    blocks_checked = 0

    for document in selected:
        display = _display_path(document, root)
        if display in ignore:
            ignored_count += 1
            continue
        text = document.read_text(encoding="utf-8-sig")
        for match in _FENCE_RE.finditer(text):
            info = match.group(1).strip().split()
            language = info[0].lower() if info else ""
            if language not in {"python", "py"}:
                continue
            code = textwrap.dedent(match.group(2))
            first_code_line = text[: match.start(2)].count("\n") + 1
            try:
                tree = ast.parse(code)
            except SyntaxError:
                syntax_errors.append(f"{display}:{first_code_line}")
                continue
            blocks_checked += 1
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top not in REPOSITORY_PREFIXES:
                            continue
                        module = _resolve_module(root, alias.name)
                        if module is None:
                            issues.append(
                                ImportIssue(
                                    display,
                                    first_code_line + node.lineno - 1,
                                    alias.name,
                                    "module does not exist in src/ or plugins/",
                                )
                            )
                elif (
                    isinstance(node, ast.ImportFrom)
                    and node.level == 0
                    and node.module
                    and node.module.split(".")[0] in REPOSITORY_PREFIXES
                ):
                    module = _resolve_module(root, node.module)
                    line = first_code_line + node.lineno - 1
                    if module is None:
                        issues.append(
                            ImportIssue(
                                display,
                                line,
                                node.module,
                                "module does not exist in src/ or plugins/",
                            )
                        )
                        continue
                    for alias in node.names:
                        problem = _symbol_issue(root, module, alias.name, dynamic)
                        if problem is not None:
                            issues.append(
                                ImportIssue(
                                    display,
                                    line,
                                    f"{node.module}.{alias.name}",
                                    problem,
                                )
                            )

    return DocumentImportReport(
        tuple(issues),
        len(selected) - ignored_count,
        ignored_count,
        blocks_checked,
        tuple(syntax_errors),
    )


def main(argv: list[str] | None = None) -> int:
    """Run the documentation import gate and return its process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    report = check_documents(root)
    for path_key, reason in sorted(FILE_IGNORE_REASONS.items()):
        print(f"IGNORE {path_key}: {reason}")
    if report.syntax_errors:
        print(
            f"Note: {len(report.syntax_errors)} non-parseable Python fragments skipped "
            "(illustrative pseudocode; never executed): "
            + ", ".join(report.syntax_errors[:10])
            + (" ..." if len(report.syntax_errors) > 10 else "")
        )
    for issue in report.issues:
        print(issue.format(), file=sys.stderr)
    print(
        f"doc-import: files={report.files_scanned} ignored={report.ignored_files} "
        f"blocks={report.blocks_checked} issues={len(report.issues)}"
    )
    return 1 if report.issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
