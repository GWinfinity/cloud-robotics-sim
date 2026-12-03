# Command-line entry point for the standalone import project.
#
# The consumer repository is an input, not an import: resolve it from
# EFE_IMPORT_REPO_ROOT or the current directory before importing compiler code.

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .adapters.worlds import WorldExportRequest, exporter_for_suite
from .contract import load_legacy_kb, task_irs_from_kb
from .golden import DEFAULT_BASELINE, write_baseline
from .paths import discover_repo_root
from .pipeline import write_bundle
from .suites import load_suite_spec
from .verify import verify_all


def _compile_main(argv: Sequence[str]) -> int:
    from . import compile as compiler

    return compiler.main(list(argv))


def _compile_kb_files(root: Path) -> list[Path]:
    compile_dir = root / "data" / "efe" / "compile"
    return sorted(path for path in compile_dir.glob("*.yaml") if not path.name.endswith(".predicates.yaml"))


def _cmd_compile(args: argparse.Namespace) -> int:
    argv: list[str] = ["--suite", args.suite]
    if args.resolve:
        argv.append("--resolve")
    if args.extract_specs:
        argv.append("--extract-specs")
    if args.check:
        argv.append("--check")
    return _compile_main(argv)


def _cmd_resolve(args: argparse.Namespace) -> int:
    argv = ["--suite", args.suite, "--resolve"]
    if args.check:
        argv.append("--check")
    return _compile_main(argv)


def _cmd_render(args: argparse.Namespace) -> int:
    argv = ["--suite", args.suite]
    if args.check:
        argv.append("--check")
    return _compile_main(argv)


def _cmd_check(args: argparse.Namespace) -> int:
    root = discover_repo_root()
    suites = [args.suite] if args.suite else [p.stem for p in _compile_kb_files(root)]
    failed: list[str] = []
    for suite in suites:
        print(f"== {suite} ==")
        if _compile_main(["--suite", suite, "--check"]) != 0:
            failed.append(suite)
    if failed:
        print(f"failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


def _cmd_contract(args: argparse.Namespace) -> int:
    root = discover_repo_root()
    paths = [root / "data" / "efe" / "compile" / f"{args.suite}.yaml"] if args.suite else _compile_kb_files(root)
    total = 0
    problems = 0
    for path in paths:
        suite = path.stem
        irs = task_irs_from_kb(suite, load_legacy_kb(path))
        total += len(irs)
        for task in irs:
            errors = task.validate() + task.schema_errors()
            if errors:
                problems += 1
                print(f"{task.id}: {', '.join(errors)}")
        if args.verbose:
            print(f"{suite}: {len(irs)} tasks")
    print(f"tasks={total} invalid={problems}")
    return 1 if problems else 0


def _cmd_bundle(args: argparse.Namespace) -> int:
    root = discover_repo_root()
    out_path, payload = write_bundle(root, Path(args.out), args.name, suite=args.suite)
    print(f"bundle -> {out_path} ({len(payload['files'])} files, digest={payload['digest']})")
    return 0


def _cmd_suites(args: argparse.Namespace) -> int:
    root = discover_repo_root()
    for path in _compile_kb_files(root):
        kb = load_legacy_kb(path)
        simulator = (kb.get("source") or {}).get("simulator", "?")
        tasks = len(kb.get("tasks") or {})
        pending = len(kb.get("pending_tasks") or [])
        print(f"{path.stem}\t{simulator}\ttasks={tasks}\tpending={pending}")
    return 0


def _cmd_inventory(args: argparse.Namespace) -> int:
    root = discover_repo_root()
    path = root / "data" / "efe" / "tasks" / f"{args.suite}.json"
    inventory = json.loads(path.read_text(encoding="utf-8"))
    tasks = inventory.get("tasks") or []
    print(f"{args.suite}\ttasks={len(tasks)}\tn_dirs={inventory.get('n_task_dirs', '?')}")
    if args.verbose:
        for task in tasks:
            print(f"{task.get('name')}\t{task.get('family', '?')}")
    return 0


def _cmd_baseline(args: argparse.Namespace) -> int:
    root = discover_repo_root()
    out_path = Path(args.out) if args.out else DEFAULT_BASELINE
    path = write_baseline(root, out_path)
    print(f"golden baseline -> {path}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    root = discover_repo_root()
    requested = args.golden or args.contract or args.bundle
    errors = verify_all(
        root=root,
        golden=args.golden or not requested,
        contract=args.contract,
        suite=args.suite,
        baseline_path=Path(args.baseline) if args.baseline else DEFAULT_BASELINE,
        bundle_path=Path(args.bundle) if args.bundle else None,
    )
    for error in errors:
        print(error, file=sys.stderr)
    print(f"verify | errors={len(errors)}")
    return 1 if errors else 0


def _cmd_export_world(args: argparse.Namespace) -> int:
    root = discover_repo_root()
    spec = load_suite_spec(args.suite)
    python = Path(args.python).resolve() if args.python else None
    request = WorldExportRequest(
        suite=args.suite,
        spec=spec,
        repo_root=root,
        tasks=tuple(args.task or ()),
        python=python,
        execute=args.execute,
    )
    commands = exporter_for_suite(args.suite).export(request)
    print(f"world export {args.suite} | commands={len(commands)} execute={args.execute}")
    return 0


def _script_command(root: Path, script: Path, args: Sequence[str], python: str | None) -> list[str]:
    return [python or sys.executable, str(root / "tools" / script), *args]


def _cmd_fetch(args: argparse.Namespace) -> int:
    root = discover_repo_root()
    command = _script_command(root, Path("fetch_upstream_assets.py"), args.args, args.python)
    print(" ".join(command))
    if args.execute:
        subprocess.run(command, cwd=root, check=True)
    return 0


def _cmd_probe(args: argparse.Namespace) -> int:
    root = discover_repo_root()
    spec = load_suite_spec(args.suite)
    command = _script_command(root, Path(f"{spec.world_exporter}.py"), args.args, args.python)
    if spec.suite.startswith("robocasa") and "--suite" not in command:
        command.extend(["--suite", spec.suite])
    if not args.args:
        command.append("--check-assets")
    print(" ".join(command))
    if args.execute:
        subprocess.run(command, cwd=root, check=True)
    return 0


def _add_suite_check(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--suite", required=True)
    parser.add_argument("--check", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="efe-import")
    parser.add_argument("--repo-root", help="consumer repository root (default: discover)")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    compile_parser = sub.add_parser("compile", help="compile one suite to schema v1 (legacy alias)")
    compile_parser.add_argument("--suite", required=True)
    compile_parser.add_argument("--resolve", action="store_true")
    compile_parser.add_argument("--extract-specs", action="store_true")
    compile_parser.add_argument("--check", action="store_true")
    compile_parser.set_defaults(func=_cmd_compile)

    resolve_parser = sub.add_parser("resolve", help="resolve predicates into a compile KB")
    _add_suite_check(resolve_parser)
    resolve_parser.set_defaults(func=_cmd_resolve)

    render_parser = sub.add_parser("render", help="render a compile KB to schema-v1 YAML")
    _add_suite_check(render_parser)
    render_parser.set_defaults(func=_cmd_render)

    check_parser = sub.add_parser("check", help="check compiled suites in sync")
    check_parser.add_argument("--suite")
    check_parser.set_defaults(func=_cmd_check)

    contract_parser = sub.add_parser("contract", help="validate legacy KB as TaskIR")
    contract_parser.add_argument("--suite")
    contract_parser.add_argument("--verbose", action="store_true")
    contract_parser.set_defaults(func=_cmd_contract)

    bundle_parser = sub.add_parser("bundle", help="write a deterministic artifact manifest")
    bundle_parser.add_argument("--out", default="dist/bundles")
    bundle_parser.add_argument("--name", default="efe-bundle")
    bundle_parser.add_argument("--suite")
    bundle_parser.set_defaults(func=_cmd_bundle)

    pack_parser = sub.add_parser("pack", help="alias for deterministic bundle")
    pack_parser.add_argument("--out", default="dist/bundles")
    pack_parser.add_argument("--name", default="efe-bundle")
    pack_parser.add_argument("--suite")
    pack_parser.set_defaults(func=_cmd_bundle)

    suites_parser = sub.add_parser("suites", help="list compile knowledge bases")
    suites_parser.set_defaults(func=_cmd_suites)

    inventory_parser = sub.add_parser("inventory", help="summarise one committed inventory")
    inventory_parser.add_argument("--suite", required=True)
    inventory_parser.add_argument("--verbose", action="store_true")
    inventory_parser.set_defaults(func=_cmd_inventory)

    baseline_parser = sub.add_parser("baseline", help="write the golden artifact baseline")
    baseline_parser.add_argument("--out")
    baseline_parser.set_defaults(func=_cmd_baseline)

    verify_parser = sub.add_parser("verify", help="verify golden hashes and TaskIR contracts")
    verify_parser.add_argument("--golden", action="store_true", help="verify compiled artifact hashes")
    verify_parser.add_argument("--contract", action="store_true", help="validate compile KBs as TaskIR")
    verify_parser.add_argument("--bundle", help="verify a deterministic bundle manifest")
    verify_parser.add_argument("--suite")
    verify_parser.add_argument("--baseline")
    verify_parser.set_defaults(func=_cmd_verify)

    export_parser = sub.add_parser("export-world", help="plan or run a suite's world exporter")
    export_parser.add_argument("--suite", required=True)
    export_parser.add_argument("--task", action="append")
    export_parser.add_argument("--python", help="probe venv interpreter")
    export_parser.add_argument("--execute", action="store_true")
    export_parser.set_defaults(func=_cmd_export_world)

    fetch_parser = sub.add_parser("fetch", help="plan or run upstream mirroring")
    fetch_parser.add_argument("--python")
    fetch_parser.add_argument("--execute", action="store_true")
    fetch_parser.add_argument("args", nargs=argparse.REMAINDER)
    fetch_parser.set_defaults(func=_cmd_fetch)

    probe_parser = sub.add_parser("probe", help="plan or run a suite's probe check")
    probe_parser.add_argument("--suite", required=True)
    probe_parser.add_argument("--python")
    probe_parser.add_argument("--execute", action="store_true")
    probe_parser.add_argument("args", nargs=argparse.REMAINDER)
    probe_parser.set_defaults(func=_cmd_probe)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.repo_root:
        os.environ["EFE_IMPORT_REPO_ROOT"] = str(Path(args.repo_root).resolve())
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
