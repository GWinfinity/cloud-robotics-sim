# efe-import

Standalone import workflow for EFE/MuJoCo task ports.

The package owns the upstream-facing side of the pipeline: reading task
inventories, resolving task facts into simulator-neutral `TaskIR`, planning
world exports, rendering consumer schema-v1 configs, and producing
deterministic bundle manifests.

It does not import `cloud_robotics_sim`, Genesis, SAPIEN, or Isaac. The
consumer repository is an input, located through `EFE_IMPORT_REPO_ROOT` or by
walking up from the current working directory until `data/efe` is found.

## Layout

```text
src/efe_import/
  contract/         TaskIR, BundleManifest, JSON Schema, validation
  suites/           30 declarative suite policies plus their loader
  adapters/
    sources/        resolver registry and legacy resolver modules
    worlds/         four WorldExporter strategies plus legacy exporters
    judges/         judge-mode boundary
    robots/         robot-source boundary
  render/           schema-v1 renderer
  pipeline.py       deterministic bundle assembly
  verify.py         golden, contract, and bundle verification
  compile.py        compatibility entry point
environments/       optional probe-venv pins and rebuild script
golden/             committed 897-task / 30-suite hash baseline
tests/              contract, compile, suite, golden, bundle, world tests
```

## Commands

```bash
uv run --project packages/efe-import efe-import compile --suite metaworldplus --check
uv run --project packages/efe-import efe-import resolve --suite kinder
uv run --project packages/efe-import efe-import render --suite kinder --check
uv run --project packages/efe-import efe-import check
uv run --project packages/efe-import efe-import contract --verbose
uv run --project packages/efe-import efe-import verify --golden
uv run --project packages/efe-import efe-import verify --contract
uv run --project packages/efe-import efe-import bundle --out dist/bundles
uv run --project packages/efe-import efe-import bundle --suite metaworldplus --out dist/bundles
uv run --project packages/efe-import efe-import verify --bundle dist/bundles/efe-bundle.json
```

`fetch`, `probe`, and `export-world` print the exact command by default and
run it only with `--execute`. Probe environments are optional and are never
needed for the contract, golden, or render tests.

The legacy `tools/compile_efe_suite.py` and `tools/*_worlds.py` paths remain
compatibility shims.

## Verification gates

From the consumer repository root:

```powershell
.venv\Scripts\python.exe -m pytest packages/efe-import/tests -q
.venv\Scripts\python.exe -m ruff check packages/efe-import/src packages/efe-import/tests
.venv\Scripts\python.exe -m black --check --no-cache packages/efe-import/src packages/efe-import/tests
uv lock --check --project packages/efe-import
```

`verify --golden` checks all 897 compiled task configs and 30 suite files.
Rendering must remain byte-identical; the renderer must not rewrite the
`EFAIL` error text or suite headers. `bundle` sorts paths, omits wall-clock
timestamps, and hashes the canonical payload.

## Dependencies

Base dependencies are only Python, `numpy`, and `pyyaml`. MuJoCo-world helpers
are in the `worlds` extra. SAPIEN and USD/Isaac helpers are in separate extras
and must never be imported from the base package path.

## Repository split

The package already has its own `pyproject.toml`, lock file, and lock check.
Keep it in the monorepo while the renderer and adapter migration is being
stabilized. When the behavior is frozen, split it with:

```bash
git subtree split -P packages/efe-import
```