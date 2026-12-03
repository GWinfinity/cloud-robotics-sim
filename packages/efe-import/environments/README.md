# Probe environments

The importer's contract, golden, and render checks use only Python plus
PyYAML/numpy. World probes are optional and must be run explicitly.

`probe-venvs.yaml` records the pinned interpreter/package set for each suite.
The paths are relative to the consumer checkout, not this package.

To rebuild one environment from the pins:

```powershell
uv run --project packages/efe-import python packages/efe-import/environments/rebuild.py .kgvenv
```

The script creates the venv when missing and installs only the declared
packages. It does not download task assets; use `efe-import fetch --execute`
for the explicit upstream mirroring step.
