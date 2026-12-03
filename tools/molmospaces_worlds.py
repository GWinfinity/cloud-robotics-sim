# Compatibility shim: the implementation now lives in packages/efe-import.
# Probe venvs can run this file without installing the importer package.

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "packages" / "efe-import" / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
_TARGET = (
    Path(__file__).resolve().parents[1]
    / "packages"
    / "efe-import"
    / "src"
    / "efe_import"
    / "adapters"
    / "worlds"
    / "legacy"
    / "molmospaces_worlds.py"
)
_SPEC = importlib.util.spec_from_file_location("_efe_legacy_molmospaces_worlds", _TARGET)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"cannot load world exporter: {_TARGET}")
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)
for _name, _value in vars(_MODULE).items():
    if not _name.startswith("_"):
        globals()[_name] = _value
main = _MODULE.main

if __name__ == "__main__":
    raise SystemExit(main())
