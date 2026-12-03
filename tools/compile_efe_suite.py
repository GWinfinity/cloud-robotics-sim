# Compatibility shim for the old tools/compile_efe_suite.py entry point.
#
# The implementation lives in packages/efe-import. Keep this file until all
# documented commands and external scripts have moved to `efe-import compile`.

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "packages" / "efe-import" / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from efe_import.compile import *  # noqa: E402,F403
from efe_import.compile import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
