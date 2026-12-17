"""Run project entrypoints using system Python and project dependencies as fallback."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: py -3 launch_with_system_python.py <target-script>")

    project_root = Path(__file__).resolve().parent
    target_script = project_root / sys.argv[1]

    if not target_script.exists():
        raise SystemExit(f"Target script not found: {target_script}")

    sys.path.insert(0, str(project_root))
    runpy.run_path(str(target_script), run_name="__main__")


if __name__ == "__main__":
    main()
