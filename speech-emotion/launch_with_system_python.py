"""Run project entrypoints using system Python with the project venv as fallback."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: py -3 launch_with_system_python.py <target-script>")

    project_root = Path(__file__).resolve().parent
    target_script = project_root / sys.argv[1]
    site_packages = project_root / "venv" / "Lib" / "site-packages"

    if not target_script.exists():
        raise SystemExit(f"Target script not found: {target_script}")
    if not site_packages.exists():
        raise SystemExit(f"Site-packages directory not found: {site_packages}")

    # Keep the system interpreter's own site-packages first so a CUDA-enabled
    # torch install can override the legacy CPU-only torch bundled in /venv.
    sys.path.insert(0, str(project_root))
    if str(site_packages) not in sys.path:
        sys.path.append(str(site_packages))
    runpy.run_path(str(target_script), run_name="__main__")


if __name__ == "__main__":
    main()
