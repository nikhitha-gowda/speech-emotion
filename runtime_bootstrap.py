"""Bootstrap missing dependencies from the bundled local Python runtime."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def ensure_runtime_dependencies(required_packages: tuple[str, ...]) -> None:
    """Expose bundled site-packages when the active interpreter is incomplete."""
    missing_packages = [
        package_name
        for package_name in required_packages
        if importlib.util.find_spec(package_name) is None
    ]
    if not missing_packages:
        return

    project_root = Path(__file__).resolve().parent
    candidate_site_packages = (
        project_root / "venv" / "Lib" / "site-packages",
        project_root / "tools" / "python-runtime" / "Lib" / "site-packages",
    )
    available_site_packages = [
        str(site_packages_path)
        for site_packages_path in candidate_site_packages
        if site_packages_path.exists()
    ]
    for site_packages_path in reversed(available_site_packages):
        if site_packages_path in sys.path:
            sys.path.remove(site_packages_path)
        sys.path.insert(0, site_packages_path)

    unresolved_packages = [
        package_name
        for package_name in required_packages
        if importlib.util.find_spec(package_name) is None
    ]
    if unresolved_packages:
        missing_text = ", ".join(unresolved_packages)
        raise ModuleNotFoundError(
            f"Required package(s) not available in the active environment or bundled runtime: {missing_text}"
        )
