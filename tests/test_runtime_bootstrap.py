import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from runtime_bootstrap import ensure_runtime_dependencies


class RuntimeBootstrapTests(unittest.TestCase):
    def test_project_packages_precede_system_packages_when_fallback_is_needed(self):
        project_root = Path(__file__).resolve().parents[1]
        preferred_path = project_root / "venv" / "Lib" / "site-packages"
        if not preferred_path.exists():
            preferred_path = project_root / "tools" / "python-runtime" / "Lib" / "site-packages"
        original_path = sys.path.copy()

        try:
            with patch(
                "runtime_bootstrap.importlib.util.find_spec",
                side_effect=[None, object()],
            ):
                ensure_runtime_dependencies(("missing_dependency",))

            self.assertEqual(sys.path[0], str(preferred_path))
        finally:
            sys.path[:] = original_path


if __name__ == "__main__":
    unittest.main()
