"""Root Flask entrypoint."""

from runtime_bootstrap import ensure_runtime_dependencies

ensure_runtime_dependencies(("numpy", "flask", "flask_cors", "sklearn", "librosa", "torch", "transformers"))

from src.webapp.app import app, main


if __name__ == "__main__":
    main()
