"""Multi-CALF package."""

from pathlib import Path

repo_root = Path(__file__).parent.parent
src_path = repo_root / "src"
run_path = repo_root / "run"

# Ensure custom environments are registered on package import.
from . import envs  # noqa: F401
