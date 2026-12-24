"""Tests use synthetic data ONLY. Nothing here reads data/ or real conversations."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def load_script(name):
    """Imports a script whose name starts with a number (e.g. 00b_prepare_chunks.py)."""
    spec = importlib.util.spec_from_file_location(name.replace(".py", "").replace("-", "_"), ROOT / "src" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
