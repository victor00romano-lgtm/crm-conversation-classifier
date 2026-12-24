"""compare_golds: Cohen's kappa and the paired CI on cases with a known answer."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _mod():
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    spec = importlib.util.spec_from_file_location("cg", ROOT / "tools" / "compare_golds.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_kappa_perfect_and_chance():
    m = _mod()
    a = ["x", "y"] * 10
    assert m.kappa(a, a) == 1.0
    assert abs(m.kappa(["x", "x", "y", "y"], ["x", "y", "x", "y"])) < 1e-9  # agrees 50% = expected by chance


def test_paired_ci_zero_when_golds_equal():
    m = _mod()
    g = ["a", "b", "a", "b", "a", "b"] * 5
    p = ["a", "b", "b", "b", "a", "a"] * 5
    lo, hi = m.ic_pareado(lambda y, q: m.macro_f1(y, q, ["a", "b"]), g, g, p, 200)
    assert lo == 0 and hi == 0
