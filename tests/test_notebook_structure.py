"""Structure checks for the CIFAR-10 notebook (standard library only)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ["CIFAR10_CNN_Project.ipynb"]


def _load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def test_notebook_is_valid_nbformat():
    for name in NOTEBOOKS:
        nb = _load(name)
        assert nb.get("nbformat") == 4
        assert isinstance(nb.get("cells"), list) and nb["cells"]


def test_notebook_has_code_cells():
    for name in NOTEBOOKS:
        nb = _load(name)
        code = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        assert len(code) >= 5


def test_no_embedded_credentials():
    pattern = re.compile(r"(api[_-]?key|password|secret|token)\s*=\s*['\"][^'\"]{8,}['\"]", re.I)
    for name in NOTEBOOKS:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert not pattern.search(text), name
