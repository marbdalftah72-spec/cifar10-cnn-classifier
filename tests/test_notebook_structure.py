import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
from validate_notebook import validate

ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestCompactNotebook(unittest.TestCase):
    def test_structure(self):
        stats = validate(ROOT / "notebooks" / "CIFAR10_CNN_Compact_Executed.ipynb")
        self.assertGreaterEqual(stats["cells"], 10)
        self.assertGreaterEqual(stats["executed_code_cells"], 5)


if __name__ == "__main__":
    unittest.main()
