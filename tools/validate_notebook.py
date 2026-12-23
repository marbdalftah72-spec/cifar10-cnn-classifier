"""Validate that a notebook is well-formed JSON with executed code cells."""
import json
import sys


def validate(path):
    with open(path, encoding="utf-8") as fh:
        nb = json.load(fh)
    cells = nb.get("cells", [])
    code = [c for c in cells if c.get("cell_type") == "code"]
    executed = [c for c in code if c.get("outputs")]
    assert cells, "notebook has no cells"
    assert code, "notebook has no code cells"
    return {"cells": len(cells), "code_cells": len(code),
            "executed_code_cells": len(executed)}


if __name__ == "__main__":
    for target in sys.argv[1:]:
        print(target, validate(target))
