from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from monoclub_minimal import infer  # noqa: E402


if __name__ == "__main__":
    output = infer(ROOT / "data" / "demo", ROOT / "outputs")
    print(f"Wrote {len(output['predictions'])} predictions to outputs/predictions.json")
