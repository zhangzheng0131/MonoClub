from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
annotations = json.loads((ROOT / "data" / "demo" / "annotations.json").read_text(encoding="utf-8"))
predictions = json.loads((ROOT / "outputs" / "predictions.json").read_text(encoding="utf-8"))["predictions"]
truth = {frame["frame_id"]: np.asarray(frame["ground_truth"]["clubhead"], dtype=float) for frame in annotations["frames"]}
errors = [float(np.linalg.norm(np.asarray([item["head_x"], item["head_y"]]) - truth[item["frame_id"]])) for item in predictions]
print(json.dumps({"frames": len(errors), "MHE_px": round(float(np.mean(errors)), 3), "PCK@10": round(float(np.mean(np.asarray(errors) <= 10.0)), 3)}, indent=2))
