"""Create a synthetic, rights-safe miniature sequence and annotations."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "data" / "demo"
    root.mkdir(parents=True, exist_ok=True)
    frames = []
    for index in range(8):
        image = Image.new("RGB", (320, 240), (231, 237, 241))
        draw = ImageDraw.Draw(image)
        draw.rectangle([112, 38, 202, 209], fill=(180, 194, 207), outline=(110, 125, 139), width=2)
        draw.ellipse([128, 16, 183, 70], fill=(226, 189, 160), outline=(90, 80, 70))
        grip = [161 + index * 2, 128 - index]
        head = [66 + index * 11, 190 - index * 4]
        draw.line([tuple(grip), tuple(head)], fill=(20, 25, 30), width=3)
        draw.ellipse([head[0] - 8, head[1] - 5, head[0] + 8, head[1] + 5], fill=(10, 12, 15))
        distractor = [254 - index * 2, 92 + index * 5]
        draw.line([(224, 48), tuple(distractor)], fill=(105, 110, 116), width=3)
        image_name = f"frame_{index:02d}.png"
        image.save(root / image_name)
        frames.append({
            "frame_id": f"frame_{index:02d}", "image": image_name, "grip_anchor": grip, "body_scale": 104.0,
            "candidate_endpoints": [head, distractor, [235, 181], [79, 72]],
            "ground_truth": {"clubhead": head, "shaft": [*grip, *head]},
        })
    (root / "annotations.json").write_text(json.dumps({"license": "CC0-1.0 synthetic demo", "frames": frames}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
