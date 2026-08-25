"""Minimal, dependency-light implementation of MonoClub-style joint inference.

This demonstration uses supplied grip anchors and candidate endpoints.  It does
not include the paper's trained pose, shaft-strip, or clubhead segmentation
networks.  It implements the reproducible inference ingredients: candidate
states, image-space shaft/head evidence, a body-scaled length prior, and
temporal dynamic programming.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


DEFAULT_CONFIG = {
    "weight_shaft": 2.25,
    "weight_head": 1.55,
    "weight_length": 1.25,
    "transition_weight": 0.70,
    "length_target_body_scale": 1.15,
    "length_log_sigma": 0.62,
    "line_samples": 48,
    "head_radius_px": 7,
}


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / max(norm, 1e-6)


def _sample_gray(gray: np.ndarray, point: np.ndarray) -> float:
    height, width = gray.shape
    x = int(np.clip(round(float(point[0])), 0, width - 1))
    y = int(np.clip(round(float(point[1])), 0, height - 1))
    return float(gray[y, x]) / 255.0


def _line_dark_support(gray: np.ndarray, grip: np.ndarray, head: np.ndarray, count: int) -> float:
    values = [_sample_gray(gray, grip * (1.0 - alpha) + head * alpha) for alpha in np.linspace(0.08, 0.92, count)]
    return float(np.clip(1.0 - np.mean(values), 0.0, 1.0))


def _head_darkness(gray: np.ndarray, head: np.ndarray, radius: int) -> float:
    height, width = gray.shape
    cx, cy = int(round(float(head[0]))), int(round(float(head[1])))
    x0, x1 = max(0, cx - radius), min(width, cx + radius + 1)
    y0, y1 = max(0, cy - radius), min(height, cy + radius + 1)
    patch = gray[y0:y1, x0:x1]
    return float(np.clip(1.0 - patch.mean() / 255.0, 0.0, 1.0)) if patch.size else 0.0


def _length_score(length: float, body_scale: float, config: dict[str, float]) -> float:
    ratio = length / max(body_scale, 1e-6)
    delta = math.log(max(ratio, 1e-6) / config["length_target_body_scale"])
    return float(math.exp(-0.5 * (delta / config["length_log_sigma"]) ** 2))


def _candidate_features(image_path: Path, frame: dict[str, Any], config: dict[str, float]) -> list[dict[str, float]]:
    gray = np.asarray(Image.open(image_path).convert("L"), dtype=np.float32)
    grip = np.asarray(frame["grip_anchor"], dtype=np.float32)
    body_scale = float(frame["body_scale"])
    candidates: list[dict[str, float]] = []
    for endpoint in frame["candidate_endpoints"]:
        head = np.asarray(endpoint, dtype=np.float32)
        length = float(np.linalg.norm(head - grip))
        shaft = _line_dark_support(gray, grip, head, int(config["line_samples"]))
        head_score = _head_darkness(gray, head, int(config["head_radius_px"]))
        length_score = _length_score(length, body_scale, config)
        emission = (
            config["weight_shaft"] * shaft
            + config["weight_head"] * head_score
            + config["weight_length"] * length_score
        )
        candidates.append({
            "head_x": float(head[0]), "head_y": float(head[1]), "grip_x": float(grip[0]), "grip_y": float(grip[1]),
            "shaft_support": shaft, "head_evidence": head_score, "length_score": length_score, "emission": emission,
        })
    return candidates


def _transition(previous: dict[str, float], current: dict[str, float], config: dict[str, float]) -> float:
    previous_head = np.asarray([previous["head_x"], previous["head_y"]])
    current_head = np.asarray([current["head_x"], current["head_y"]])
    previous_vec = previous_head - np.asarray([previous["grip_x"], previous["grip_y"]])
    current_vec = current_head - np.asarray([current["grip_x"], current["grip_y"]])
    head_change = float(np.linalg.norm(current_head - previous_head))
    angle = math.acos(float(np.clip(np.dot(_unit(previous_vec), _unit(current_vec)), -1.0, 1.0)))
    return -config["transition_weight"] * (head_change / 75.0 + angle / math.pi)


def infer(dataset_dir: Path, output_dir: Path, config: dict[str, float] | None = None) -> dict[str, Any]:
    config = {**DEFAULT_CONFIG, **(config or {})}
    annotation = json.loads((dataset_dir / "annotations.json").read_text(encoding="utf-8"))
    frames = annotation["frames"]
    candidates = [_candidate_features(dataset_dir / frame["image"], frame, config) for frame in frames]
    scores: list[np.ndarray] = [np.asarray([candidate["emission"] for candidate in candidates[0]], dtype=float)]
    backpointers: list[np.ndarray] = []
    for frame_index in range(1, len(candidates)):
        previous_scores = scores[-1]
        frame_scores, frame_backpointer = [], []
        for current in candidates[frame_index]:
            options = np.asarray([previous_scores[index] + _transition(previous, current, config) for index, previous in enumerate(candidates[frame_index - 1])])
            best = int(options.argmax())
            frame_scores.append(current["emission"] + float(options[best] - previous_scores[best]))
            frame_backpointer.append(best)
        scores.append(np.asarray(frame_scores, dtype=float))
        backpointers.append(np.asarray(frame_backpointer, dtype=int))
    selected = [int(scores[-1].argmax())]
    for pointer in reversed(backpointers):
        selected.append(int(pointer[selected[-1]]))
    selected.reverse()
    predictions = []
    for frame, frame_candidates, chosen in zip(frames, candidates, selected):
        result = {"frame_id": frame["frame_id"], "image": frame["image"], **frame_candidates[chosen], "candidate_index": chosen}
        predictions.append(result)
        _render_overlay(dataset_dir / frame["image"], result, output_dir / "overlays" / f"{frame['frame_id']}.png")
    payload = {"method": "minimal_joint_inference", "config": config, "predictions": predictions}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "predictions.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _render_overlay(image_path: Path, prediction: dict[str, float], output_path: Path) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    grip = (prediction["grip_x"], prediction["grip_y"])
    head = (prediction["head_x"], prediction["head_y"])
    draw.line([grip, head], fill=(0, 200, 255), width=3)
    for point, colour in ((grip, (255, 210, 0)), (head, (255, 40, 60))):
        x, y = point
        draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=colour)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
