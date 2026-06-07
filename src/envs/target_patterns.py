"""Target-pattern generators for the drawing-arm task.

Each pattern is a callable returning an (N, 2) array of (x, y) target points
in the canvas frame. The canvas is a square of side ``CANVAS_SIDE`` (m)
centered at the canvas origin (0, 0, 0); positive x points to the robot's
right, positive y points to the canvas's "up" in the camera frame.

Patterns are intentionally simple closed/open curves so that:
  * the agent can compute a meaningful reward signal (distance to nearest
    target point), and
  * the drawing is visually interpretable when rendered.
"""
from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np

# Canvas geometry — keep in sync with `DrawingArmEnv`.
# v4: smaller canvas (0.40 m) to match the shortened arm.
CANVAS_SIDE: float = 0.40  # metres
CANVAS_HALF: float = CANVAS_SIDE / 2.0
N_TARGET_POINTS: int = 64  # resolution of target trajectory representation


# --------------------------------------------------------------------------- #
#  Pattern generators
# --------------------------------------------------------------------------- #
def _circle(n: int = N_TARGET_POINTS, radius: float = 0.12) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.stack([radius * np.cos(t), radius * np.sin(t)], axis=1)


def _star(n: int = N_TARGET_POINTS, r_out: float = 0.14, r_in: float = 0.06) -> np.ndarray:
    pts: List[List[float]] = []
    for k in range(n):
        # Alternate outer / inner radius every 36° / 5 spikes
        theta = (k / n) * 2.0 * np.pi - np.pi / 2.0
        # Five-pointed star
        seg = (k / n) * 10.0
        i = int(np.floor(seg)) % 10
        # Interp between outer (even) and inner (odd) at each tip
        phase = seg - i
        if i % 2 == 0:
            r = r_out + (r_in - r_out) * phase
        else:
            r = r_in + (r_out - r_in) * phase
        pts.append([r * np.cos(theta), r * np.sin(theta)])
    return np.asarray(pts, dtype=np.float32)


def _infinity(n: int = N_TARGET_POINTS, a: float = 0.14, b: float = 0.08) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    denom = 1.0 + np.sin(t) ** 2
    x = a * np.cos(t) / denom
    y = b * np.sin(t) * np.cos(t) / denom
    return np.stack([x, y], axis=1).astype(np.float32)


def _sine(n: int = N_TARGET_POINTS, amp: float = 0.08, freq: float = 2.5) -> np.ndarray:
    t = np.linspace(-0.15, 0.15, n)
    return np.stack([t, amp * np.sin(freq * np.pi * t / 0.15)], axis=1).astype(np.float32)


def _chinese_stroke_yong(n: int = N_TARGET_POINTS) -> np.ndarray:
    """First three strokes of the character 永 as a polyline.

    Coordinates are normalised so the bounding box fits inside the canvas.
    This is an intentionally stylised version — not calligraphic.
    """
    # Stroke 1: dot (top centre, small)
    s1_t = np.linspace(0.0, 1.0, n // 6)
    s1 = np.stack([0.01 * np.cos(2 * np.pi * s1_t), 0.13 - 0.02 * s1_t], axis=1)
    # Stroke 2: horizontal line (left to right) across the middle
    s2_t = np.linspace(0.0, 1.0, n // 3)
    s2 = np.stack([-0.12 + 0.24 * s2_t, 0.03 + 0.004 * np.sin(s2_t * np.pi)], axis=1)
    # Stroke 3: vertical hook (down then small hook right)
    s3_t = np.linspace(0.0, 1.0, n - len(s1) - len(s2))
    s3_x = 0.03 + 0.02 * np.sin(2 * np.pi * s3_t)
    s3_y = -0.04 - 0.16 * s3_t + 0.02 * np.maximum(0, s3_t - 0.85)
    s3 = np.stack([s3_x, s3_y], axis=1)
    pts = np.concatenate([s1, s2, s3], axis=0)
    return pts.astype(np.float32)


PATTERNS: Dict[str, Callable[[], np.ndarray]] = {
    "circle": _circle,
    "star": _star,
    "infinity": _infinity,
    "sine": _sine,
    "chinese_yong": _chinese_stroke_yong,
}


def sample_target(rng: np.random.Generator | None = None) -> tuple[str, np.ndarray]:
    """Sample a target pattern uniformly at random.

    Returns:
        (pattern_name, (N, 2) target points in canvas frame)
    """
    if rng is None:
        rng = np.random.default_rng()
    name = rng.choice(list(PATTERNS.keys()))
    return str(name), PATTERNS[name]()


def n_target_points() -> int:
    """Default target-point resolution."""
    return N_TARGET_POINTS
