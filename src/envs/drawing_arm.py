"""Pure-numpy 2D drawing-arm environment.

A planar 3-link revolute arm. Forward kinematics is analytic. The "physics"
are simple joint-velocity integration with damping, plus a soft self-collision
penalty between the second link and the base. The canvas is a square region
in the (x, y) plane; the pen draws when the end effector is inside the canvas
and ``pen_down`` is True.

Why pure-numpy (and not PyBullet)?

* The task is 2D, so the third dimension is wasted compute.
* PyBullet does not provide pre-built wheels for every Python version, and
  requires a C++ toolchain on macOS.
* Forward kinematics for a 3R planar arm is 6 lines of math — pulling in a
  full physics engine for it is over-engineering.
* A pure-numpy simulator is *fully deterministic* across platforms, which
  is essential for reproducible RL training.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .target_patterns import CANVAS_HALF, CANVAS_SIDE, N_TARGET_POINTS, sample_target

# --------------------------------------------------------------------------- #
#  Robot / scene parameters
# --------------------------------------------------------------------------- #
# v4: shortened arm so the EE can comfortably sweep inside a 0.40 m canvas
LINK_LENGTHS: Tuple[float, float, float] = (0.14, 0.12, 0.10)  # metres
LINK_MASS:    Tuple[float, float, float] = (0.30, 0.25, 0.20)
MAX_JOINT_VEL: float = 4.0              # rad / s
JOINT_DAMP:    float = 0.05              # velocity damping per step
JOINT_LIMITS:  Tuple[float, float] = (-np.pi, np.pi)

WORKSPACE_RADIUS = sum(LINK_LENGTHS) * 0.95

# Pen / canvas
PEN_RADIUS: float = 0.005                # metres
CANVAS_PIXELS: int = 64                  # resolution of internal canvas grid

# Episode
MAX_STEPS: int = 400
CONTROL_DT: float = 1.0 / 50.0           # 50 Hz control

# Reward weights — see report §4 for ablation
# v4: REMOVE the static "path" reward entirely (it caused reward-hacking
# where the agent learned to hover near a cluster of points).  Drive
# learning purely off *active* completion of new points + sweep bonuses.
REWARD = {
    "complete":  10.0,   # per newly-covered target point
    "sweep":     8.0,    # extra bonus for ≥ 3 new points in a single step
    "sweep_big": 15.0,   # ≥ 5 new points in a single step
    "smooth":    0.005,  # -‖Δaction‖² (jerk proxy)
    "energy":    0.0002, # -‖dq‖²
    "out":      -1.0,    # per-step out-of-bounds penalty
    "time":     -0.10,   # per-step time penalty (encourages completion)
    "bonus":    200.0,   # one-shot on success
    "success_threshold": 0.90,
}
SIGMA_DIST: float = 0.025                # metres


@dataclass
class ArmConfig:
    link_lengths: Tuple[float, float, float] = LINK_LENGTHS
    max_joint_vel: float = MAX_JOINT_VEL
    dt: float = CONTROL_DT
    max_steps: int = MAX_STEPS


# --------------------------------------------------------------------------- #
#  Forward kinematics
# --------------------------------------------------------------------------- #
def forward_kinematics(
    q: np.ndarray, link_lengths: np.ndarray
) -> np.ndarray:
    """Joint + EE positions in the arm base frame (shape (n_joints + 2, 2))."""
    pos = [[0.0, 0.0]]
    x, y, theta = 0.0, 0.0, 0.0
    for i, L in enumerate(link_lengths):
        theta += float(q[i])
        x += float(L) * math.cos(theta)
        y += float(L) * math.sin(theta)
        pos.append([x, y])
    pos.append([x, y])  # pen tip
    return np.asarray(pos, dtype=np.float32)


# --------------------------------------------------------------------------- #
#  Drawing-arm environment
# --------------------------------------------------------------------------- #
class DrawingArmEnv(gym.Env):
    """A 3-link planar drawing arm. Pure-numpy physics.

    Parameters
    ----------
    render_mode : "direct" | "human" | "rgb_array"
        * ``direct``  — headless, fastest (training)
        * ``human``   — opens a matplotlib interactive window (debug)
        * ``rgb_array`` — offscreen matplotlib render, returns frames (video)
    """

    metadata = {"render_modes": ["direct", "human", "rgb_array"], "render_fps": 30}

    OBS_DIM = (
        3 * 2      # joint angles (sin, cos)
        + 3        # joint velocities
        + 2        # EE (x, y) in canvas frame
        + 1        # pen-down flag (always 1 in v3)
        + 2 * N_TARGET_POINTS
    )

    # ------------------------------------------------------------------ #
    def __init__(
        self,
        render_mode: str = "direct",
        max_steps: int = MAX_STEPS,
        target_points: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
        canvas_pixels: int = CANVAS_PIXELS,
    ) -> None:
        super().__init__()
        assert render_mode in self.metadata["render_modes"]
        self.cfg = ArmConfig(max_steps=max_steps)
        self.render_mode = render_mode
        self._fixed_target = target_points
        self._rng = np.random.default_rng(seed)
        self._target_name = "circle"
        self._canvas_pixels = canvas_pixels

        # v3: action is 3D — always pen-down
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.OBS_DIM,), dtype=np.float32
        )

        # State
        self._q: Optional[np.ndarray] = None
        self._dq: Optional[np.ndarray] = None
        self._pen_down: bool = True
        self._trail: List[Tuple[float, float, bool]] = []
        self._step_count: int = 0
        self._last_action: Optional[np.ndarray] = None
        self._current_action: Optional[np.ndarray] = None
        self._covered_mask: Optional[np.ndarray] = None
        # Public, read-only views (per-step, updated by step())
        self.target_pts: Optional[np.ndarray] = None
        self.target_name: str = "circle"
        self.completion: float = 0.0
        self.canvas_grid: Optional[np.ndarray] = None
        # private aliases to keep current code working
        self._target_pts: Optional[np.ndarray] = None
        self._target_name: str = "circle"
        self._completion: float = 0.0
        self._canvas_grid: Optional[np.ndarray] = None  # (H, W) uint8, 0 or 255
        self._prev_ee_canvas: Optional[np.ndarray] = None

        # Rendering
        self._fig = None
        self._ax = None
        self._img_artist = None
        self._line_artist = None
        self._trail_artist = None
        self._target_artist = None

    # ------------------------------------------------------------------ #
    #  Observation helpers
    # ------------------------------------------------------------------ #
    def _ee_canvas_pos(self) -> np.ndarray:
        assert self._q is not None
        pos = forward_kinematics(self._q, np.asarray(self.cfg.link_lengths))
        ee = pos[-1]
        # Arm base frame == canvas frame (centred at origin), with y mirrored
        # so that "up" matches the matplotlib render.
        return np.array([ee[0], ee[1]], dtype=np.float32)

    def _get_obs(self) -> np.ndarray:
        assert self._q is not None and self._dq is not None
        ee = self._ee_canvas_pos()
        target = (
            self._target_pts
            if self._target_pts is not None
            else np.zeros((N_TARGET_POINTS, 2), dtype=np.float32)
        )
        target_norm = (target / CANVAS_HALF).clip(-1.0, 1.0).reshape(-1)
        ee_norm = (ee / CANVAS_HALF).clip(-1.0, 1.0)
        obs = np.concatenate(
            [
                np.sin(self._q), np.cos(self._q),
                self._dq / self.cfg.max_joint_vel,
                ee_norm,
                np.array([1.0 if self._pen_down else 0.0], dtype=np.float32),
                target_norm,
            ]
        ).astype(np.float32)
        assert obs.shape == (self.OBS_DIM,)
        return obs

    # ------------------------------------------------------------------ #
    #  Reward
    # ------------------------------------------------------------------ #
    @staticmethod
    def _point_to_segment_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom < 1e-9:
            return float(np.linalg.norm(p - a))
        t = float(np.dot(p - a, ab)) / denom
        t = max(0.0, min(1.0, t))
        return float(np.linalg.norm(p - (a + t * ab)))

    def _compute_reward(self, newly_covered: int) -> Tuple[float, Dict[str, float]]:
        """Compute the per-step reward.

        Important: this function is *read-only* with respect to the
        ``_covered_mask`` and ``_canvas_grid``.  All mutation happens
        in :meth:`step` (the single source of truth), which counts
        ``newly_covered`` and passes the count here.  Computing
        coverage twice in different places was a v4 bug that caused
        ``r_complete`` / ``r_sweep`` / ``r_sweep_big`` to always be 0.
        """
        assert (
            self._q is not None
            and self._dq is not None
            and self._target_pts is not None
            and self._covered_mask is not None
        )
        ee = self._ee_canvas_pos()

        # 1) Completion (counted in step())
        r_complete = float(newly_covered)
        r_sweep = 1.0 if newly_covered >= 3 else 0.0
        r_sweep_big = 1.0 if newly_covered >= 5 else 0.0

        # 2) Smoothness: penalise |Δaction|² (jerk proxy)
        r_smooth = 0.0
        if self._last_action is not None and self._current_action is not None:
            delta = self._current_action[:3] - self._last_action[:3]
            r_smooth = -float(np.sum(delta ** 2))

        # 3) Energy
        r_energy = -float(np.sum(self._dq ** 2))

        # 4) Out-of-canvas penalty
        r_out = REWARD["out"] if (np.abs(ee) > CANVAS_HALF * 1.05).any() else 0.0

        # 5) Time penalty
        r_time = REWARD["time"]

        # 6) Bonus on success
        r_bonus = REWARD["bonus"] if self._completion >= REWARD["success_threshold"] else 0.0

        reward = (
            REWARD["complete"] * r_complete
            + REWARD["sweep"] * r_sweep
            + REWARD["sweep_big"] * r_sweep_big
            + REWARD["smooth"] * r_smooth
            + REWARD["energy"] * r_energy
            + r_out
            + r_time
            + r_bonus
        )
        info = {
            "r_complete": r_complete,
            "r_sweep": float(r_sweep),
            "r_sweep_big": float(r_sweep_big),
            "r_smooth": float(r_smooth),
            "r_energy": float(r_energy),
            "r_out": float(r_out),
            "r_time": float(r_time),
            "r_bonus": float(r_bonus),
            "completion": self._completion,
            "newly_covered": newly_covered,
            "target": self._target_name,
        }
        return float(reward), info

    # ------------------------------------------------------------------ #
    #  Canvas rasterisation
    # ------------------------------------------------------------------ #
    def _stamp_canvas(self, pt_world: np.ndarray) -> None:
        """Stamp a small filled circle at world-coord ``pt_world`` onto the grid."""
        assert self._canvas_grid is not None
        H = W = self._canvas_pixels
        # World → grid
        u = (pt_world[0] + CANVAS_HALF) / CANVAS_SIDE * W
        v = (CANVAS_HALF - pt_world[1]) / CANVAS_SIDE * H   # y-down in grid
        r_px = max(1, int(round(PEN_RADIUS * 2.0 / CANVAS_SIDE * W)))
        u0, v0 = int(round(u)), int(round(v))
        for du in range(-r_px, r_px + 1):
            for dv in range(-r_px, r_px + 1):
                if du * du + dv * dv > r_px * r_px:
                    continue
                uu, vv = u0 + du, v0 + dv
                if 0 <= uu < W and 0 <= vv < H:
                    self._canvas_grid[vv, uu] = 255

    def _canvas_image(self) -> np.ndarray:
        assert self._canvas_grid is not None
        return np.stack(
            [self._canvas_grid, self._canvas_grid, self._canvas_grid], axis=-1
        ).astype(np.uint8)

    # ------------------------------------------------------------------ #
    #  Reset / step
    # ------------------------------------------------------------------ #
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        # Initial pose so EE starts *inside* the canvas (v4).  With L=(0.14,
        # 0.12, 0.10) and q=[π/2, -π/2, -π/4] the EE lands at ≈ (0.19, 0.07)
        # — inside the ±0.20 canvas, near the top-right where the circle
        # pattern starts.
        self._q = np.array([math.pi / 2, -math.pi / 2, -math.pi / 4], dtype=np.float32)
        self._dq = np.zeros(3, dtype=np.float32)
        self._pen_down = True
        self._step_count = 0
        self._last_action = np.zeros(4, dtype=np.float32)
        self._current_action = np.zeros(4, dtype=np.float32)

        if self._fixed_target is not None:
            self._target_pts = self._fixed_target.astype(np.float32)
            self._target_name = "fixed"
        else:
            self._target_name, self._target_pts = sample_target(self._rng)

        self._covered_mask = np.zeros(len(self._target_pts), dtype=bool)
        self._completion = 0.0
        self._canvas_grid = np.zeros((self._canvas_pixels, self._canvas_pixels), dtype=np.uint8)
        self._prev_ee_canvas = self._ee_canvas_pos()
        self._trail = [
            (float(self._prev_ee_canvas[0]), float(self._prev_ee_canvas[1]), True)
        ]
        # Expose public read-only views
        self.target_pts = self._target_pts
        self.target_name = self._target_name
        self.completion = self._completion
        self.canvas_grid = self._canvas_grid

        return self._get_obs(), {
            "target": self._target_name,
            "completion": 0.0,
        }

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float32).reshape(3)
        action = np.clip(action, -1.0, 1.0)

        # Save current action *before* overwriting _last_action, so compute_reward
        # can compute the jerk (Δa) correctly.
        if self._last_action is not None:
            self._last_action = self._current_action.copy() if self._current_action is not None else self._last_action
        self._current_action = action.copy()

        # Joint-velocity integration
        dq_cmd = action * self.cfg.max_joint_vel * self.cfg.dt
        self._q = self._q + dq_cmd
        self._q = np.clip(self._q, JOINT_LIMITS[0], JOINT_LIMITS[1])

        # Pen always down in v3
        self._pen_down = True

        # Simple damping
        self._dq = dq_cmd / max(self.cfg.dt, 1e-6) * JOINT_DAMP

        self._step_count += 1
        prev_ee = self._prev_ee_canvas
        ee_now = self._ee_canvas_pos()

        # === SINGLE SOURCE OF TRUTH for coverage ============================
        # Count newly-covered target points along the EE segment, and update
        # ``_covered_mask`` + ``_canvas_grid`` here only.  ``_compute_reward``
        # receives the count and must not touch the mask.
        newly_covered_this_step = 0
        if self._pen_down and prev_ee is not None:
            seg = np.stack([prev_ee, ee_now], axis=0)
            for i in range(len(self._target_pts)):
                if self._covered_mask[i]:
                    continue
                d_seg = self._point_to_segment_dist(self._target_pts[i], seg[0], seg[1])
                if d_seg < PEN_RADIUS * 4.0:
                    self._covered_mask[i] = True
                    newly_covered_this_step += 1
        # Also stamp the current EE point so the rendered canvas has a
        # continuous stroke even if the segment check missed very-close points.
        if self._pen_down and (np.abs(ee_now) < CANVAS_HALF).all():
            self._stamp_canvas(ee_now)
        # ====================================================================

        self._prev_ee_canvas = ee_now
        self._completion = float(self._covered_mask.mean())
        self._trail.append((float(ee_now[0]), float(ee_now[1]), self._pen_down))
        # Sync public read-only views
        self.completion = self._completion
        self.target_name = self._target_name

        reward, info = self._compute_reward(newly_covered_this_step)
        info["completion"] = self._completion
        info["target"] = self._target_name
        # last_action was already updated at the top; nothing to do here.

        # Termination
        terminated = False
        truncated = False
        if self._completion >= REWARD["success_threshold"]:
            terminated = True
            info["success"] = True
        if self._step_count >= self.cfg.max_steps:
            truncated = True
        if np.linalg.norm(ee_now) > WORKSPACE_RADIUS:
            terminated = True
            info["out_of_workspace"] = True
            reward = min(reward, -1.0)

        if terminated or truncated:
            info["trail"] = list(self._trail)
            info["canvas"] = self._canvas_image()
        return self._get_obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------ #
    #  Rendering (matplotlib)
    # ------------------------------------------------------------------ #
    def _init_renderer(self) -> None:
        if self._fig is not None:
            return
        import matplotlib

        matplotlib.use("Agg" if self.render_mode == "rgb_array" else "TkAgg")
        import matplotlib.pyplot as plt

        self._fig, self._ax = plt.subplots(figsize=(4, 4), dpi=100)
        self._ax.set_xlim(-CANVAS_HALF - 0.05, CANVAS_HALF + 0.05)
        self._ax.set_ylim(-CANVAS_HALF - 0.05, CANVAS_HALF + 0.05)
        self._ax.set_aspect("equal")
        self._ax.set_title("Drawing arm")
        self._ax.grid(True, alpha=0.3)
        # Canvas outline
        from matplotlib.patches import Rectangle

        self._ax.add_patch(
            Rectangle(
                (-CANVAS_HALF, -CANVAS_HALF),
                CANVAS_SIDE,
                CANVAS_SIDE,
                fill=False,
                edgecolor="black",
                linewidth=1.5,
            )
        )
        # Canvas image
        canvas_img = np.ones((self._canvas_pixels, self._canvas_pixels, 3), dtype=np.float32)
        self._img_artist = self._ax.imshow(
            canvas_img,
            extent=(-CANVAS_HALF, CANVAS_HALF, -CANVAS_HALF, CANVAS_HALF),
            origin="lower",
            interpolation="nearest",
            vmin=0.0, vmax=1.0,
            zorder=1,
        )
        # Target points (will be updated)
        if self._target_pts is not None:
            (self._target_artist,) = self._ax.plot(
                self._target_pts[:, 0], self._target_pts[:, 1],
                "g.", markersize=3, alpha=0.5, zorder=2, label="target",
            )
        # Arm + trail
        (self._trail_artist,) = self._ax.plot(
            [], [], "-", color="#f2f2f2", linewidth=2.2, alpha=0.95, zorder=2.5,
            label="trace",
        )
        (self._line_artist,) = self._ax.plot([], [], "-", color="#1f77b4", linewidth=3, zorder=3)
        (self._ee_artist,) = self._ax.plot([], [], "o", color="red", markersize=8, zorder=4)
        self._plt = plt

    def _update_renderer(self) -> None:
        assert self._fig is not None and self._ax is not None
        pos = forward_kinematics(self._q, np.asarray(self.cfg.link_lengths))
        self._line_artist.set_data(pos[:, 0], pos[:, 1])
        self._ee_artist.set_data([pos[-1, 0]], [pos[-1, 1]])
        pen_xy = np.array([(x, y) for (x, y, p) in self._trail if p], dtype=np.float32)
        if len(pen_xy):
            self._trail_artist.set_data(pen_xy[:, 0], pen_xy[:, 1])
        # Keep the raster canvas subdued; the explicit trail line is clearer for video.
        img = np.full((self._canvas_pixels, self._canvas_pixels, 3), 0.16, dtype=np.float32)
        self._img_artist.set_data(img)
        self._ax.set_title(f"{self._target_name}  coverage {self._completion:.0%}", fontsize=10)

    def render(self) -> Optional[np.ndarray]:
        if self.render_mode == "direct":
            return None
        self._init_renderer()
        self._update_renderer()
        if self.render_mode == "rgb_array":
            self._fig.canvas.draw()
            w, h = self._fig.canvas.get_width_height()
            if hasattr(self._fig.canvas, "tostring_rgb"):
                buf = self._fig.canvas.tostring_rgb()
                return np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).copy()
            rgba = np.asarray(self._fig.canvas.buffer_rgba())
            return rgba[:, :, :3].copy()
        # 'human' mode
        self._plt.pause(0.001)
        return None

    def close(self) -> None:
        if self._fig is not None:
            import matplotlib.pyplot as plt

            plt.close(self._fig)
            self._fig = None
            self._ax = None
            self._img_artist = None
            self._line_artist = None
            self._trail_artist = None
            self._target_artist = None
