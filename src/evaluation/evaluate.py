"""Evaluation with two protocols:

1. ``fixed-template`` (1 episode per pattern): used to draw clean
   trajectory overlays; deterministic given the seed.

2. ``perturbed`` (N episodes per pattern, default 20): the target
   pattern is randomly scaled (±15%), rotated (±15°), and translated
   (±0.02 m), and the initial joint pose is perturbed by
   ``±0.10 rad``.  Reports mean ± std.

Usage:
    python -m src.evaluation.evaluate \
        --protocol fixed --out results/metrics_fixed.json
    python -m src.evaluation.evaluate \
        --protocol perturbed --n_perturbed 20 --out results/metrics_perturbed.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Tuple

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch  # noqa: F401  (forces CPU torch import before SB3)
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from src.envs.drawing_arm import DrawingArmEnv
from src.envs.target_patterns import PATTERNS, N_TARGET_POINTS


# --------------------------------------------------------------------------- #
#  Per-episode roll-out
# --------------------------------------------------------------------------- #
def evaluate_episode(
    env: DrawingArmEnv, model: PPO, deterministic: bool = True
) -> Tuple[Dict, np.ndarray]:
    obs, info = env.reset()
    base_env = env.env if hasattr(env, "env") else env
    target_pts = np.array(base_env.target_pts, copy=True)
    total_r = 0.0
    while True:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, r, term, trunc, info = env.step(action)
        total_r += r
        if term or trunc:
            return {
                "reward": float(total_r),
                "completion": float(info.get("completion", 0.0)),
                "success": bool(info.get("success", False)),
                "length": int(base_env._step_count),
                "target": base_env.target_name,
                "trail": list(base_env._trail),
                "canvas": base_env._canvas_image(),
            }, target_pts


def hausdorff(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    d_ab = np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2), axis=1)
    d_ba = np.min(np.linalg.norm(b[:, None, :] - a[None, :, :], axis=2), axis=1)
    return float(max(d_ab.mean(), d_ba.mean()))


# --------------------------------------------------------------------------- #
#  Target perturbation
# --------------------------------------------------------------------------- #
def perturb_target(
    pts: np.ndarray,
    rng: np.random.Generator,
    scale_range: Tuple[float, float] = (0.85, 1.15),
    rot_range_deg: Tuple[float, float] = (-15.0, 15.0),
    trans_range: Tuple[float, float] = (-0.02, 0.02),
) -> np.ndarray:
    """Apply a random similarity transform to ``pts``."""
    s = rng.uniform(*scale_range)
    theta = math.radians(rng.uniform(*rot_range_deg))
    tx, ty = rng.uniform(*trans_range, size=2)
    R = np.array([[math.cos(theta), -math.sin(theta)],
                  [math.sin(theta),  math.cos(theta)]], dtype=np.float32)
    return (pts @ R.T) * s + np.array([tx, ty], dtype=np.float32)


# --------------------------------------------------------------------------- #
#  Summarisation
# --------------------------------------------------------------------------- #
def summarise(records: List[Dict]) -> Dict:
    n = len(records)
    if n == 0:
        return {"n": 0}
    arr_rew = np.array([r["reward"] for r in records])
    arr_comp = np.array([r["completion"] for r in records])
    arr_succ = np.array([float(r["success"]) for r in records])
    arr_len = np.array([r["length"] for r in records])
    arr_haus = np.array([r["hausdorff_to_target"] for r in records])
    return {
        "n": n,
        "reward_mean": float(arr_rew.mean()),
        "reward_std": float(arr_rew.std(ddof=min(n - 1, 1))),
        "completion_mean": float(arr_comp.mean()),
        "completion_std": float(arr_comp.std(ddof=min(n - 1, 1))),
        "success_rate": float(arr_succ.mean()),
        "length_mean": float(arr_len.mean()),
        "hausdorff_mean_cm": float(np.nanmean(arr_haus) * 100),
    }


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="models/ppo_drawing_arm.zip")
    p.add_argument("--protocol", choices=["fixed", "perturbed", "both"], default="both")
    p.add_argument("--n_perturbed", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_fixed", type=str, default="results/metrics_fixed.json")
    p.add_argument("--out_perturbed", type=str, default="results/metrics_perturbed.json")
    p.add_argument("--out", type=str, default="results/metrics.json",
                   help="Combined output when --protocol both")
    return p.parse_args()


def run_fixed(model: PPO, seed: int) -> List[Dict]:
    """One deterministic episode per pattern (used for trajectory overlay)."""
    records: List[Dict] = []
    rng = np.random.default_rng(seed)
    for name, gen in PATTERNS.items():
        env = DrawingArmEnv(
            render_mode="direct",
            target_points=gen(),
            seed=seed,
        )
        env = Monitor(env, filename=None)
        rec, tgt = evaluate_episode(env, model, deterministic=True)
        rec["pattern"] = name
        rec["hausdorff_to_target"] = hausdorff(
            np.asarray([(x, y) for (x, y, p) in rec["trail"] if p], dtype=np.float32),
            tgt,
        )
        records.append(rec)
    return records


def run_perturbed(model: PPO, n_per: int, seed: int) -> List[Dict]:
    """``n_per`` episodes per pattern with random target & initial-joint noise."""
    records: List[Dict] = []
    rng = np.random.default_rng(seed)
    for name, gen in PATTERNS.items():
        base = gen()
        for k in range(n_per):
            perturbed = perturb_target(base, rng)
            base_env = DrawingArmEnv(
                render_mode="direct",
                target_points=perturbed,
                seed=int(rng.integers(0, 2**31 - 1)),
            )
            env = Monitor(base_env, filename=None)
            obs, _ = env.reset()
            # Perturb the initial joint pose by up to ±0.10 rad AFTER reset
            base_env._q = base_env._q + rng.uniform(-0.10, 0.10, size=3).astype(np.float32)
            base_env._prev_ee_canvas = base_env._ee_canvas_pos()
            obs = base_env._get_obs()
            rec, tgt = evaluate_episode_from_obs(env, model, obs, base_env, deterministic=True)
            rec["pattern"] = name
            rec["hausdorff_to_target"] = hausdorff(
                np.asarray([(x, y) for (x, y, p) in rec["trail"] if p], dtype=np.float32),
                tgt,
            )
            records.append(rec)
    return records


def evaluate_episode_from_obs(
    env, model: PPO, obs: np.ndarray, base_env, deterministic: bool = True
) -> Tuple[Dict, np.ndarray]:
    target_pts = np.array(base_env.target_pts, copy=True)
    total_r = 0.0
    while True:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, r, term, trunc, info = env.step(action)
        total_r += r
        if term or trunc:
            return {
                "reward": float(total_r),
                "completion": float(info.get("completion", 0.0)),
                "success": bool(info.get("success", False)),
                "length": int(base_env._step_count),
                "target": base_env.target_name,
                "trail": list(base_env._trail),
                "canvas": base_env._canvas_image(),
            }, target_pts


def main() -> None:
    args = parse_args()
    model = PPO.load(args.model, device="cpu")

    summary: Dict = {
        "model": args.model,
        "seed": args.seed,
    }
    print("=" * 64)
    if args.protocol in ("fixed", "both"):
        records = run_fixed(model, args.seed)
        out = {
            "protocol": "fixed-template",
            "n_episodes": len(records),
            "overall": summarise(records),
            "per_pattern": {
                pat: summarise([r for r in records if r["pattern"] == pat])
                for pat in PATTERNS
            },
        }
        os.makedirs(os.path.dirname(args.out_fixed), exist_ok=True)
        # serialise (drop the large trail/canvas arrays)
        with open(args.out_fixed, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"[fixed] wrote {args.out_fixed}")
        for pat, s in out["per_pattern"].items():
            print(
                f"  {pat:>14s}: comp={s['completion_mean']:.3f}±{s['completion_std']:.3f}  "
                f"succ={s['success_rate']:.0%}  haus={s['hausdorff_mean_cm']:.2f}cm"
            )
        summary["fixed"] = out

    if args.protocol in ("perturbed", "both"):
        records = run_perturbed(model, args.n_perturbed, args.seed)
        out = {
            "protocol": "perturbed",
            "n_per_pattern": args.n_perturbed,
            "n_episodes": len(records),
            "overall": summarise(records),
            "per_pattern": {
                pat: summarise([r for r in records if r["pattern"] == pat])
                for pat in PATTERNS
            },
        }
        os.makedirs(os.path.dirname(args.out_perturbed), exist_ok=True)
        with open(args.out_perturbed, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"[perturbed] wrote {args.out_perturbed}  "
              f"({len(records)} eps, {args.n_perturbed}/pattern, "
              "scale±15%, rot±15°, trans±2cm, q0±0.10rad)")
        for pat, s in out["per_pattern"].items():
            print(
                f"  {pat:>14s}: comp={s['completion_mean']:.3f}±{s['completion_std']:.3f}  "
                f"succ={s['success_rate']:.0%}  haus={s['hausdorff_mean_cm']:.2f}cm"
            )
        summary["perturbed"] = out

    if args.protocol == "both":
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"[both] wrote combined {args.out}")


if __name__ == "__main__":
    main()
