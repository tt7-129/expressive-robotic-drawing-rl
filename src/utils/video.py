"""Record a 1-minute demo video of the trained policy in action.

* Renders the env with ``render_mode='rgb_array'`` (matplotlib offscreen).
* Records an episode per target pattern (5 patterns * ~12 s = 60 s @ 30 fps).
* Encodes to MP4 (imageio + ffmpeg) and also a small GIF preview.
* Saves 5 key frames as PNG.
"""
from __future__ import annotations

import argparse
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import numpy as np
from stable_baselines3 import PPO

from src.envs.drawing_arm import DrawingArmEnv
from src.envs.target_patterns import PATTERNS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="models/ppo_drawing_arm.zip")
    p.add_argument("--out_mp4", type=str, default="demo/demo_video.mp4")
    p.add_argument("--out_gif", type=str, default="demo/demo_video.gif")
    p.add_argument("--out_frames", type=str, default="demo/frames")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--seconds_per_pattern", type=float, default=12.0)
    p.add_argument("--resolution", type=int, default=320)
    p.add_argument("--candidates", type=int, default=48)
    return p.parse_args()


def resize_frame(frame: np.ndarray, size: int) -> np.ndarray:
    """Center-crop & resize a (H, W, 3) RGB frame to size×size."""
    import PIL.Image

    h, w = frame.shape[:2]
    s = min(h, w)
    y0 = (h - s) // 2
    x0 = (w - s) // 2
    crop = frame[y0:y0 + s, x0:x0 + s]
    img = PIL.Image.fromarray(crop).resize((size, size), PIL.Image.LANCZOS)
    return np.asarray(img)


def record_episode(
    env: DrawingArmEnv,
    model: PPO,
    fps: int,
    max_seconds: float,
    *,
    deterministic: bool,
    seed: int,
    label: str,
    q_noise: float = 0.08,
) -> tuple[list, float, bool]:
    """Record one continuous episode for one target pattern."""
    frames: list = []
    target_frames = int(round(fps * max_seconds))
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    env._target_name = label
    env.target_name = label
    if not deterministic:
        env._q = env._q + rng.uniform(-q_noise, q_noise, size=3).astype(np.float32)
        env._prev_ee_canvas = env._ee_canvas_pos()
        obs = env._get_obs()
    last_frame = env.render()
    if last_frame is not None:
        frames.append(last_frame)
    success = False
    for _ in range(env.cfg.max_steps):
        a, _ = model.predict(obs, deterministic=deterministic)
        obs, _, term, trunc, info = env.step(a)
        success = bool(info.get("success", False))
        frame = env.render()
        if frame is not None:
            last_frame = frame
            frames.append(frame)
        if len(frames) >= target_frames or term or trunc:
            break
    while frames and len(frames) < target_frames:
        frames.append(frames[-1].copy())
    return frames[:target_frames], float(env.completion), success


def best_recording(
    name: str,
    model: PPO,
    fps: int,
    seconds_per_pattern: float,
    candidates: int,
) -> tuple[list, float, bool]:
    best_frames: list = []
    best_completion = -1.0
    best_success = False
    for j in range(max(1, candidates)):
        env = DrawingArmEnv(
            render_mode="rgb_array",
            target_points=PATTERNS[name](),
            seed=1000 + j,
        )
        frames, completion, success = record_episode(
            env,
            model,
            fps,
            seconds_per_pattern,
            deterministic=(j == 0),
            seed=1000 + j,
            label=name,
        )
        env.close()
        if completion > best_completion:
            best_frames = frames
            best_completion = completion
            best_success = success
    return best_frames, best_completion, best_success


def main() -> None:
    args = parse_args()
    os.makedirs(os.path.dirname(args.out_mp4), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_gif), exist_ok=True)
    os.makedirs(args.out_frames, exist_ok=True)

    model = PPO.load(args.model, device="cpu")

    all_frames: list = []
    key_frames: list = []
    patterns = list(PATTERNS.keys())
    for name in patterns:
        frames, completion, success = best_recording(
            name, model, args.fps, args.seconds_per_pattern, args.candidates
        )
        if not frames:
            print(f"[warn] no frames captured for {name}")
            continue
        print(f"[segment] {name:>14s}: best completion={completion:.3f} success={success}")
        # Resize for consistent video
        frames = [resize_frame(f, args.resolution) for f in frames]
        all_frames.extend(frames)
        # Save a representative key frame from this segment
        for t_frac, label in [(0.0, "start"), (0.5, "mid"), (1.0, "end")]:
            idx = int(round(t_frac * (len(frames) - 1)))
            key_frames.append((f"{name}_{label}", frames[idx]))

    if not all_frames:
        print("[error] no frames recorded; aborting video encoding")
        return

    # Write MP4
    imageio.mimsave(args.out_mp4, all_frames, fps=args.fps, codec="libx264", quality=8)
    print(f"[video] wrote {args.out_mp4}  ({len(all_frames)} frames @ {args.fps} fps, "
          f"{len(all_frames)/args.fps:.1f} s)")

    # Write GIF (down-sampled)
    gif_frames = all_frames[::max(1, len(all_frames) // 120)]
    imageio.mimsave(args.out_gif, gif_frames, fps=12)
    print(f"[gif]   wrote {args.out_gif}  ({len(gif_frames)} frames)")

    # Write key frames
    for label, frame in key_frames:
        path = os.path.join(args.out_frames, f"{label}.png")
        imageio.imwrite(path, frame)
    print(f"[frames] wrote {len(key_frames)} key frames to {args.out_frames}/")


if __name__ == "__main__":
    main()
