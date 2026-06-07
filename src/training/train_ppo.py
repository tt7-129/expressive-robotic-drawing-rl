"""PPO training entry point for the drawing-arm task.

Usage:
    python -m src.training.train_ppo --total_timesteps 200000
    python -m src.training.train_ppo --total_timesteps 1000   # smoke test
"""
from __future__ import annotations

import argparse
import os
import sys
import time

# Make the project root importable when invoked as ``python -m src.training.train_ppo``
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from src.envs.drawing_arm import DrawingArmEnv  # noqa: E402
from src.training.callbacks import DrawingArmLogger  # noqa: E402
from src.utils.seeds import set_global_seed  # noqa: E402


def make_env_fn(rank: int, seed: int, render_mode: str = "direct"):
    def _thunk() -> gym.Env:
        env = DrawingArmEnv(render_mode=render_mode, seed=seed + rank)
        env = Monitor(env, filename=None)
        return env

    return _thunk


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PPO on the drawing-arm env.")
    p.add_argument("--total_timesteps", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_envs", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--ent_coef", type=float, default=0.05)
    p.add_argument("--n_steps", type=int, default=2048)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--n_epochs", type=int, default=10)
    p.add_argument("--clip_range", type=float, default=0.2)
    p.add_argument("--save_dir", type=str, default="models")
    p.add_argument("--log_dir", type=str, default="logs")
    p.add_argument("--eval_every", type=int, default=2048)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--render_mode", type=str, default="direct",
                   choices=["direct", "gui", "rgb_array"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    tb_dir = os.path.join(args.log_dir, "tb")
    os.makedirs(tb_dir, exist_ok=True)

    # Vectorised env
    env_fns = [make_env_fn(i, args.seed, render_mode=args.render_mode) for i in range(args.n_envs)]
    env = DummyVecEnv(env_fns)
    env.seed(args.seed)

    # PPO model with linear LR schedule.
    # NOTE: Stable Baselines 3 passes ``progress_remaining`` which goes from
    # 1.0 (start) to 0.0 (end).  Multiplying by ``progress_remaining`` directly
    # gives a clean linear decay from ``args.lr`` down to 0.
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=lambda progress_remaining: args.lr * progress_remaining,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        ent_coef=args.ent_coef,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        clip_range=lambda progress_remaining: args.clip_range * (
            0.5 + 0.5 * progress_remaining
        ),  # clip 0.2 -> 0.1
        verbose=1,
        seed=args.seed,
        device=args.device,
        tensorboard_log=tb_dir,
        policy_kwargs=dict(
            net_arch=[128, 128],
            activation_fn=torch.nn.ReLU,
        ),
    )

    callback = DrawingArmLogger(
        log_path=args.log_dir,
        save_path=args.save_dir,
        eval_every=args.eval_every,
        verbose=1,
    )

    print(f"=== Training PPO for {args.total_timesteps} steps ===")
    t0 = time.time()
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=callback,
        tb_log_name="ppo_drawing_arm",
        progress_bar=False,
    )
    dt = time.time() - t0
    print(f"=== Training finished in {dt:.1f} s ===")

    final_path = os.path.join(args.save_dir, "ppo_drawing_arm")
    model.save(final_path)
    print(f"Final model saved to {final_path}.zip")
    env.close()


if __name__ == "__main__":
    main()
