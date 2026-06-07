"""Generate all report figures: training curves, evaluation, trajectories."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from src.envs.drawing_arm import DrawingArmEnv, REWARD
from src.envs.target_patterns import (
    CANVAS_HALF, CANVAS_SIDE, PATTERNS, sample_target
)
from src.training.callbacks import DrawingArmLogger  # noqa: F401  (registers nothing)
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

OUT_DIR = "results"


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def smooth(values: List[float], window: int = 20) -> List[float]:
    if not values:
        return []
    arr = np.asarray(values, dtype=np.float32)
    if len(arr) < window:
        return arr.tolist()
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid").tolist()


def load_episode_log(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


# --------------------------------------------------------------------------- #
#  Figure 1: training curve
# --------------------------------------------------------------------------- #
def fig_training_curve(ep_log: List[dict], out_path: str) -> None:
    if not ep_log:
        print(f"[fig_training_curve] no episode log, skipping")
        return
    ts = [e["timesteps"] for e in ep_log]
    rew = [e["reward"] for e in ep_log]
    comp = [e["completion"] for e in ep_log]
    succ = [e["success"] for e in ep_log]

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.4))
    window = 20

    axes[0].plot(ts, rew, color="#1f77b4", alpha=0.3)
    axes[0].plot(ts[window - 1:], smooth(rew, window), color="#1f77b4", linewidth=2,
                 label="reward (smoothed)")
    axes[0].set_xlabel("Timesteps")
    axes[0].set_ylabel("Episode return")
    axes[0].set_title("Episode reward")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="best", fontsize=8)

    axes[1].plot(ts, comp, color="#2ca02c", alpha=0.3)
    axes[1].plot(ts[window - 1:], smooth(comp, window), color="#2ca02c", linewidth=2,
                 label="completion (smoothed)")
    threshold = REWARD["success_threshold"]
    axes[1].axhline(threshold, color="red", linestyle="--", alpha=0.6,
                    label=f"success threshold ({threshold:.1f})")
    axes[1].set_xlabel("Timesteps")
    axes[1].set_ylabel("Coverage ratio")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].set_title("Target coverage")
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="best", fontsize=8)

    # Rolling success rate
    rs = []
    rsw = []
    for i in range(len(succ)):
        win = succ[max(0, i - window + 1): i + 1]
        rs.append(np.mean(win))
        rsw.append(ts[i])
    axes[2].plot(rsw, rs, color="#d62728", linewidth=2)
    axes[2].set_xlabel("Timesteps")
    axes[2].set_ylabel(f"Success rate (rolling-{window})")
    axes[2].set_ylim(-0.02, 1.02)
    axes[2].set_title("Success rate")
    axes[2].grid(alpha=0.3)

    # Reward component decomposition (sample-level not available; we plot smoothed env reward)
    axes[3].hist(rew, bins=30, color="#9467bd", alpha=0.7)
    axes[3].set_xlabel("Episode return")
    axes[3].set_ylabel("Count")
    axes[3].set_title("Reward distribution")
    axes[3].grid(alpha=0.3)

    fig.suptitle("PPO Training on the Drawing-Arm Task", y=1.02, fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig_training_curve] → {out_path}")


# --------------------------------------------------------------------------- #
#  Figure 2: per-pattern evaluation (handles both v3 and v4 metrics formats)
# --------------------------------------------------------------------------- #
def fig_per_pattern(metrics: dict, out_path: str, title_suffix: str = "") -> None:
    """Render coverage / success / hausdorff for one protocol.

    Accepts both:
      * the old "v3" format (mean_completion, success_rate, mean_hausdorff)
      * the new "v4" format (completion_mean±std, success_rate, hausdorff_mean_cm)
    """
    pat = metrics.get("per_pattern", {})
    if not pat:
        return
    names = list(pat.keys())
    comp = [pat[n].get("mean_completion", pat[n].get("completion_mean", 0.0))
            for n in names]
    comp_std = [pat[n].get("completion_std", 0.0) for n in names]
    succ = [pat[n].get("success_rate", 0.0) for n in names]
    haus = [pat[n].get("mean_hausdorff", pat[n].get("hausdorff_mean_cm", 0.0)) * 100
            if "mean_hausdorff" in pat[n]
            else pat[n].get("hausdorff_mean_cm", 0.0)
            for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    x = np.arange(len(names))
    axes[0].bar(x, comp, yerr=comp_std, color="#2ca02c", alpha=0.85,
                capsize=4, error_kw=dict(ecolor="black", lw=1))
    threshold = REWARD["success_threshold"]
    axes[0].axhline(threshold, color="red", linestyle="--", alpha=0.6,
                    label=f"success threshold ({threshold:.1f})")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    axes[0].set_ylabel("Mean target coverage")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Coverage by pattern")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8)

    axes[1].bar(x, succ, color="#d62728", alpha=0.85)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    axes[1].set_ylabel("Success rate")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Success rate by pattern")
    axes[1].grid(axis="y", alpha=0.3)

    axes[2].bar(x, haus, color="#ff7f0e", alpha=0.85)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    axes[2].set_ylabel("Hausdorff distance (cm)")
    axes[2].set_title("Path error by pattern")
    axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle(f"Evaluation: per-pattern performance{title_suffix}",
                 y=1.02, fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig_per_pattern] → {out_path}")


# --------------------------------------------------------------------------- #
#  Figure 2b: robustness (fixed vs perturbed) comparison
# --------------------------------------------------------------------------- #
def fig_robustness(fixed: dict, perturbed: dict, out_path: str) -> None:
    pat = list(PATTERNS.keys())
    fixed_comp = [fixed["per_pattern"][p].get("mean_completion",
                  fixed["per_pattern"][p].get("completion_mean", 0.0)) for p in pat]
    pert_comp = [perturbed["per_pattern"][p].get("mean_completion",
                  perturbed["per_pattern"][p].get("completion_mean", 0.0)) for p in pat]
    pert_std = [perturbed["per_pattern"][p].get("completion_std", 0.0) for p in pat]
    x = np.arange(len(pat))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(x - w/2, fixed_comp, w, color="#1f77b4", alpha=0.85, label="fixed template")
    ax.bar(x + w/2, pert_comp, w, yerr=pert_std, capsize=4,
           color="#ff7f0e", alpha=0.85, label="perturbed (scale/rot/trans/q0)")
    threshold = REWARD["success_threshold"]
    ax.axhline(threshold, color="red", linestyle="--", alpha=0.6,
               label=f"success threshold ({threshold:.1f})")
    ax.set_xticks(x)
    ax.set_xticklabels(pat, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Mean coverage")
    ax.set_ylim(0, 1.05)
    ax.set_title("Robustness: fixed vs perturbed target")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig_robustness] → {out_path}")


# --------------------------------------------------------------------------- #
#  Figure 3: trajectory overlay (target vs actual) for each pattern
# --------------------------------------------------------------------------- #
def fig_trajectory_overlay(out_path: str, model_path: str) -> None:
    if not os.path.exists(model_path):
        print(f"[fig_trajectory_overlay] model missing, skipping")
        return
    model = PPO.load(model_path, device="cpu")
    patterns = list(PATTERNS.keys())
    cols = len(patterns)
    fig, axes = plt.subplots(1, cols, figsize=(3.2 * cols, 3.4))
    if cols == 1:
        axes = [axes]
    for i, name in enumerate(patterns):
        ax = axes[i]
        # Eval one episode per pattern with fixed target
        env = DrawingArmEnv(render_mode="direct", target_points=PATTERNS[name](), seed=42)
        obs, _ = env.reset()
        while True:
            a, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
        trail = env._trail
        # Target
        tgt = PATTERNS[name]()
        ax.scatter(tgt[:, 0], tgt[:, 1], s=8, color="#2ca02c", alpha=0.6, label="target")
        # Actual trail (pen-down segments only)
        pen_xy = np.array([(x, y) for (x, y, p) in trail if p], dtype=np.float32)
        ax.plot(pen_xy[:, 0], pen_xy[:, 1], "-", color="#d62728", linewidth=1.5, label="actual")
        # Canvas
        ax.add_patch(Rectangle((-CANVAS_HALF, -CANVAS_HALF), CANVAS_SIDE, CANVAS_SIDE,
                                fill=False, edgecolor="black", linewidth=1))
        ax.set_xlim(-CANVAS_HALF - 0.05, CANVAS_HALF + 0.05)
        ax.set_ylim(-CANVAS_HALF - 0.05, CANVAS_HALF + 0.05)
        ax.set_aspect("equal")
        ax.set_title(f"{name}  (comp {env.completion:.0%})", fontsize=9)
        ax.grid(alpha=0.3)
        if i == 0:
            ax.legend(loc="upper right", fontsize=7)
    fig.suptitle("Trajectory overlay: target (green) vs actual (red)", y=1.02, fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig_trajectory_overlay] → {out_path}")


# --------------------------------------------------------------------------- #
#  Figure 4: reward component pie
# --------------------------------------------------------------------------- #
def fig_reward_components(out_path: str) -> None:
    # v4 reward components (must match REWARD dict in src/envs/drawing_arm.py)
    labels = [
        "complete", "sweep", "sweep_big", "smooth", "energy",
        "out", "time", "bonus (one-shot)",
    ]
    weights = [10.0, 8.0, 15.0, 0.005, 0.0002, -1.0, -0.10, 200.0]
    colors = ["#2ca02c", "#1f77b4", "#9467bd", "#8c564b", "#e377c2",
              "#d62728", "#7f7f7f", "#ff7f0e"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    # Pie of |weight|
    axes[0].pie([abs(w) for w in weights], labels=labels, colors=colors,
                autopct="%1.1f%%", startangle=90)
    axes[0].set_title("Reward weight composition (|w|, v4)")

    # Bar of signed weights on symlog
    axes[1].barh(labels, weights, color=colors, alpha=0.85)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_xscale("symlog", linthresh=0.01)
    axes[1].set_xlabel("Weight (signed, symlog)")
    axes[1].set_title("Reward weights (v4, signed)")
    axes[1].grid(axis="x", alpha=0.3)
    fig.suptitle("Reward function decomposition (v4)", y=1.02, fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig_reward_components] → {out_path}")


# --------------------------------------------------------------------------- #
#  Figure 5: system architecture diagram (matplotlib boxes)
# --------------------------------------------------------------------------- #
def fig_system_architecture(out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.axis("off")
    boxes = [
        # (x, y, w, h, text, color)
        (0.04, 0.5, 0.18, 0.35, "PyBullet-style\n2D env\n(canvas + arm)", "#aec7e8"),
        (0.27, 0.7, 0.18, 0.18, "Actor π(a|s)\n[MLP 128-128]", "#ffbb78"),
        (0.27, 0.25, 0.18, 0.18, "Critic V(s)\n[MLP 128-128]", "#ffbb78"),
        (0.50, 0.5, 0.18, 0.35, "PPO update\n(GAE, clip)", "#98df8a"),
        (0.73, 0.5, 0.18, 0.35, "Trained\npolicy\n→ ONNX", "#d62728"),
    ]
    for x, y, w, h, text, color in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="black", linewidth=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10)
    # Arrows
    ax.annotate("", xy=(0.27, 0.78), xytext=(0.22, 0.78),
                arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.annotate("", xy=(0.27, 0.34), xytext=(0.22, 0.34),
                arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.annotate("", xy=(0.50, 0.68), xytext=(0.45, 0.78),
                arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.annotate("", xy=(0.50, 0.34), xytext=(0.45, 0.34),
                arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.annotate("", xy=(0.73, 0.68), xytext=(0.68, 0.65),
                arrowprops=dict(arrowstyle="->", lw=1.5, color="red"))
    ax.text(0.5, 0.05, "Observation s, reward r, done ⇄ Policy gradient update",
            ha="center", fontsize=10, style="italic", color="gray")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("System architecture: PPO on the drawing-arm task", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig_system_architecture] → {out_path}")


# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=str, default="results/metrics.json",
                        help="(legacy) single-protocol metrics JSON")
    parser.add_argument("--metrics_fixed", type=str, default="results/metrics_fixed.json")
    parser.add_argument("--metrics_perturbed", type=str, default="results/metrics_perturbed.json")
    parser.add_argument("--model", type=str, default="models/ppo_drawing_arm.zip")
    parser.add_argument("--episodes_log", type=str, default="logs/episodes.jsonl")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs("report/figs", exist_ok=True)

    # Training curve
    ep_log = load_episode_log(args.episodes_log)
    fig_training_curve(ep_log, os.path.join(OUT_DIR, "training_curve.png"))
    if os.path.exists(os.path.join(OUT_DIR, "training_curve.png")):
        import shutil
        shutil.copy(os.path.join(OUT_DIR, "training_curve.png"),
                    "report/figs/training_curve.png")

    # Per-pattern evaluation (fixed template)
    if os.path.exists(args.metrics_fixed):
        with open(args.metrics_fixed) as f:
            metrics_fixed = json.load(f)
        fig_per_pattern(metrics_fixed,
                        os.path.join(OUT_DIR, "per_pattern_eval.png"),
                        title_suffix=" (fixed template, 1 ep/pattern)")
        import shutil
        shutil.copy(os.path.join(OUT_DIR, "per_pattern_eval.png"),
                    "report/figs/per_pattern_eval.png")
    elif os.path.exists(args.metrics):
        # legacy: a single metrics file
        with open(args.metrics) as f:
            metrics = json.load(f)
        fig_per_pattern(metrics,
                        os.path.join(OUT_DIR, "per_pattern_eval.png"))
        import shutil
        shutil.copy(os.path.join(OUT_DIR, "per_pattern_eval.png"),
                    "report/figs/per_pattern_eval.png")

    # Per-pattern evaluation (perturbed)
    if os.path.exists(args.metrics_perturbed):
        with open(args.metrics_perturbed) as f:
            metrics_pert = json.load(f)
        fig_per_pattern(metrics_pert,
                        os.path.join(OUT_DIR, "per_pattern_eval_perturbed.png"),
                        title_suffix=" (perturbed, 20 ep/pattern, ±15% scale/rot, ±2cm trans)")
        import shutil
        shutil.copy(os.path.join(OUT_DIR, "per_pattern_eval_perturbed.png"),
                    "report/figs/per_pattern_eval_perturbed.png")

    # Robustness comparison (fixed vs perturbed)
    if os.path.exists(args.metrics_fixed) and os.path.exists(args.metrics_perturbed):
        with open(args.metrics_fixed) as f:
            mf = json.load(f)
        with open(args.metrics_perturbed) as f:
            mp = json.load(f)
        fig_robustness(mf, mp, os.path.join(OUT_DIR, "robustness.png"))
        import shutil
        shutil.copy(os.path.join(OUT_DIR, "robustness.png"),
                    "report/figs/robustness.png")

    # Trajectory overlay
    fig_trajectory_overlay(os.path.join(OUT_DIR, "trajectory_overlay.png"), args.model)
    import shutil
    shutil.copy(os.path.join(OUT_DIR, "trajectory_overlay.png"),
                "report/figs/trajectory_overlay.png")

    # Reward components (v4)
    fig_reward_components(os.path.join(OUT_DIR, "reward_components.png"))
    import shutil
    shutil.copy(os.path.join(OUT_DIR, "reward_components.png"),
                "report/figs/reward_components.png")

    # System architecture
    fig_system_architecture(os.path.join(OUT_DIR, "system_architecture.png"))
    import shutil
    shutil.copy(os.path.join(OUT_DIR, "system_architecture.png"),
                "report/figs/system_architecture.png")


if __name__ == "__main__":
    main()
