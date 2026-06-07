"""Custom SB3 callbacks for logging completion, success, and best-model saving."""
from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class DrawingArmLogger(BaseCallback):
    """Logs per-episode completion, success, and saves best policy.

    Compatible with SB3's ``Callback`` API. Reads the custom ``info`` dict
    emitted by :class:`src.envs.drawing_arm.DrawingArmEnv`.
    """

    def __init__(
        self,
        log_path: str,
        save_path: str,
        eval_every: int = 5000,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose)
        self.log_path = log_path
        self.save_path = save_path
        self.eval_every = eval_every
        self.episode_rewards: list = []
        self.episode_completions: list = []
        self.episode_successes: list = []
        self.best_mean_completion: float = -1.0
        os.makedirs(self.log_path, exist_ok=True)
        os.makedirs(self.save_path, exist_ok=True)
        self._jsonl = open(os.path.join(self.log_path, "episodes.jsonl"), "a", encoding="utf-8")
        self._log_path_jsonl = self._jsonl.name

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            ep = info.get("episode")
            if ep is None:
                continue
            # SB3 Monitor adds 'episode' key with {'r', 'l', 't'} at episode end.
            self.episode_rewards.append(float(ep["r"]))
            comp = float(info.get("completion", 0.0))
            self.episode_completions.append(comp)
            self.episode_successes.append(bool(info.get("success", False)))
            rec = {
                "timesteps": int(self.num_timesteps),
                "reward": float(ep["r"]),
                "length": int(ep["l"]),
                "completion": comp,
                "success": bool(info.get("success", False)),
                "target": info.get("target", "?"),
            }
            self._jsonl.write(json.dumps(rec) + "\n")
            self._jsonl.flush()

        if self.n_calls % self.eval_every == 0 and self.episode_completions:
            window = min(20, len(self.episode_completions))
            mean_comp = float(np.mean(self.episode_completions[-window:]))
            mean_succ = float(np.mean(self.episode_successes[-window:]))
            mean_rew = float(np.mean(self.episode_rewards[-window:]))
            if self.verbose:
                print(
                    f"[step {self.num_timesteps:>7}] "
                    f"rew={mean_rew:+.2f} comp={mean_comp:.3f} succ={mean_succ:.2f} "
                    f"(window={window})"
                )
            if mean_comp > self.best_mean_completion:
                self.best_mean_completion = mean_comp
                best = os.path.join(self.save_path, "best_model.zip")
                self.model.save(best)
                if self.verbose:
                    print(f"  ↳ saved new best policy (mean comp {mean_comp:.3f}) → {best}")
        return True

    def _on_training_end(self) -> None:
        self._jsonl.close()
        # Persist a tiny summary
        summary = {
            "total_episodes": len(self.episode_rewards),
            "best_mean_completion": self.best_mean_completion,
        }
        with open(os.path.join(self.log_path, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
