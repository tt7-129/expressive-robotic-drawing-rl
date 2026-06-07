# Expressive Robotic Drawing — PPO Reinforcement Learning

> **Course project — Applied Machine Learning 25/26**
> *Reinforcement Learning and Imitation Learning for Creative Expression in Robotic Manipulation*

This repository implements **Option A: Reinforcement Learning** for the
project brief. A simulated 3-link planar robotic arm learns, via
**PPO**, to draw a variety of target patterns (circle, five-pointed
star, lemniscate $\infty$, sine wave, first three strokes of a
Chinese character) on a virtual canvas. The reward function explicitly
combines *task completion* (geometric coverage of the target) and
*expressive quality* (smoothness, energy efficiency, sweep bonuses for
long strokes).

The trained policy is exported to **ONNX** (per brief §2.2) and a
~1-minute demo video is produced (per brief §2.3).

## Why a custom NumPy simulator instead of Unity / Unreal Engine?

The brief permits either engine. We chose a **self-contained NumPy 2D
kinematic simulator** because:

- **Compute footprint**: pip-installs in seconds; runs on CPU on a Mac M-series
  laptop. Unity ML-Agents and Unreal both demand multi-GB installs and a
  GPU-friendly rig.
- **Reproducibility**: no editor, no asset pipeline, no per-project recompile.
  `numpy` is bit-exact across platforms.
- **Task-fit**: the task is intrinsically 2D, so 3D physics is wasted compute.
- **ONNX export**: the policy is a pure PyTorch MLP; we export it directly
  with `torch.onnx.export`.
- **Simplicity**: the env, training, evaluation, ONNX export and rendering
  all live in plain Python files of a few hundred lines each.

A critical reflection on this trade-off is provided in `report/main.tex`
§6 (Reflection). The choice *does* give up real-physics fidelity (no
contact friction, no joint compliance) — flagged in the report's
limitations.

## Reward function (v4)

| Component       | Weight  | Description                                          |
|-----------------|---------|------------------------------------------------------|
| `complete`      | 10.0    | Per newly-covered target point (per step)             |
| `sweep`         | 8.0     | Bonus for covering ≥ 3 new points in one step         |
| `sweep_big`     | 15.0    | Bonus for covering ≥ 5 new points in one step         |
| `smooth`        | 0.005   | -‖Δaction‖²  (jerk proxy)                             |
| `energy`        | 0.0002  | -‖dq‖²                                                |
| `out`           | -1.0    | Penalty when EE exceeds canvas                       |
| `time`          | -0.10   | Per-step time penalty (encourages completion)         |
| `bonus`         | 200.0   | One-shot on success (coverage ≥ 0.9)                 |

The static "path-proximity" reward used in v1/v2 was removed in v4
because it caused reward hacking (the agent learned to hover near a
cluster of target points and oscillate, without sweeping further).

## Repository layout

```
src/
├── envs/                  # NumPy drawing-arm Gym environment
├── training/              # PPO training entry point + callbacks
├── evaluation/            # Metrics, ONNX export, plot generation
└── utils/                 # Video recording + seeding helpers
models/                    # Trained policy (.zip, .onnx)
results/                   # Metrics JSON, training curves, trajectory plots
demo/                      # ~1-minute demo video (mp4 + gif + frames)
report/                    # ACM-format LaTeX report (main.tex, figs/, *.pdf)
Dockerfile, docker-compose.yml
```

## Quick start (local, macOS / Linux)

```bash
# 1. Python 3.9+ venv
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Sanity check the env
python -c "from src.envs.drawing_arm import DrawingArmEnv; e=DrawingArmEnv(render_mode='direct'); o,_=e.reset(); print('obs', o.shape, 'act', e.action_space)"

# 3. Train (~13 min on M-series CPU for 800k timesteps)
python -m src.training.train_ppo --total_timesteps 800000 --seed 0

# 4. Evaluate + ONNX export
python -m src.evaluation.evaluate --n_episodes 50 --out results/metrics.json
python -m src.evaluation.export_onnx

# 5. Generate plots + demo video
python -m src.evaluation.visualize
python -m src.utils.video

# 6. Compile the LaTeX report (needs Docker or a local TeX Live with xelatex)
bash scripts/compile_latex.sh
```

## Quick start (Docker)

```bash
docker compose build
docker compose run trainer   # one-shot training
docker compose run demo      # eval + ONNX + video
docker compose up tensorboard
docker compose run report    # compile report.pdf
# open http://localhost:6006 for TensorBoard
```

## Deliverables (per brief §2)

| Brief ref.  | Deliverable             | Path                          |
|-------------|-------------------------|-------------------------------|
| §2.1        | ACM-format report (PDF) | `report/report.pdf`           |
| §2.1(c)     | GitHub repository       | this repo                     |
| §2.1(c)     | Docker image            | `Dockerfile`                  |
| §2.2        | ONNX trained model      | `models/ppo_drawing_arm.onnx` |
| §2.3        | 1-minute demo video     | `demo/demo_video.mp4`         |
| §2.4        | AI-tool statement       | `report/main.tex` (last §)    |

## Results summary (381k training steps, 90% success threshold)

- Fixed-template mean target coverage: **72.5%**
- Fixed-template success rate: **20%** (circle only)
- Perturbed mean target coverage: **68.6%**
- Perturbed success rate: **6%**
- Mean perturbed Hausdorff distance to target: **2.92 cm**

See `results/metrics.json` for the full breakdown and
`report/main.tex` for the full discussion.

## License

MIT — see `LICENSE`.
