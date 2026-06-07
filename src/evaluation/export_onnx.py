"""Export the trained PPO policy to ONNX and verify numerical consistency.

Per brief §2.2, the deliverable is the ONNX model only. We also re-load the
ONNX file with onnxruntime and compare its output to the SB3 PyTorch model
to guarantee the export is faithful.
"""
from __future__ import annotations

import argparse
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import onnx
import onnxruntime as ort
import torch
from stable_baselines3 import PPO

from src.envs.drawing_arm import DrawingArmEnv


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="models/ppo_drawing_arm.zip")
    p.add_argument("--out", type=str, default="models/ppo_drawing_arm.onnx")
    p.add_argument("--verify", action="store_true", default=True)
    return p.parse_args()


def export(model_path: str, out_path: str) -> None:
    model = PPO.load(model_path, device="cpu")
    policy = model.policy.to("cpu")
    policy.eval()

    class _Wrapper(torch.nn.Module):
        def __init__(self, p):
            super().__init__()
            self.features_extractor = p.features_extractor
            self.mlp_extractor = p.mlp_extractor
            self.action_net = p.action_net

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            features = self.features_extractor(x)
            latent_v, latent_pi = self.mlp_extractor(features)
            return self.action_net(latent_pi)

    wrapped = _Wrapper(policy)

    obs = torch.zeros(1, DrawingArmEnv.OBS_DIM, dtype=torch.float32)
    # Some SB3 versions require a dummy forward pass to materialize lazy modules
    with torch.no_grad():
        _ = wrapped(obs)

    torch.onnx.export(
        wrapped,
        obs,
        out_path,
        input_names=["observation"],
        output_names=["action_mean"],
        dynamic_axes={"observation": {0: "batch"}, "action_mean": {0: "batch"}},
        opset_version=13,
        do_constant_folding=True,
    )
    print(f"Exported ONNX model → {out_path}")

    # Quick ONNX load
    onnx_model = onnx.load(out_path)
    onnx.checker.check_model(onnx_model)
    print(f"ONNX model is valid: {out_path}")


def verify(model_path: str, onnx_path: str) -> None:
    """Run a few random observations through both PyTorch and ONNX, compare."""
    model = PPO.load(model_path, device="cpu")
    policy = model.policy.to("cpu")
    policy.eval()

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    # Make 8 fresh observations from the env
    env = DrawingArmEnv(render_mode="direct", seed=123)
    diffs: list = []
    for _ in range(8):
        obs, _ = env.reset()
        x_pt = torch.from_numpy(obs[None, :].astype(np.float32))
        with torch.no_grad():
            features = policy.features_extractor(x_pt)
            _, latent_pi = policy.mlp_extractor(features)
            y_pt = policy.action_net(latent_pi).cpu().numpy()[0]
        y_ox = sess.run(None, {inp_name: obs[None, :].astype(np.float32)})[0][0]
        diffs.append(float(np.max(np.abs(y_pt - y_ox))))
    print(f"ONNX vs PyTorch max abs diff: {max(diffs):.3e}  (samples: {diffs})")
    assert max(diffs) < 1e-4, f"ONNX export mismatch: {diffs}"


def main() -> None:
    args = parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    export(args.model, args.out)
    if args.verify:
        verify(args.model, args.out)


if __name__ == "__main__":
    main()
