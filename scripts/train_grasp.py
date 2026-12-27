"""
train_grasp.py
What:  Trains the grasp policy with PPO. Needs the image with PyTorch.
Usage: PYTHONPATH=src python3 scripts/train_grasp.py            (add --resume to continue)
       PYTHONPATH=src python3 scripts/train_grasp.py --run trial --steps 2000 --envs 2
Core:  none
Shell: main
"""

import argparse
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).parents[1]
ENV_TARGET = "packing.rl.grasp_env:make_env"


def main() -> None:
    """
    Purpose:    One command from settings to a saved policy.
    Input:      Command line: --run, folder name below runs/. --steps and --envs replace the
                values of params.yaml. --device. --resume.
    Output:     runs/<run>/log.csv, latest.pt and best.pt.
    Complexity: O(steps) simulation steps.
    Hazards:    PyTorch is imported here and not at the top, because every environment process
                loads this file again and would otherwise load PyTorch too.
    """
    parser = argparse.ArgumentParser(description="Train the grasp policy.")
    parser.add_argument("--run", default="grasp")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--envs", type=int)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    import torch

    from packing.rl.config import load_ppo_params
    from packing.rl.ppo import train
    from packing.sim.executor import POLICY_TASK

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    params_path = str(ROOT / "params.yaml")
    params = load_ppo_params(params_path)
    if args.steps:
        params = replace(params, total_steps=args.steps)
    if args.envs:
        params = replace(params, num_envs=args.envs)
    print(f"training on {device} with {params.num_envs} environments")
    run_dir = ROOT / "runs" / args.run
    best = train(POLICY_TASK, ENV_TARGET, params_path, params, run_dir, device, args.resume)
    print(f"best policy: {best}" if best.exists() else "no best policy yet: too few episodes")


if __name__ == "__main__":
    main()
