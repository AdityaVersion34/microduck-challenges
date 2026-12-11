"""Turn a checkpoint into the start of a new training: `python warm_start.py <model.pt> <out.pt> [--std 0.5]`.

Keeps the networks and observation normalizers; resets the action SDs, the optimizer's
momentum, the iteration and the curricula's step counter, all of which a plain
`--agent.resume` would carry over.
"""

import argparse
from pathlib import Path

import torch

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--std", type=float, default=0.5)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists")

    ckpt = torch.load(args.source, map_location="cpu", weights_only=False)
    ckpt["actor_state_dict"]["distribution.std_param"].fill_(args.std)
    ckpt["optimizer_state_dict"]["state"] = {}
    ckpt["iter"] = 0
    ckpt["infos"]["env_state"]["common_step_counter"] = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.out)
    print(f"{args.out}: {args.source} with action SD {args.std}")
