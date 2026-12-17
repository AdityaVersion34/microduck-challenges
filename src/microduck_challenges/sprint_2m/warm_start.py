"""Prepare a checkpoint for a new run: `python warm_start.py <model.pt> <out.pt> [--std 0.5 | --keep-std]`.

Keeps the networks and observation normalizers; resets optimizer momentum, iteration
and the curricula's step counter. Action SDs are reset unless --keep-std is passed.
"""

import argparse
from pathlib import Path

import torch

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    std = parser.add_mutually_exclusive_group()
    std.add_argument("--std", type=float, default=0.5)
    std.add_argument("--keep-std", action="store_true", help="Preserve the checkpoint's per-action SDs.")
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists")

    ckpt = torch.load(args.source, map_location="cpu", weights_only=False)
    if not args.keep_std:
        ckpt["actor_state_dict"]["distribution.std_param"].fill_(args.std)
    ckpt["optimizer_state_dict"]["state"] = {}
    ckpt["iter"] = 0
    ckpt["infos"]["env_state"]["common_step_counter"] = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.out)
    sd_description = "checkpoint action SDs" if args.keep_std else f"action SD {args.std}"
    print(f"{args.out}: {args.source} with {sd_description}")
