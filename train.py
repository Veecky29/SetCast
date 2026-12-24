#!/usr/bin/env python3
"""Train and test SetCast for one (dataset, lookback H, horizon L, seed) configuration.

Example:
  python train.py --data_root ./datasets --dataset ETTh1 --seq_len 96 --pred_len 96 --seed 2026

The w/o Set Mixer test errors (mse_nomixer, mae_nomixer) are computed on the same trained
weights by bypassing the gated set mixer at inference.

Control variants are selected with --mixer_type {nomixer_ci, self_only, star}.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data.dataset import DATASETS  # noqa: E402
from utils.common import fit_and_test, parse_channel_ids  # noqa: E402


def add_common_args(p: argparse.ArgumentParser):
    p.add_argument("--data_root", type=str, default=os.environ.get("SETCAST_DATA_ROOT", str(ROOT / "datasets")),
                   help="Folder containing ETT-small/, electricity/, exchange_rate/, weather/")
    p.add_argument("--dataset", type=str, default="ETTh1", choices=DATASETS)
    p.add_argument("--seq_len", type=int, default=96, help="Lookback length H")
    p.add_argument("--pred_len", type=int, default=96, help="Prediction length L")
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--k_in", type=int, default=512)
    p.add_argument("--k_out", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--learning_rate", type=float, default=1e-3)
    p.add_argument("--train_epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "main"))
    p.add_argument("--exp_name", type=str, default="")
    p.add_argument("--cpu", action="store_true", help="Force CPU")
    p.add_argument("--require_cuda", action="store_true")
    p.add_argument("--channel_ids", type=str, default="",
                   help="Comma-separated channel indices to train and evaluate on a sensor subset")
    p.add_argument("--save_predictions", action="store_true", help="Also save test predictions as .npz")
    p.add_argument("--ablation", default="none", choices=["none", "nohaar", "mseonly"],
                   help="none: full SetCast, nohaar: disable the Haar residual, mseonly: MSE loss only")
    p.add_argument("--mixer_type", default="setcast", choices=["setcast", "nomixer_ci", "self_only", "star"],
                   help="setcast: gated set mixer (default), nomixer_ci: retrained channel-independent "
                        "NoMixer-CI, self_only: Self-only gated residual without set statistics, "
                        "star: STAR aggregate-redistribute mixer")
    return p


def main():
    args = add_common_args(argparse.ArgumentParser(description="Train SetCast")).parse_args()
    if args.require_cuda and not torch.cuda.is_available():
        raise SystemExit("CUDA required (--require_cuda) but torch.cuda.is_available() is False")
    if not Path(args.data_root).exists():
        raise SystemExit(f"data_root not found: {args.data_root}")
    prefix = "setcast" if args.ablation == "none" else args.ablation
    if args.mixer_type != "setcast" and args.ablation == "none":
        prefix = args.mixer_type
    fit_and_test(args, prefix=prefix, ablation=args.ablation, channel_ids=parse_channel_ids(args.channel_ids),
                 exp_name=args.exp_name, save_predictions=args.save_predictions, mixer_type=args.mixer_type)


if __name__ == "__main__":
    main()
