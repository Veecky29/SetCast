#!/usr/bin/env python3
"""Ablation studies.

1. w/o Set Mixer: evaluated on the trained full-model checkpoints by bypassing the mixer at
   inference (mse_nomixer / mae_nomixer stored by train.py). For each seed the lookback H is the
   one selected by the validation MSE of the full model. Averaged over the available seeds.
2. w/o Haar: retrained with the Haar residual disabled.
3. MSE-only: retrained with the time-domain MSE loss only.
Variants 2 and 3 use seed 2026 on ETTh1, Electricity, Exchange and Weather by default, and each
variant selects its own lookback H in {96, 336, 512} by validation MSE.

Example:
  python run_ablation.py --data_root ./datasets
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from utils.common import HORIZONS, LOOKBACKS, parse_int_list, run_name  # noqa: E402

ABLATION_DATASETS = ["ETTh1", "Electricity", "Exchange", "Weather"]


def load(p: Path):
    return json.loads(p.read_text())["result"] if p.exists() else None


def pick(dirp: Path, prefix: str, ds: str, L: int, seed):
    cands = []
    for H in LOOKBACKS:
        r = load(dirp / f"{run_name(prefix, ds, H, L, seed)}.json")
        if r is not None:
            cands.append((r["best_val_mse"], H, r))
    if len(cands) < len(LOOKBACKS):
        return None
    return min(cands, key=lambda c: c[0])


def summarize_mixer(main_dir: Path, datasets, horizons, seeds, out_dir: Path):
    rows = []
    for ds in datasets:
        for L in horizons:
            full, nomix = [], []
            for seed in seeds:
                sel = pick(main_dir, "setcast", ds, L, seed)
                if sel is None:
                    continue
                full.append((sel[2]["mse"], sel[2]["mae"]))
                nomix.append((sel[2]["mse_nomixer"], sel[2]["mae_nomixer"]))
            if not full:
                continue
            f, n = np.array(full).mean(0), np.array(nomix).mean(0)
            rows.append({"dataset": ds, "pred_len": L, "n_seeds": len(full),
                         "mse_wo_mixer": n[0], "mae_wo_mixer": n[1],
                         "mse_full": f[0], "mae_full": f[1],
                         "mse_reduction_pct": 100.0 * (n[0] - f[0]) / n[0]})
    if rows:
        with (out_dir / "ablation_mixer.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("\n[w/o Set Mixer] dataset      L    w/o mixer MSE   full MSE   reduction")
        for r in rows:
            print(f"                {r['dataset']:<12} {r['pred_len']:<4} {r['mse_wo_mixer']:.4f}"
                  f"          {r['mse_full']:.4f}     {r['mse_reduction_pct']:+.2f}%")
    return rows


def summarize_retrain(main_dir: Path, abl_dirs: dict, datasets, horizons, seed: int, out_dir: Path):
    rows = []
    for ds in datasets:
        for L in horizons:
            base = pick(main_dir, "setcast", ds, L, seed)
            if base is None:
                continue
            row = {"dataset": ds, "pred_len": L, "seed": seed,
                   "full_H": base[1], "full_mse": base[2]["mse"], "full_mae": base[2]["mae"]}
            for abl, d in abl_dirs.items():
                sel = pick(d, abl, ds, L, seed)
                if sel is None:
                    row.update({f"{abl}_H": "", f"{abl}_mse": "", f"{abl}_mae": "", f"{abl}_dmse_pct": ""})
                    continue
                row.update({f"{abl}_H": sel[1], f"{abl}_mse": sel[2]["mse"], f"{abl}_mae": sel[2]["mae"],
                            f"{abl}_dmse_pct": 100.0 * (sel[2]["mse"] - base[2]["mse"]) / base[2]["mse"]})
            rows.append(row)
    if rows:
        with (out_dir / "ablation_retrain.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("\n[w/o Haar, MSE-only] written", out_dir / "ablation_retrain.csv")
        for r in rows:
            parts = [f"{r['dataset']:<12} {r['pred_len']:<4} full {r['full_mse']:.4f}"]
            for abl in abl_dirs:
                if r[f"{abl}_mse"] != "":
                    parts.append(f"{abl} {r[f'{abl}_mse']:.4f} ({r[f'{abl}_dmse_pct']:+.2f}%)")
            print("   " + "  ".join(parts))
    return rows


def main():
    p = argparse.ArgumentParser(description="SetCast ablations")
    p.add_argument("--data_root", default=os.environ.get("SETCAST_DATA_ROOT", str(ROOT / "datasets")))
    p.add_argument("--main_dir", default=str(ROOT / "results" / "main"))
    p.add_argument("--out_dir", default=str(ROOT / "results" / "ablation"))
    p.add_argument("--datasets", default=",".join(ABLATION_DATASETS))
    p.add_argument("--mixer_datasets", default="ETTh1,ETTh2,ETTm1,ETTm2,Electricity,Exchange,Weather")
    p.add_argument("--pred_lens", default=",".join(map(str, HORIZONS)))
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--mixer_seeds", default="2026,2027,2028")
    p.add_argument("--variants", default="nohaar,mseonly")
    p.add_argument("--summarize_only", action="store_true")
    p.add_argument("--require_cuda", action="store_true")
    a = p.parse_args()
    datasets = [d for d in a.datasets.split(",") if d]
    horizons = parse_int_list(a.pred_lens)
    variants = [v for v in a.variants.split(",") if v]
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    abl_dirs = {v: out_dir / v for v in variants}
    if not a.summarize_only:
        for abl in variants:
            abl_dirs[abl].mkdir(parents=True, exist_ok=True)
            for L in horizons:
                for ds in datasets:
                    for H in LOOKBACKS:
                        name = run_name(abl, ds, H, L, a.seed)
                        if (abl_dirs[abl] / f"{name}.json").exists():
                            print("SKIP", name, flush=True)
                            continue
                        cmd = [sys.executable, str(ROOT / "train.py"), "--data_root", a.data_root,
                               "--dataset", ds, "--seq_len", str(H), "--pred_len", str(L),
                               "--seed", str(a.seed), "--out_dir", str(abl_dirs[abl]),
                               "--exp_name", name, "--ablation", abl]
                        if a.require_cuda:
                            cmd.append("--require_cuda")
                        print("START", name, flush=True)
                        rc = subprocess.call(cmd)
                        print(f"DONE {name} rc={rc}", flush=True)
    main_dir = Path(a.main_dir)
    summarize_mixer(main_dir, [d for d in a.mixer_datasets.split(",") if d], horizons,
                    parse_int_list(a.mixer_seeds), out_dir)
    summarize_retrain(main_dir, abl_dirs, datasets, horizons, a.seed, out_dir)


if __name__ == "__main__":
    main()
