#!/usr/bin/env python3
"""Retrained attribution controls for the gated set mixer (seed 2026).

Both controls keep the SetCast encoder, spectral head, loss, optimizer and training schedule,
and are retrained from scratch:
  NoMixer-CI (--mixer_type nomixer_ci): the mixer is removed, so every channel is processed
                                       independently during training and inference.
  Self-only  (--mixer_type self_only) : the same gated residual as SetCast, but its input is
                                       [h_i, h_i, 0], so the gate and the residual see only the
                                       channel itself and no cross-sensor set statistics.
By default both controls are trained on ETTh1, Electricity, Exchange and Weather for every
horizon L and every lookback H in {96, 336, 512}. Each control selects its own lookback by
validation MSE and is compared with the full SetCast run of the same seed (results/main), which
selects its own lookback. The inference-time bypass of the mixer on the full-model checkpoints
(mse_nomixer) is listed as well.

Example:
  python run_controls.py --data_root ./datasets
  python run_controls.py --summarize_only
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

CONTROL_DATASETS = ["ETTh1", "Electricity", "Exchange", "Weather"]
CONTROLS = ["nomixer_ci", "self_only"]
LABELS = {"nomixer_ci": "NoMixer-CI", "self_only": "Self-only"}


def load(p: Path):
    return json.loads(p.read_text())["result"] if p.exists() else None


def pick(dirp: Path, prefix: str, ds: str, L: int, seed):
    """Lookback selected by validation MSE; None unless every lookback candidate exists."""
    cands = []
    for H in LOOKBACKS:
        r = load(dirp / f"{run_name(prefix, ds, H, L, seed)}.json")
        if r is not None:
            cands.append((r["best_val_mse"], H, r))
    if len(cands) < len(LOOKBACKS):
        return None
    return min(cands, key=lambda c: c[0])


def summarize(main_dir: Path, ctl_dirs: dict, datasets, horizons, seed: int, out_dir: Path):
    rows = []
    for ds in datasets:
        for L in horizons:
            base = pick(main_dir, "setcast", ds, L, seed)
            if base is None:
                continue
            b = base[2]
            row = {"dataset": ds, "pred_len": L, "seed": seed,
                   "full_H": base[1], "full_mse": b["mse"], "full_mae": b["mae"],
                   "bypass_mse": b["mse_nomixer"], "bypass_mae": b["mae_nomixer"]}
            for ctl, d in ctl_dirs.items():
                sel = pick(d, ctl, ds, L, seed)
                if sel is None:
                    row.update({f"{ctl}_H": "", f"{ctl}_mse": "", f"{ctl}_mae": "",
                                f"{ctl}_dmse_pct": "", f"{ctl}_dmae_pct": ""})
                    continue
                r = sel[2]
                row.update({f"{ctl}_H": sel[1], f"{ctl}_mse": r["mse"], f"{ctl}_mae": r["mae"],
                            f"{ctl}_dmse_pct": 100.0 * (r["mse"] - b["mse"]) / b["mse"],
                            f"{ctl}_dmae_pct": 100.0 * (r["mae"] - b["mae"]) / b["mae"]})
            rows.append(row)
    if not rows:
        print("No complete SetCast results found in", main_dir)
        return rows
    with (out_dir / "controls.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\ndataset      L    SetCast   bypass    " + "  ".join(f"{LABELS[c]:<20}" for c in ctl_dirs))
    for r in rows:
        parts = [f"{r['dataset']:<12} {r['pred_len']:<4} {r['full_mse']:.4f}    {r['bypass_mse']:.4f}   "]
        for ctl in ctl_dirs:
            if r[f"{ctl}_mse"] != "":
                parts.append(f"{r[f'{ctl}_mse']:.4f} (H{r[f'{ctl}_H']}, {r[f'{ctl}_dmse_pct']:+.2f}%)")
            else:
                parts.append("-")
        print("  ".join(parts))
    for ds in datasets:
        sub = [r for r in rows if r["dataset"] == ds]
        if not sub:
            continue
        full = float(np.mean([r["full_mse"] for r in sub]))
        msg = f"{ds:<12} average over {len(sub)} horizons: SetCast {full:.4f}"
        for ctl in ctl_dirs:
            vals = [r[f"{ctl}_mse"] for r in sub if r[f"{ctl}_mse"] != ""]
            if len(vals) == len(sub):
                m = float(np.mean(vals))
                msg += f", {LABELS[ctl]} {m:.4f} ({100.0 * (m - full) / full:+.2f}%)"
        print(msg)
    print("written", out_dir / "controls.csv")
    return rows


def main():
    p = argparse.ArgumentParser(description="SetCast retrained attribution controls")
    p.add_argument("--data_root", default=os.environ.get("SETCAST_DATA_ROOT", str(ROOT / "datasets")))
    p.add_argument("--main_dir", default=str(ROOT / "results" / "main"))
    p.add_argument("--out_dir", default=str(ROOT / "results" / "controls"))
    p.add_argument("--datasets", default=",".join(CONTROL_DATASETS))
    p.add_argument("--pred_lens", default=",".join(map(str, HORIZONS)))
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--controls", default=",".join(CONTROLS))
    p.add_argument("--summarize_only", action="store_true")
    p.add_argument("--require_cuda", action="store_true")
    a = p.parse_args()
    datasets = [d for d in a.datasets.split(",") if d]
    horizons = parse_int_list(a.pred_lens)
    controls = [c for c in a.controls.split(",") if c]
    for c in controls:
        if c not in CONTROLS:
            raise SystemExit(f"unknown control {c!r}, choose from {CONTROLS}")
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ctl_dirs = {c: out_dir / c for c in controls}
    if not a.summarize_only:
        for ctl in controls:
            ctl_dirs[ctl].mkdir(parents=True, exist_ok=True)
            for L in horizons:
                for ds in datasets:
                    for H in LOOKBACKS:
                        name = run_name(ctl, ds, H, L, a.seed)
                        if (ctl_dirs[ctl] / f"{name}.json").exists():
                            print("SKIP", name, flush=True)
                            continue
                        cmd = [sys.executable, str(ROOT / "train.py"), "--data_root", a.data_root,
                               "--dataset", ds, "--seq_len", str(H), "--pred_len", str(L),
                               "--seed", str(a.seed), "--out_dir", str(ctl_dirs[ctl]),
                               "--exp_name", name, "--mixer_type", ctl]
                        if a.require_cuda:
                            cmd.append("--require_cuda")
                        print("START", name, flush=True)
                        rc = subprocess.call(cmd)
                        print(f"DONE {name} rc={rc}", flush=True)
    summarize(Path(a.main_dir), ctl_dirs, datasets, horizons, a.seed, out_dir)


if __name__ == "__main__":
    main()
