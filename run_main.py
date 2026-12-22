#!/usr/bin/env python3
"""Main benchmark: grid over datasets, horizons, lookbacks and seeds, then lookback selection.

For every dataset, horizon L and seed, SetCast is trained with each lookback H in {96, 336, 512}.
The lookback with the lowest validation MSE is selected, and the test MSE and MAE of that run are
reported. Results are written to <out_dir>/main_selected.csv and <out_dir>/main_selected.json.

Examples:
  python run_main.py --data_root ./datasets
  python run_main.py --data_root ./datasets --datasets ETTh1 --seeds 2026 --summarize_only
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

from data.dataset import DATASETS  # noqa: E402
from utils.common import HORIZONS, LOOKBACKS, SEEDS, parse_int_list, run_name, write_json  # noqa: E402


def summarize(out_dir: Path, datasets, horizons, lookbacks, seeds):
    rows = []
    for ds in datasets:
        for L in horizons:
            per_seed = []
            for seed in seeds:
                cands = []
                for H in lookbacks:
                    p = out_dir / f"{run_name('setcast', ds, H, L, seed)}.json"
                    if p.exists():
                        j = json.loads(p.read_text())
                        cands.append((j["result"]["best_val_mse"], H, j["result"]))
                if len(cands) < len(lookbacks):
                    continue
                _, H, res = min(cands, key=lambda c: c[0])
                per_seed.append({"seed": seed, "H": H, "val_mse": _, "mse": res["mse"], "mae": res["mae"],
                                 "mse_nomixer": res["mse_nomixer"], "mae_nomixer": res["mae_nomixer"]})
            if not per_seed:
                continue
            mse = np.array([r["mse"] for r in per_seed])
            mae = np.array([r["mae"] for r in per_seed])
            ddof = 1 if len(per_seed) > 1 else 0
            rows.append({
                "dataset": ds, "pred_len": L, "n_seeds": len(per_seed),
                "selected_H": "/".join(str(r["H"]) for r in per_seed),
                "mse_mean": float(mse.mean()), "mse_sd": float(mse.std(ddof=ddof)),
                "mae_mean": float(mae.mean()), "mae_sd": float(mae.std(ddof=ddof)),
                "per_seed": per_seed,
            })
    if rows:
        with (out_dir / "main_selected.csv").open("w", newline="") as f:
            keys = [k for k in rows[0] if k != "per_seed"]
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: r[k] for k in keys})
        write_json(out_dir / "main_selected.json", {"rows": rows})
        print("dataset      L    seeds  H          MSE (mean+-sd)      MAE (mean+-sd)")
        for r in rows:
            print(f"{r['dataset']:<12} {r['pred_len']:<4} {r['n_seeds']:<6} {r['selected_H']:<10} "
                  f"{r['mse_mean']:.4f}+-{r['mse_sd']:.4f}      {r['mae_mean']:.4f}+-{r['mae_sd']:.4f}")
        avg_mse = float(np.mean([r["mse_mean"] for r in rows]))
        avg_mae = float(np.mean([r["mae_mean"] for r in rows]))
        print(f"Average over {len(rows)} dataset-horizon settings: MSE {avg_mse:.4f}, MAE {avg_mae:.4f}")
    else:
        print("No complete (dataset, L, seed) groups found yet.")
    return rows


def main():
    p = argparse.ArgumentParser(description="SetCast main benchmark")
    p.add_argument("--data_root", default=os.environ.get("SETCAST_DATA_ROOT", str(ROOT / "datasets")))
    p.add_argument("--out_dir", default=str(ROOT / "results" / "main"))
    p.add_argument("--datasets", default=",".join(DATASETS))
    p.add_argument("--pred_lens", default=",".join(map(str, HORIZONS)))
    p.add_argument("--lookbacks", default=",".join(map(str, LOOKBACKS)))
    p.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    p.add_argument("--summarize_only", action="store_true")
    p.add_argument("--require_cuda", action="store_true")
    a = p.parse_args()
    datasets = [d for d in a.datasets.split(",") if d]
    horizons, lookbacks, seeds = parse_int_list(a.pred_lens), parse_int_list(a.lookbacks), parse_int_list(a.seeds)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not a.summarize_only:
        for seed in seeds:
            for L in horizons:
                for ds in datasets:
                    for H in lookbacks:
                        name = run_name("setcast", ds, H, L, seed)
                        if (out_dir / f"{name}.json").exists():
                            print(f"SKIP {name}", flush=True)
                            continue
                        cmd = [sys.executable, str(ROOT / "train.py"), "--data_root", a.data_root,
                               "--dataset", ds, "--seq_len", str(H), "--pred_len", str(L),
                               "--seed", str(seed), "--out_dir", str(out_dir), "--exp_name", name]
                        if a.require_cuda:
                            cmd.append("--require_cuda")
                        print("START", name, flush=True)
                        rc = subprocess.call(cmd)
                        print(f"DONE {name} rc={rc}", flush=True)
    summarize(out_dir, datasets, horizons, lookbacks, seeds)


if __name__ == "__main__":
    main()
