#!/usr/bin/env python3
"""Variable sensor-set evaluation without retraining (Weather and Electricity, seed 2026).

For each dataset, 20% of the sensors are held out before training:
  make_channel_split(C, holdout_frac=0.2, seed=2026) -> seen S, unseen U
  Weather: |S| = 17, |U| = 4. Electricity: |S| = 257, |U| = 64.
Two kinds of checkpoints are used, each with lookback H in {96, 336, 512} selected by its own
validation MSE:
  full model   : trained on all C sensors (results/main, seed 2026)
  subset model : trained on the seen sensors S only (results/sensor_subset)
Scenarios (all at inference, no retraining):
  zero-shot unseen sensor addition : subset model on S, on S + U, unseen sensors inside S + U vs alone
  channel permutation              : full model on a reordered channel axis, max abs difference
  random sensor dropout            : full model with 10%, 25%, 50% of sensors removed (3 draws),
                                     scored on the surviving sensors, also with the mixer bypassed
  sensor replacement               : subset model with 10% or 25% of seen sensors swapped for unseen
                                     sensors (3 draws), scored on the remaining seen sensors
  single-sensor operation          : full model run on each sensor alone, scored per sensor
All metrics are on the standardized scale (train-only per-variable standard scaler), test split.

Example:
  python run_sensor_sets.py --data_root ./datasets
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data.dataset import build_loaders, get_enc_in, make_channel_split  # noqa: E402
from utils.common import HORIZONS, LOOKBACKS, load_checkpoint, run_name, select_device, write_json  # noqa: E402

SEED = 2026


def selected_H(dirp: Path, prefix: str, ds: str, L: int, seed):
    best = None
    for H in LOOKBACKS:
        p = dirp / f"{run_name(prefix, ds, H, L, seed)}.json"
        if not p.exists():
            continue
        v = json.loads(p.read_text())["result"]["best_val_mse"]
        if best is None or v < best[1]:
            best = (H, v)
    if best is None:
        raise FileNotFoundError(f"no checkpoints for {prefix} {ds} L={L} in {dirp}")
    return best[0]


_cache = {}


def test_array(root, ds, H, L, ids):
    key = (ds, H, L, tuple(ids))
    if key not in _cache:
        _, _, ts, _, _, _ = build_loaders(root, ds, seq_len=H, pred_len=L, batch_size=32, channel_ids=list(ids))
        _cache.clear()
        _cache[key] = (ts.data_x, ts.data_y)
    return _cache[key]


class Pred:
    """One (model, input sensor set, bypass) test prediction, scored batch by batch."""

    def __init__(self, model, root, ds, H, L, input_ids, device, bypass=False, bs=32):
        self.model, self.root, self.ds, self.H, self.L = model, root, ds, H, L
        self.ids = list(input_ids)
        self.device, self.bypass, self.bs = device, bypass, bs
        self.dx, self.dy = test_array(root, ds, H, L, self.ids)
        self.N = len(self.dx) - H - L + 1

    def batches(self):
        for st in range(0, self.N, self.bs):
            idx = range(st, min(self.N, st + self.bs))
            bx = torch.from_numpy(np.stack([self.dx[i:i + self.H] for i in idx])).to(self.device)
            p = self.model(bx, bypass_mixer=self.bypass).float().cpu().numpy()
            t = np.stack([self.dy[i + self.H:i + self.H + self.L] for i in idx])
            yield p, t


@torch.no_grad()
def score(pred: Pred, cols=None):
    se = ae = 0.0
    n = 0
    sel = None if cols is None else np.asarray(cols)
    for p, t in pred.batches():
        if sel is not None:
            p = p[:, :, sel]
            t = t[:, :, sel]
        d = p - t
        se += float(np.sum(d ** 2))
        ae += float(np.sum(np.abs(d)))
        n += d.size
    return {"mse": se / n, "mae": ae / n}


@torch.no_grad()
def max_abs_diff_reordered(pp: Pred, pf: Pred, inv):
    m = 0.0
    for (a, _), (b, _) in zip(pp.batches(), pf.batches()):
        m = max(m, float(np.max(np.abs(a[:, :, inv] - b))))
    return m


@torch.no_grad()
def single_sensor_scores(model, root, ds, H, L, C, device):
    """Run the model on each sensor alone and return per-sensor MSE."""
    out = []
    for c in range(C):
        out.append(score(Pred(model, root, ds, H, L, [c], device))["mse"])
    return out


def train_subset_models(a, ds, seen):
    ids = ",".join(str(int(x)) for x in seen)
    sub_dir = Path(a.subset_dir)
    sub_dir.mkdir(parents=True, exist_ok=True)
    for L in [int(x) for x in a.pred_lens.split(",")]:
        for H in LOOKBACKS:
            name = run_name("subset", ds, H, L, SEED)
            if (sub_dir / f"{name}.json").exists():
                print("SKIP", name, flush=True)
                continue
            cmd = [sys.executable, str(ROOT / "train.py"), "--data_root", a.data_root, "--dataset", ds,
                   "--seq_len", str(H), "--pred_len", str(L), "--seed", str(SEED), "--out_dir", str(sub_dir),
                   "--exp_name", name, "--channel_ids", ids]
            if a.require_cuda:
                cmd.append("--require_cuda")
            print("START", name, flush=True)
            rc = subprocess.call(cmd)
            print(f"DONE {name} rc={rc}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="SetCast variable sensor-set evaluation")
    ap.add_argument("--data_root", default=os.environ.get("SETCAST_DATA_ROOT", str(ROOT / "datasets")))
    ap.add_argument("--main_dir", default=str(ROOT / "results" / "main"))
    ap.add_argument("--subset_dir", default=str(ROOT / "results" / "sensor_subset"))
    ap.add_argument("--out", default=str(ROOT / "results" / "sensor_sets" / "sensor_sets.json"))
    ap.add_argument("--datasets", default="Weather,Electricity")
    ap.add_argument("--pred_lens", default=",".join(map(str, HORIZONS)))
    ap.add_argument("--skip_subset_training", action="store_true")
    ap.add_argument("--skip_single_sensor", action="store_true")
    ap.add_argument("--require_cuda", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    device = select_device(prefer_cuda=not a.cpu)
    full_dir = Path(a.main_dir)
    sub_dir = Path(a.subset_dir)
    out = {"seed": SEED, "splits": {}, "cells": []}

    for ds in a.datasets.split(","):
        C = get_enc_in(a.data_root, ds)
        S, U = make_channel_split(C, 0.2, SEED)
        S = [int(x) for x in S]
        U = [int(x) for x in U]
        out["splits"][ds] = {"C": C, "seen": S, "unseen": U}
        if not a.skip_subset_training:
            train_subset_models(a, ds, S)

        for L in [int(x) for x in a.pred_lens.split(",")]:
            Hf = selected_H(full_dir, "setcast", ds, L, SEED)
            Hs = selected_H(sub_dir, "subset", ds, L, SEED)
            full = load_checkpoint(full_dir / f"{run_name('setcast', ds, Hf, L, SEED)}.pt", Hf, L, device)
            sub = load_checkpoint(sub_dir / f"{run_name('subset', ds, Hs, L, SEED)}.pt", Hs, L, device)
            cell = {"dataset": ds, "pred_len": L, "H_full": Hf, "H_subset": Hs,
                    "n_seen": len(S), "n_unseen": len(U)}

            pf = Pred(full, a.data_root, ds, Hf, L, list(range(C)), device)
            cell["full_all"] = score(pf)
            cell["full_all_seen"] = score(pf, S)
            cell["full_all_unseen"] = score(pf, U)
            pfn = Pred(full, a.data_root, ds, Hf, L, list(range(C)), device, bypass=True)
            cell["full_all_nomixer"] = score(pfn)

            ps = Pred(sub, a.data_root, ds, Hs, L, S, device)
            cell["subset_on_seen"] = score(ps)
            cell["subset_on_unseen_alone"] = score(Pred(sub, a.data_root, ds, Hs, L, U, device))
            pa = Pred(sub, a.data_root, ds, Hs, L, list(range(C)), device)
            cell["subset_on_all_seen"] = score(pa, S)
            cell["subset_on_all_unseen"] = score(pa, U)
            cell["subset_on_all"] = score(pa)
            cell["full_infer_seen_only"] = score(Pred(full, a.data_root, ds, Hf, L, S, device))
            cell["full_infer_unseen_only"] = score(Pred(full, a.data_root, ds, Hf, L, U, device))

            drops = []
            for frac in (0.1, 0.25, 0.5):
                for rep in range(3):
                    rng = np.random.RandomState(SEED + rep)
                    k = int(round(frac * C))
                    removed = sorted(rng.choice(C, k, replace=False).tolist())
                    keep = [c for c in range(C) if c not in removed]
                    drops.append({
                        "drop_frac": frac, "rep": rep, "n_keep": len(keep),
                        "kept_after_drop": score(Pred(full, a.data_root, ds, Hf, L, keep, device)),
                        "kept_when_all_present": score(pf, keep),
                        "kept_after_drop_nomixer": score(Pred(full, a.data_root, ds, Hf, L, keep, device, bypass=True)),
                        "kept_when_all_present_nomixer": score(pfn, keep),
                    })
            cell["drop"] = drops

            adds = []
            for frac in (0.5, 1.0):
                reps = 3 if frac < 1.0 else 1
                for rep in range(reps):
                    rng = np.random.RandomState(SEED + rep)
                    k = int(round(frac * len(U)))
                    added = sorted(rng.choice(U, k, replace=False).tolist())
                    inp = sorted(S + added)
                    pp = Pred(sub, a.data_root, ds, Hs, L, inp, device)
                    adds.append({
                        "add_frac_of_unseen": frac, "rep": rep, "n_added": k,
                        "seen_before_add": cell["subset_on_seen"],
                        "seen_after_add": score(pp, [inp.index(c) for c in S]),
                        "added_unseen": score(pp, [inp.index(c) for c in added]),
                    })
            cell["add"] = adds

            repl = []
            for frac in (0.1, 0.25, 0.5):
                for rep in range(3):
                    rng = np.random.RandomState(SEED + rep)
                    m = int(round(frac * len(S)))
                    out_ids = sorted(rng.choice(S, m, replace=False).tolist())
                    if m > len(U):
                        repl.append({"replace_frac_of_seen": frac, "rep": rep, "n_replaced": m,
                                     "skipped": f"n_replaced={m} exceeds n_unseen={len(U)}"})
                        continue
                    in_ids = sorted(rng.choice(U, m, replace=False).tolist())
                    remain = [c for c in S if c not in out_ids]
                    inp = sorted(remain + in_ids)
                    pr = Pred(sub, a.data_root, ds, Hs, L, inp, device)
                    repl.append({
                        "replace_frac_of_seen": frac, "rep": rep, "n_replaced": m,
                        "remaining_seen_before": score(ps, [S.index(c) for c in remain]),
                        "remaining_seen_after": score(pr, [inp.index(c) for c in remain]),
                        "replacement_unseen": score(pr, [inp.index(c) for c in in_ids]),
                    })
            cell["replace"] = repl

            rng = np.random.RandomState(SEED)
            perm = rng.permutation(C).tolist()
            pp = Pred(full, a.data_root, ds, Hf, L, perm, device)
            cell["reorder_max_abs_diff"] = max_abs_diff_reordered(pp, pf, np.argsort(perm))

            if not a.skip_single_sensor:
                per = single_sensor_scores(full, a.data_root, ds, Hf, L, C, device)
                cell["single_sensor_mse_mean"] = float(np.mean(per))
                cell["single_sensor_mse_per_channel"] = per

            out["cells"].append(cell)
            write_json(Path(a.out), out)
            print(json.dumps({k: v for k, v in cell.items()
                              if k not in ("drop", "add", "replace", "single_sensor_mse_per_channel")}), flush=True)
            del full, sub
            if device.type == "cuda":
                torch.cuda.empty_cache()
    write_json(Path(a.out), out)
    summarize(out)
    print("SENSOR_EVAL_DONE", flush=True)


def summarize(out):
    print("\ndataset      L    full-all  subset->all  unseen(all/alone)  perm max diff")
    for c in out["cells"]:
        print(f"{c['dataset']:<12} {c['pred_len']:<4} {c['full_all']['mse']:.4f}    "
              f"{c['subset_on_all']['mse']:.4f}       "
              f"{c['subset_on_all_unseen']['mse']:.4f} / {c['subset_on_unseen_alone']['mse']:.4f}"
              f"        {c['reorder_max_abs_diff']:.3e}")


if __name__ == "__main__":
    main()
