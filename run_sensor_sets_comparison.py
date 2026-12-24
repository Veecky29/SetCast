#!/usr/bin/env python3
"""Dynamic sensor-set comparison of SetCast, STAR and NoMixer-CI over several holdout splits (seed 2026).

Models (identical encoder, spectral head, loss, optimizer, data splits and normalization):
  setcast    : SetCast with the gated set mixer
  star       : the mixer replaced by the STAR aggregate-redistribute block of SOFTS
  nomixer_ci : NoMixer-CI, retrained without the mixer (channel-independent)

Holdout splits, 20% of the sensors held out as unseen sensors U:
  s0          : make_channel_split(C, 0.2, 2026), the split of run_sensor_sets.py
  r1, r2, r3  : Weather only, the next disjoint blocks of the same seed-2026 shuffled sensor
                order (U_r = sorted(ids[4r:4r+4])), so the four unseen sets are disjoint
For every model, dataset and split, one model is trained on all C sensors (full) and one on the
seen sensors S of that split (subset). Lookback H in {96, 336, 512} is selected by the validation
MSE of each model separately.

Existing checkpoints are reused when present:
  SetCast full    results/main/setcast_*
  SetCast s0      results/sensor_subset/subset_*
  NoMixer-CI full results/controls/nomixer_ci/nomixer_ci_*
All other checkpoints are trained into <--out_dir>/train.

Evaluation on the standardized test split, without retraining:
  zero-shot unseen addition : subset model on S, on S + U (all sensors), and on U alone
      gap(U)       = MSE(subset on S + U, scored on U) / MSE(full on all C, scored on U) - 1
      context gain = 1 - MSE(subset on S + U, scored on U) / MSE(subset on U alone)
  permutation               : subset model on S + U with the channel axis reordered
  dropout (s0)              : full model with 50% of the sensors removed (3 draws), scored on the
                              surviving sensors
  replacement (s0)          : subset model with 25% of the seen sensors swapped for unseen sensors
                              (3 draws), scored on the remaining seen sensors
  single-sensor             : full model run on each sensor alone

Example:
  python run_sensor_sets_comparison.py --data_root ./datasets
  python run_sensor_sets_comparison.py --data_root ./datasets --eval_only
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
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data.dataset import build_loaders, get_enc_in, make_channel_split  # noqa: E402
from utils.common import HORIZONS, LOOKBACKS, load_checkpoint, run_name, select_device, write_json  # noqa: E402

SEED = 2026
MODELS = ["setcast", "star", "nomixer_ci"]
LABELS = {"setcast": "SetCast", "star": "STAR", "nomixer_ci": "NoMixer-CI"}


def splits_for(root, ds):
    C = get_enc_in(root, ds)
    S0, U0 = make_channel_split(C, 0.2, SEED)
    out = {"s0": (sorted(int(x) for x in S0), sorted(int(x) for x in U0))}
    if ds == "Weather":
        rng = np.random.RandomState(SEED)
        ids = np.arange(C)
        rng.shuffle(ids)
        n_u = max(1, int(round(C * 0.2)))
        assert sorted(int(x) for x in ids[:n_u]) == out["s0"][1]
        for r in (1, 2, 3):
            U = sorted(int(x) for x in ids[r * n_u:(r + 1) * n_u])
            S = sorted(set(range(C)) - set(U))
            out[f"r{r}"] = (S, U)
    return C, out


def candidates(a, model, ds, split, H, L):
    """Checkpoint locations for (model, dataset, split, H, L), reused locations first."""
    train_dir = Path(a.out_dir) / "train"
    own = train_dir / f"{model}_{ds}_{split}_{_hl(H, L)}.json"
    cands = []
    if model == "setcast" and split == "full":
        cands.append(Path(a.main_dir) / f"{run_name('setcast', ds, H, L, SEED)}.json")
    elif model == "setcast" and split == "s0":
        cands.append(Path(a.subset_dir) / f"{run_name('subset', ds, H, L, SEED)}.json")
    elif model == "nomixer_ci" and split == "full":
        cands.append(Path(a.controls_dir) / "nomixer_ci" / f"{run_name('nomixer_ci', ds, H, L, SEED)}.json")
    cands.append(own)
    return cands


def _hl(H, L):
    return f"lookbackH{H}_predL{L}_seed{SEED}"


def find_json(a, model, ds, split, H, L):
    for p in candidates(a, model, ds, split, H, L):
        if p.exists() and p.with_suffix(".pt").exists():
            return p
    return None


def train_jobs(a, datasets):
    jobs = []
    for ds in datasets:
        _, sp = splits_for(a.data_root, ds)
        order = [("setcast", "full"), ("nomixer_ci", "full"), ("setcast", "s0"),
                 ("star", "full"), ("star", "s0"), ("nomixer_ci", "s0")]
        for s in sp:
            if s != "s0":
                order += [("setcast", s), ("nomixer_ci", s), ("star", s)]
        for model, split in order:
            for L in [int(x) for x in a.pred_lens.split(",")]:
                for H in LOOKBACKS:
                    jobs.append((model, ds, split, H, L))
    return jobs


def run_training(a, datasets):
    train_dir = Path(a.out_dir) / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    splits = {ds: splits_for(a.data_root, ds)[1] for ds in datasets}
    for model, ds, split, H, L in train_jobs(a, datasets):
        if find_json(a, model, ds, split, H, L) is not None:
            print("SKIP", model, ds, split, H, L, flush=True)
            continue
        name = f"{model}_{ds}_{split}_{_hl(H, L)}"
        cmd = [sys.executable, str(ROOT / "train.py"), "--data_root", a.data_root, "--dataset", ds,
               "--seq_len", str(H), "--pred_len", str(L), "--seed", str(SEED), "--out_dir", str(train_dir),
               "--exp_name", name, "--mixer_type", model]
        if split != "full":
            cmd += ["--channel_ids", ",".join(str(c) for c in splits[ds][split][0])]
        if a.require_cuda:
            cmd.append("--require_cuda")
        print("START", name, flush=True)
        rc = subprocess.call(cmd)
        print(f"DONE {name} rc={rc}", flush=True)


def selected_H(a, model, ds, split, L):
    best = None
    for H in LOOKBACKS:
        p = find_json(a, model, ds, split, H, L)
        if p is None:
            raise FileNotFoundError(f"missing checkpoint for {model} {ds} {split} H={H} L={L}")
        v = json.loads(p.read_text())["result"]["best_val_mse"]
        if best is None or v < best[1]:
            best = (H, v)
    return best[0]


_cache = {}


def test_all(root, ds, H, L):
    key = (ds, H, L)
    if key not in _cache:
        _, _, ts, _, _, _ = build_loaders(root, ds, seq_len=H, pred_len=L, batch_size=32)
        _cache.clear()
        _cache[key] = (ts.data_x, ts.data_y)
    return _cache[key]


@torch.no_grad()
def colstats(model, root, ds, H, L, ids, device, bs=64):
    """One test pass with input sensor set ids; per input column (sum sq err, sum abs err, count)."""
    dx, dy = test_all(root, ds, H, L)
    dx = dx[:, ids]
    dy = dy[:, ids]
    N = len(dx) - H - L + 1
    se = np.zeros(len(ids))
    ae = np.zeros(len(ids))
    preds = []
    for st in range(0, N, bs):
        idx = range(st, min(N, st + bs))
        bx = torch.from_numpy(np.stack([dx[i:i + H] for i in idx])).float().to(device)
        p = model(bx).double().cpu().numpy()
        t = np.stack([dy[i + H:i + H + L] for i in idx]).astype(np.float64)
        d = p - t
        se += (d ** 2).sum(axis=(0, 1))
        ae += np.abs(d).sum(axis=(0, 1))
        preds.append(p)
    return {"ids": list(ids), "se": se, "ae": ae, "n": N * L, "pred": np.concatenate(preds, axis=0)}


def sc(st, cols=None):
    pos = list(range(len(st["ids"]))) if cols is None else [st["ids"].index(c) for c in cols]
    n = st["n"] * len(pos)
    return {"mse": float(st["se"][pos].sum() / n), "mae": float(st["ae"][pos].sum() / n)}


def eval_cell(a, model_name, ds, L, split, S, U, C, device, full_cache):
    Hf = selected_H(a, model_name, ds, "full", L)
    Hs = selected_H(a, model_name, ds, split, L)
    allc = list(range(C))
    if (model_name, ds, L) not in full_cache:
        pt = find_json(a, model_name, ds, "full", Hf, L).with_suffix(".pt")
        full = load_checkpoint(pt, Hf, L, device, mixer_type=model_name)
        fst = colstats(full, a.data_root, ds, Hf, L, allc, device)
        drops = []
        for rep in range(3):
            rng = np.random.RandomState(SEED + rep)
            k = int(round(0.5 * C))
            removed = sorted(rng.choice(C, k, replace=False).tolist())
            keep = [c for c in allc if c not in removed]
            kst = colstats(full, a.data_root, ds, Hf, L, keep, device)
            drops.append({"rep": rep, "n_keep": len(keep),
                          "kept_after_drop": sc(kst), "kept_when_all_present": sc(fst, keep)})
        singles = []
        if not a.skip_single_sensor:
            for c in allc:
                singles.append(sc(colstats(full, a.data_root, ds, Hf, L, [c], device))["mse"])
        full_cache[(model_name, ds, L)] = (fst, drops, singles)
        del full
    fst, drops, singles = full_cache[(model_name, ds, L)]

    pt = find_json(a, model_name, ds, split, Hs, L).with_suffix(".pt")
    sub = load_checkpoint(pt, Hs, L, device, mixer_type=model_name)
    st_S = colstats(sub, a.data_root, ds, Hs, L, S, device)
    st_U = colstats(sub, a.data_root, ds, Hs, L, U, device)
    st_A = colstats(sub, a.data_root, ds, Hs, L, allc, device)
    cell = {"model": model_name, "dataset": ds, "pred_len": L, "split": split, "H_full": Hf, "H_subset": Hs,
            "n_seen": len(S), "n_unseen": len(U), "unseen": U,
            "full_all": sc(fst), "full_all_seen": sc(fst, S), "full_all_unseen": sc(fst, U),
            "subset_on_seen": sc(st_S), "subset_on_unseen_alone": sc(st_U),
            "subset_on_all_seen": sc(st_A, S), "subset_on_all_unseen": sc(st_A, U), "subset_on_all": sc(st_A)}
    for m in ("mse", "mae"):
        cell[f"gapU_{m}"] = cell["subset_on_all_unseen"][m] / cell["full_all_unseen"][m] - 1
        cell[f"context_gain_{m}"] = 1 - cell["subset_on_all_unseen"][m] / cell["subset_on_unseen_alone"][m]

    perm = np.random.RandomState(SEED).permutation(C).tolist()
    st_P = colstats(sub, a.data_root, ds, Hs, L, perm, device)
    inv = np.argsort(perm)
    cell["reorder_max_abs_diff"] = float(np.max(np.abs(st_P["pred"][:, :, inv] - st_A["pred"])))
    cell["reorder_unseen_mse_diff"] = abs(sc(st_P, U)["mse"] - sc(st_A, U)["mse"])

    if split == "s0":
        cell["drop50"] = drops
        for m in ("mse", "mae"):
            cell[f"drop50_kept_after_{m}"] = float(np.mean([d["kept_after_drop"][m] for d in drops]))
            cell[f"drop50_kept_allpresent_{m}"] = float(np.mean([d["kept_when_all_present"][m] for d in drops]))
        reps = []
        for rep in range(3):
            rng = np.random.RandomState(SEED + rep)
            mrep = int(round(0.25 * len(S)))
            out_ids = sorted(rng.choice(S, mrep, replace=False).tolist())
            if mrep > len(U):
                reps.append({"rep": rep, "skipped": f"{mrep}>{len(U)}"})
                continue
            in_ids = sorted(rng.choice(U, mrep, replace=False).tolist())
            remain = [c for c in S if c not in out_ids]
            inp = sorted(remain + in_ids)
            rst = colstats(sub, a.data_root, ds, Hs, L, inp, device)
            reps.append({"rep": rep, "n_replaced": mrep, "remaining_seen_before": sc(st_S, remain),
                         "remaining_seen_after": sc(rst, remain), "replacement_unseen": sc(rst, in_ids)})
        cell["replace25"] = reps
        ok = [r for r in reps if "skipped" not in r]
        for m in ("mse", "mae"):
            cell[f"replace25_remaining_before_{m}"] = float(np.mean([r["remaining_seen_before"][m] for r in ok]))
            cell[f"replace25_remaining_after_{m}"] = float(np.mean([r["remaining_seen_after"][m] for r in ok]))
            cell[f"replace25_replacement_unseen_{m}"] = float(np.mean([r["replacement_unseen"][m] for r in ok]))
    if singles:
        cell["single_sensor_mse_mean"] = float(np.mean(singles))
        cell["single_sensor_mse_per_channel"] = singles
    del sub
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return cell


SUMMARY_KEYS = ["model", "dataset", "split", "pred_len", "H_full", "H_subset", "n_seen", "n_unseen",
                "full_all_unseen_mse", "subset_on_all_unseen_mse", "subset_on_unseen_alone_mse",
                "gapU_mse", "context_gain_mse", "reorder_max_abs_diff",
                "drop50_kept_after_mse", "drop50_kept_allpresent_mse",
                "replace25_remaining_before_mse", "replace25_remaining_after_mse", "single_sensor_mse_mean"]


def flat(cell):
    row = {}
    for k in SUMMARY_KEYS:
        if k.endswith("_mse") and k[:-4] in cell and isinstance(cell[k[:-4]], dict):
            row[k] = cell[k[:-4]]["mse"]
        else:
            row[k] = cell.get(k, "")
    return row


def summarize(out, out_dir: Path):
    rows = [flat(c) for c in out["cells"]]
    if not rows:
        return
    with (out_dir / "sensor_sets_comparison.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUMMARY_KEYS)
        w.writeheader()
        w.writerows(rows)
    print("\nmodel       dataset      split L    unseen: full    S+U      U alone   gap(U)   ctx gain  perm diff")
    for c in out["cells"]:
        print(f"{LABELS[c['model']]:<11} {c['dataset']:<12} {c['split']:<5} {c['pred_len']:<4} "
              f"{c['full_all_unseen']['mse']:.4f}  {c['subset_on_all_unseen']['mse']:.4f}  "
              f"{c['subset_on_unseen_alone']['mse']:.4f}    {100 * c['gapU_mse']:+.2f}%  "
              f"{100 * c['context_gain_mse']:+.2f}%   {c['reorder_max_abs_diff']:.2e}")
    print("\nmean over horizons and splits of the unseen-sensor scores")
    groups = {}
    for c in out["cells"]:
        groups.setdefault((c["dataset"], c["model"]), []).append(c)
    for (ds, model), cells in groups.items():
        g = float(np.mean([c["gapU_mse"] for c in cells]))
        cg = float(np.mean([c["context_gain_mse"] for c in cells]))
        print(f"{ds:<12} {LABELS[model]:<11} cells={len(cells):<3} gap(U) {100 * g:+.2f}%  context gain {100 * cg:+.2f}%")
    print("written", out_dir / "sensor_sets_comparison.csv")


def main():
    p = argparse.ArgumentParser(description="Dynamic sensor-set comparison across holdout splits")
    p.add_argument("--data_root", default=os.environ.get("SETCAST_DATA_ROOT", str(ROOT / "datasets")))
    p.add_argument("--main_dir", default=str(ROOT / "results" / "main"))
    p.add_argument("--subset_dir", default=str(ROOT / "results" / "sensor_subset"))
    p.add_argument("--controls_dir", default=str(ROOT / "results" / "controls"))
    p.add_argument("--out_dir", default=str(ROOT / "results" / "sensor_sets_comparison"))
    p.add_argument("--datasets", default="Weather,Electricity")
    p.add_argument("--pred_lens", default=",".join(map(str, HORIZONS)))
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--eval_only", action="store_true", help="Do not train missing checkpoints")
    p.add_argument("--train_only", action="store_true", help="Only train missing checkpoints")
    p.add_argument("--skip_single_sensor", action="store_true")
    p.add_argument("--require_cuda", action="store_true")
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    datasets = [d for d in a.datasets.split(",") if d]
    models = [m for m in a.models.split(",") if m]
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not a.eval_only:
        run_training(a, datasets)
    if a.train_only:
        return
    device = select_device(prefer_cuda=not a.cpu)
    outp = out_dir / "sensor_sets_comparison.json"
    out = {"seed": SEED, "splits": {}, "cells": []}
    for ds in datasets:
        C, splits = splits_for(a.data_root, ds)
        out["splits"][ds] = {"C": C, **{k: {"seen": v[0], "unseen": v[1]} for k, v in splits.items()}}
        for model_name in models:
            full_cache = {}
            for L in [int(x) for x in a.pred_lens.split(",")]:
                for split in splits:
                    cell = eval_cell(a, model_name, ds, L, split, splits[split][0], splits[split][1],
                                     C, device, full_cache)
                    out["cells"].append(cell)
                    write_json(outp, out)
                    print("CELL " + json.dumps({k: v for k, v in cell.items()
                                                if k not in ("drop50", "replace25", "unseen",
                                                             "single_sensor_mse_per_channel")}), flush=True)
            full_cache.clear()
    write_json(outp, out)
    summarize(out, out_dir)
    print("SENSOR_SET_COMPARISON_DONE", flush=True)


if __name__ == "__main__":
    main()
