#!/usr/bin/env python3
"""Deployment efficiency of SetCast.

For each dataset and horizon L, the seed-2026 checkpoint at the validation-selected lookback H is
used. Measured quantities:
  params                     trainable parameter count (independent of the channel count C)
  fp32_size_MiB              parameter storage in 32-bit floating point
  latency_bs1_ms             single-window inference latency, batch size 1, 20 warmup and 100 timed
                             passes (CUDA events on GPU, wall clock on CPU), median
  throughput_bs32_windows_s  inference throughput at batch size 32
  peak_vram_infer_*_MiB      peak GPU memory during inference at batch size 1 and 32
  peak_vram_train_bs32_MiB   peak GPU memory over 30 real training steps (forward, loss, backward, Adam)
  train_step_ms_median       median training step time

Example:
  python run_efficiency.py --data_root ./datasets
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data.dataset import DATASETS, build_loaders, get_enc_in  # noqa: E402
from models.setcast import SetCast  # noqa: E402
from utils.common import HORIZONS, LOOKBACKS, count_parameters, joint_loss, run_name, select_device, set_seed  # noqa: E402


def mk(H, L):
    return SetCast(seq_len=H, pred_len=L, d_model=128, k_in=512, k_out=512, dropout=0.1)


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def selected_H(dirp: Path, ds: str, L: int, seed: int):
    best = None
    for H in LOOKBACKS:
        p = dirp / f"{run_name('setcast', ds, H, L, seed)}.json"
        if not p.exists():
            continue
        v = json.loads(p.read_text())["result"]["best_val_mse"]
        if best is None or v < best[1]:
            best = (H, v)
    return None if best is None else best[0]


def main():
    ap = argparse.ArgumentParser(description="SetCast efficiency profiling")
    ap.add_argument("--data_root", default=os.environ.get("SETCAST_DATA_ROOT", str(ROOT / "datasets")))
    ap.add_argument("--main_dir", default=str(ROOT / "results" / "main"))
    ap.add_argument("--out", default=str(ROOT / "results" / "efficiency" / "efficiency.json"))
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--pred_lens", default=",".join(map(str, HORIZONS)))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--random_weights", action="store_true",
                    help="Profile randomly initialized models for every H (no checkpoints needed)")
    a = ap.parse_args()
    dev = select_device(prefer_cuda=not a.cpu)
    set_seed(a.seed)
    datasets = [d for d in a.datasets.split(",") if d]
    horizons = [int(x) for x in a.pred_lens.split(",")]
    res = {"device": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu",
           "torch": torch.__version__, "params_by_setting": [], "cells": []}

    for H in LOOKBACKS:
        for L in horizons:
            row = {"H": H, "L": L}
            for ds in datasets:
                row[ds] = count_parameters(mk(H, L))
            res["params_by_setting"].append(row)

    fdir = Path(a.main_dir)
    for ds in datasets:
        C = get_enc_in(a.data_root, ds)
        for L in horizons:
            if a.random_weights:
                Hs = LOOKBACKS
            else:
                H = selected_H(fdir, ds, L, a.seed)
                if H is None:
                    print(f"SKIP {ds} L={L}: no seed-{a.seed} checkpoints in {fdir}", flush=True)
                    continue
                Hs = [H]
            for H in Hs:
                m = mk(H, L).to(dev).eval()
                ckpt = fdir / f"{run_name('setcast', ds, H, L, a.seed)}.pt"
                if not a.random_weights and ckpt.exists():
                    m.load_state_dict(torch.load(ckpt, map_location=dev))
                _, _, ts, _, _, _ = build_loaders(a.data_root, ds, seq_len=H, pred_len=L, batch_size=32)
                x1 = torch.from_numpy(ts.data_x[:H][None]).to(dev)
                xb = torch.from_numpy(np.stack([ts.data_x[i:i + H] for i in range(32)])).to(dev)
                n_params = count_parameters(m)
                cell = {"dataset": ds, "C": C, "L": L, "H": H, "params": n_params,
                        "fp32_size_MiB": n_params * 4 / 2 ** 20}
                with torch.no_grad():
                    for _ in range(20):
                        m(x1)
                    sync(dev)
                    times = []
                    for _ in range(100):
                        if dev.type == "cuda":
                            e0 = torch.cuda.Event(enable_timing=True)
                            e1 = torch.cuda.Event(enable_timing=True)
                            e0.record()
                            m(x1)
                            e1.record()
                            torch.cuda.synchronize()
                            times.append(e0.elapsed_time(e1))
                        else:
                            t0 = time.perf_counter()
                            m(x1)
                            times.append((time.perf_counter() - t0) * 1000)
                    cell["latency_bs1_ms_median"] = float(np.median(times))
                    cell["latency_bs1_ms_mean"] = float(np.mean(times))
                    if dev.type == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                    for _ in range(5):
                        m(x1)
                    sync(dev)
                    if dev.type == "cuda":
                        cell["peak_vram_infer_bs1_MiB"] = torch.cuda.max_memory_allocated() / 2 ** 20
                        torch.cuda.reset_peak_memory_stats()
                    for _ in range(5):
                        m(xb)
                    sync(dev)
                    if dev.type == "cuda":
                        cell["peak_vram_infer_bs32_MiB"] = torch.cuda.max_memory_allocated() / 2 ** 20
                    t0 = time.perf_counter()
                    for _ in range(20):
                        m(xb)
                    sync(dev)
                    cell["throughput_bs32_windows_per_s"] = 32 * 20 / (time.perf_counter() - t0)

                del m
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                mt = mk(H, L).to(dev).train()
                opt = torch.optim.Adam(mt.parameters(), lr=1e-3)
                trl = build_loaders(a.data_root, ds, seq_len=H, pred_len=L, batch_size=32)[3]
                it = iter(trl)
                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                steps = []
                for step in range(30):
                    bx, by = next(it)
                    sync(dev)
                    t0 = time.perf_counter()
                    bx = bx.float().to(dev)
                    by = by.float().to(dev)
                    opt.zero_grad()
                    loss = joint_loss(mt(bx), by, alpha=0.5)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mt.parameters(), 1.0)
                    opt.step()
                    sync(dev)
                    if step >= 5:
                        steps.append((time.perf_counter() - t0) * 1000)
                if dev.type == "cuda":
                    cell["peak_vram_train_bs32_MiB"] = torch.cuda.max_memory_allocated() / 2 ** 20
                cell["train_step_ms_median"] = float(np.median(steps))
                del mt, opt
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                res["cells"].append(cell)
                print(json.dumps(cell), flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("EFFICIENCY_DONE", flush=True)


if __name__ == "__main__":
    main()
