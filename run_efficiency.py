#!/usr/bin/env python3
"""Deployment efficiency of SetCast.

For each dataset and horizon L, the seed-2026 checkpoint at the validation-selected lookback H is
used. Every measurement of every (dataset, H, L) configuration runs in its own fresh Python
subprocess, so no input tensor, model or CUDA allocator state carries over from a previous
measurement (for example from the batch-size-32 pass into the batch-size-1 pass).

Measured quantities on the GPU:
  params                          trainable parameter count (independent of the channel count C)
  fp32_size_MiB                   parameter storage in 32-bit floating point
  latency_bs1_ms                  single-window inference latency, batch size 1
  peak_vram_infer_bs1_MiB         peak allocated GPU memory during batch-size-1 inference
  latency_bs32_ms                 inference latency of one batch of 32 windows
  throughput_bs32_windows_per_s   inference throughput at batch size 32
  peak_vram_infer_bs32_MiB        peak allocated GPU memory during batch-size-32 inference
  peak_vram_train_bs32_MiB        peak allocated GPU memory over 30 real training steps
                                  (forward, joint loss, backward, Adam), batch size 32
  train_step_ms_median            median training step time

Latency uses 20 warmup and 100 timed passes (CUDA events on GPU, wall clock on CPU), median.
Peak memory is the peak allocated memory recorded after warmup.

With --cpu (or on a machine without a CUDA GPU), batch-size-1 CPU inference latency is measured
instead, once with a single thread (torch.set_num_threads(1)) and once with the default thread
count, again in separate subprocesses.

Examples:
  python run_efficiency.py --data_root ./datasets
  python run_efficiency.py --data_root ./datasets --cpu
  python run_efficiency.py --data_root ./datasets --random_weights --datasets ETTh1 --pred_lens 96 --lookbacks 96
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

GPU_MODES = ["gpu_bs1", "gpu_bs32", "gpu_train"]
CPU_MODES = ["cpu_bs1_t1", "cpu_bs1_tdefault"]
WARMUP, TIMED = 20, 100


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def load_model(H: int, L: int, ckpt: str, dev):
    import torch
    from models.setcast import SetCast
    from utils.common import count_parameters

    m = SetCast(seq_len=H, pred_len=L, d_model=128, k_in=512, k_out=512, dropout=0.1)
    if ckpt and ckpt != "-":
        m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return m.to(dev), count_parameters(m)


def time_passes(fn, cuda: bool):
    import torch
    fn_times_event, wall = [], []
    for _ in range(WARMUP):
        fn()
    if cuda:
        torch.cuda.synchronize()
    for _ in range(TIMED):
        if cuda:
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize()
            wall.append((time.perf_counter() - t0) * 1000)
            fn_times_event.append(e0.elapsed_time(e1))
        else:
            t0 = time.perf_counter()
            fn()
            wall.append((time.perf_counter() - t0) * 1000)
    return fn_times_event, wall


def worker(mode: str, ds: str, H: int, L: int, data_root: str, ckpt: str, seed: int) -> None:
    import torch
    from data.dataset import build_loaders, get_enc_in
    from utils.common import joint_loss, set_seed

    if mode == "cpu_bs1_t1":
        torch.set_num_threads(1)
    set_seed(seed)
    out = {"mode": mode, "dataset": ds, "H": H, "L": L, "C": get_enc_in(data_root, ds), "pid": os.getpid()}

    if mode in GPU_MODES:
        dev = torch.device("cuda")
        torch.cuda.init()
        m, out["params"] = load_model(H, L, ckpt, dev)
        _, _, test_set, train_loader, _, _ = build_loaders(data_root, ds, seq_len=H, pred_len=L, batch_size=32)
        if mode in ("gpu_bs1", "gpu_bs32"):
            m.eval()
            B = 1 if mode == "gpu_bs1" else 32
            x = torch.from_numpy(np.stack([test_set.data_x[i:i + H] for i in range(B)])).float().to(dev)
            with torch.no_grad():
                ev, wall = time_passes(lambda: m(x), cuda=True)
                torch.cuda.reset_peak_memory_stats()
                for _ in range(5):
                    m(x)
                torch.cuda.synchronize()
                out[f"peak_vram_infer_bs{B}_MiB"] = torch.cuda.max_memory_allocated() / 2 ** 20
                out[f"peak_vram_infer_bs{B}_reserved_MiB"] = torch.cuda.max_memory_reserved() / 2 ** 20
                out[f"latency_bs{B}_ms_median"] = float(np.median(ev))
                out[f"latency_bs{B}_ms_mean"] = float(np.mean(ev))
                out[f"latency_bs{B}_wall_ms_median"] = float(np.median(wall))
                if B == 32:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(20):
                        m(x)
                    torch.cuda.synchronize()
                    out["throughput_bs32_windows_per_s"] = 32 * 20 / (time.perf_counter() - t0)
        else:
            m.train()
            opt = torch.optim.Adam(m.parameters(), lr=1e-3)
            it = iter(train_loader)
            torch.cuda.reset_peak_memory_stats()
            steps = []
            for step in range(30):
                bx, by = next(it)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                bx = bx.float().to(dev)
                by = by.float().to(dev)
                opt.zero_grad()
                loss = joint_loss(m(bx), by, alpha=0.5)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                torch.cuda.synchronize()
                if step >= 5:
                    steps.append((time.perf_counter() - t0) * 1000)
            out["peak_vram_train_bs32_MiB"] = torch.cuda.max_memory_allocated() / 2 ** 20
            out["train_step_ms_median"] = float(np.median(steps))
    else:
        dev = torch.device("cpu")
        m, out["params"] = load_model(H, L, ckpt, dev)
        m.eval()
        out["torch_num_threads"] = torch.get_num_threads()
        _, _, test_set, _, _, _ = build_loaders(data_root, ds, seq_len=H, pred_len=L, batch_size=32)
        x = torch.from_numpy(test_set.data_x[:H][None].copy()).float()
        with torch.no_grad():
            _, wall = time_passes(lambda: m(x), cuda=False)
        out["cpu_latency_bs1_ms_median"] = float(np.median(wall))
        out["cpu_latency_bs1_ms_mean"] = float(np.mean(wall))
        out["cpu_latency_bs1_ms_min"] = float(np.min(wall))

    print("WORKER_RESULT " + json.dumps(out), flush=True)


def selected_H(dirp: Path, ds: str, L: int, seed: int, lookbacks, run_name):
    best = None
    for H in lookbacks:
        p = dirp / f"{run_name('setcast', ds, H, L, seed)}.json"
        if not p.exists():
            continue
        v = json.loads(p.read_text())["result"]["best_val_mse"]
        if best is None or v < best[1]:
            best = (H, v)
    return None if best is None else best[0]


def run_worker_process(mode, ds, H, L, data_root, ckpt, seed):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", mode, ds, str(H), str(L),
           str(data_root), str(ckpt) if ckpt else "-", str(seed)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    lines = [l for l in p.stdout.splitlines() if l.startswith("WORKER_RESULT ")]
    if p.returncode != 0 or not lines:
        return None, {"dataset": ds, "H": H, "L": L, "mode": mode, "returncode": p.returncode,
                      "stderr": p.stderr[-2000:]}
    return json.loads(lines[-1][len("WORKER_RESULT "):]), None


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        _, _, mode, ds, H, L, data_root, ckpt, seed = sys.argv
        worker(mode, ds, int(H), int(L), data_root, ckpt, int(seed))
        return

    import torch
    from data.dataset import DATASETS
    from utils.common import HORIZONS, LOOKBACKS, count_parameters, run_name

    ap = argparse.ArgumentParser(description="SetCast efficiency profiling with isolated subprocesses")
    ap.add_argument("--data_root", default=os.environ.get("SETCAST_DATA_ROOT", str(ROOT / "datasets")))
    ap.add_argument("--main_dir", default=str(ROOT / "results" / "main"))
    ap.add_argument("--out", default=str(ROOT / "results" / "efficiency" / "efficiency.json"))
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--pred_lens", default=",".join(map(str, HORIZONS)))
    ap.add_argument("--lookbacks", default=",".join(map(str, LOOKBACKS)),
                    help="Lookback candidates considered for validation-based selection "
                         "(with --random_weights, every listed lookback is profiled)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--cpu", action="store_true",
                    help="Measure batch-size-1 CPU inference latency (1 thread and default threads) "
                         "instead of GPU memory, latency and throughput")
    ap.add_argument("--random_weights", action="store_true",
                    help="Profile randomly initialized models for every lookback (no checkpoints needed)")
    ap.add_argument("--repeats", type=int, default=1,
                    help="Repeat every measurement in fresh subprocesses and report the median")
    a = ap.parse_args()

    use_cpu = a.cpu or not torch.cuda.is_available()
    if use_cpu and not a.cpu:
        print("No CUDA GPU found, measuring CPU inference latency instead.", flush=True)
    modes = CPU_MODES if use_cpu else GPU_MODES
    datasets = [d for d in a.datasets.split(",") if d]
    horizons = [int(x) for x in a.pred_lens.split(",")]
    lookbacks = [int(x) for x in a.lookbacks.split(",")]

    from models.setcast import SetCast
    res = {
        "device": "cpu" if use_cpu else torch.cuda.get_device_name(),
        "cpu_model": cpu_model(),
        "cpu_logical_cores": os.cpu_count(),
        "torch": torch.__version__,
        "torch_default_num_threads": torch.get_num_threads(),
        "isolation": "each measurement runs in a fresh Python subprocess",
        "modes": modes,
        "params_by_setting": [],
        "cells": [],
        "failures": [],
    }
    for H in lookbacks:
        for L in horizons:
            row = {"H": H, "L": L}
            for ds in datasets:
                row[ds] = count_parameters(SetCast(seq_len=H, pred_len=L, d_model=128, k_in=512,
                                                   k_out=512, dropout=0.1))
            res["params_by_setting"].append(row)

    fdir = Path(a.main_dir)
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for ds in datasets:
        for L in horizons:
            if a.random_weights:
                Hs = lookbacks
            else:
                H = selected_H(fdir, ds, L, a.seed, lookbacks, run_name)
                if H is None:
                    print(f"SKIP {ds} L={L}: no seed-{a.seed} results in {fdir}", flush=True)
                    continue
                Hs = [H]
            for H in Hs:
                ckpt = fdir / f"{run_name('setcast', ds, H, L, a.seed)}.pt"
                loaded = (not a.random_weights) and ckpt.exists()
                if not a.random_weights and not loaded:
                    print(f"WARNING {ds} H={H} L={L}: checkpoint {ckpt} not found, using random weights",
                          flush=True)
                cell = {"dataset": ds, "L": L, "H": H, "checkpoint_loaded": loaded}
                for mode in modes:
                    reps = []
                    for _ in range(max(1, a.repeats)):
                        w, err = run_worker_process(mode, ds, H, L, a.data_root,
                                                    ckpt if loaded else None, a.seed)
                        if err is not None:
                            res["failures"].append(err)
                            print("FAIL", ds, H, L, mode, err["returncode"], err["stderr"][-500:], flush=True)
                            continue
                        reps.append(w)
                    if not reps:
                        continue
                    cell["C"] = reps[0]["C"]
                    cell["params"] = reps[0]["params"]
                    cell["fp32_size_MiB"] = reps[0]["params"] * 4 / 2 ** 20
                    keys = [k for k, v in reps[0].items()
                            if isinstance(v, (int, float)) and k not in ("H", "L", "C", "params", "pid")]
                    for k in keys:
                        vals = [r[k] for r in reps]
                        name = k if mode.startswith("gpu") else f"{mode}.{k}"
                        if isinstance(vals[0], float):
                            cell[name] = float(np.median(vals))
                        else:
                            cell[name] = vals[0]
                    cell[f"{mode}.pids"] = [r["pid"] for r in reps]
                res["cells"].append(cell)
                print(json.dumps({k: v for k, v in cell.items() if not k.endswith(".pids")}), flush=True)
                out_path.write_text(json.dumps(res, indent=1))

    out_path.write_text(json.dumps(res, indent=1))
    print(f"EFFICIENCY_DONE failures={len(res['failures'])} out={out_path}", flush=True)


if __name__ == "__main__":
    main()
