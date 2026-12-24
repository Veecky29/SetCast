"""Shared helpers: seeding, device selection, metrics, evaluation and result files."""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from data.dataset import build_loaders
from models.setcast import SetCast

DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Electricity", "Exchange", "Weather"]
LOOKBACKS = [96, 336, 512]
HORIZONS = [96, 192, 336, 720]
SEEDS = [2026, 2027, 2028]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def metric(pred: np.ndarray, true: np.ndarray) -> dict:
    return {"mae": float(np.mean(np.abs(pred - true))), "mse": float(np.mean((pred - true) ** 2))}


def parse_channel_ids(s: str):
    s = (s or "").strip()
    if not s:
        return None
    return [int(x) for x in s.split(",") if x.strip() != ""]


def parse_int_list(s: str):
    return [int(x) for x in str(s).split(",") if x.strip() != ""]


def append_csv(path: Path, row: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)


def write_json(path: Path, payload: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))


def joint_loss(pred: torch.Tensor, true: torch.Tensor, alpha: float = 0.5) -> torch.Tensor:
    """(1 - alpha) * MSE in the time domain + alpha * MAE of the rFFT along the horizon."""
    mse = nn.functional.mse_loss(pred, true)
    if alpha == 0.0:
        return mse
    freq = (torch.fft.rfft(pred, dim=1) - torch.fft.rfft(true, dim=1)).abs().mean()
    return (1.0 - alpha) * mse + alpha * freq


@torch.no_grad()
def evaluate(model, loader, device, bypass_mixer: bool = False) -> dict:
    model.eval()
    preds, trues = [], []
    for batch_x, batch_y in loader:
        batch_x = batch_x.float().to(device)
        out = model(batch_x, bypass_mixer=bypass_mixer)
        preds.append(out.detach().cpu().numpy())
        trues.append(batch_y.numpy())
    if not preds:
        return {"mae": float("nan"), "mse": float("nan")}
    return metric(np.concatenate(preds, axis=0), np.concatenate(trues, axis=0))


@torch.no_grad()
def collect_predictions(model, loader, device, bypass_mixer: bool = False):
    model.eval()
    preds, trues = [], []
    for batch_x, batch_y in loader:
        batch_x = batch_x.float().to(device)
        preds.append(model(batch_x, bypass_mixer=bypass_mixer).detach().cpu().numpy())
        trues.append(batch_y.numpy())
    return np.concatenate(preds, axis=0), np.concatenate(trues, axis=0)


@torch.no_grad()
def permutation_check(model, loader, device, max_batches: int = 4, seed: int = 2026) -> float:
    """Max abs difference between f(X) and P^-1 f(P X) over the first batches."""
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    max_abs = 0.0
    for i, (batch_x, _) in enumerate(loader):
        if i >= max_batches:
            break
        batch_x = batch_x.float().to(device)
        C = batch_x.shape[2]
        if C <= 1:
            continue
        perm = torch.randperm(C, generator=gen).to(device)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(C, device=device)
        diff = (model(batch_x) - model(batch_x[:, :, perm])[:, :, inv]).abs().max().item()
        max_abs = max(max_abs, float(diff))
    return max_abs


def train_model(
    model,
    train_loader,
    val_loader,
    device,
    *,
    learning_rate: float = 1e-3,
    train_epochs: int = 10,
    patience: int = 3,
    alpha: float = 0.5,
    exp_name: str = "setcast",
    verbose: bool = True,
):
    """Adam, gradient-norm clipping at 1.0, early stopping on validation MSE."""
    import time

    model = model.to(device)
    optim = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_val = float("inf")
    best_state = None
    bad = 0
    history = []
    for epoch in range(train_epochs):
        model.train()
        t0 = time.time()
        losses = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            optim.zero_grad()
            out = model(batch_x)
            loss = joint_loss(out, batch_y, alpha=alpha)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            losses.append(float(loss.item()))
        val_m = evaluate(model, val_loader, device)
        row = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(losses)) if losses else float("nan"),
            "val_mse": val_m["mse"],
            "val_mae": val_m["mae"],
            "sec": time.time() - t0,
        }
        history.append(row)
        if verbose:
            print(
                f"[{exp_name}] epoch {epoch + 1}/{train_epochs} train={row['train_loss']:.6f} "
                f"val_mse={row['val_mse']:.6f} val_mae={row['val_mae']:.6f} sec={row['sec']:.1f}",
                flush=True,
            )
        if val_m["mse"] < best_val:
            best_val = float(val_m["mse"])
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"[{exp_name}] early stop at epoch {epoch + 1}", flush=True)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val, history


def run_name(prefix: str, dataset: str, seq_len: int, pred_len: int, seed: Optional[int] = None) -> str:
    name = f"{prefix}_{dataset}_lookbackH{seq_len}_predL{pred_len}"
    if seed is not None:
        name += f"_seed{seed}"
    return name


def load_checkpoint(path, seq_len: int, pred_len: int, device, use_haar: bool = True,
                    mixer_type: str = "setcast") -> SetCast:
    model = SetCast(seq_len=seq_len, pred_len=pred_len, d_model=128, k_in=512, k_out=512,
                    dropout=0.1, use_haar=use_haar, mixer_type=mixer_type)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(device).eval()


def select_lookback(result_dir, prefix: str, dataset: str, pred_len: int, seed: Optional[int] = None,
                    lookbacks=LOOKBACKS) -> int:
    """Lookback H in {96, 336, 512} with the lowest validation MSE."""
    best = None
    for H in lookbacks:
        p = Path(result_dir) / f"{run_name(prefix, dataset, H, pred_len, seed)}.json"
        v = json.loads(p.read_text())["result"]["best_val_mse"]
        if best is None or v < best[1]:
            best = (H, v)
    return best[0]


def fit_and_test(args, *, prefix: str, ablation: str = "none", channel_ids=None,
                out_dir=None, exp_name: str = "", save_predictions: bool = False,
                mixer_type: str = "setcast") -> dict:
    """Train one SetCast run and evaluate it on the test split.

    ablation: "none" (full model), "nohaar" (Haar residual disabled),
              "mseonly" (time-domain MSE loss only).
    """
    set_seed(args.seed)
    device = select_device(prefer_cuda=not getattr(args, "cpu", False))
    out_dir = Path(out_dir or args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = exp_name or run_name(prefix, args.dataset, args.seq_len, args.pred_len, args.seed)

    train_set, _, _, train_loader, val_loader, test_loader = build_loaders(
        args.data_root,
        args.dataset,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        channel_ids=channel_ids,
    )
    model = SetCast(
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        d_model=args.d_model,
        k_in=args.k_in,
        k_out=args.k_out,
        dropout=args.dropout,
        use_haar=(ablation != "nohaar"),
        mixer_type=mixer_type,
    )
    n_params = count_parameters(model)
    alpha = 0.0 if ablation == "mseonly" else 0.5
    print(
        f"[{name}] device={device} train_steps={train_set.data_x.shape[0]} C={train_set.n_channels} "
        f"params={n_params} ablation={ablation}" + ("" if mixer_type == "setcast" else f" mixer_type={mixer_type}"),
        flush=True,
    )
    model, best_val, history = train_model(
        model, train_loader, val_loader, device,
        learning_rate=args.learning_rate, train_epochs=args.train_epochs,
        patience=args.patience, alpha=alpha, exp_name=name,
    )
    test_m = evaluate(model, test_loader, device)
    test_nomix = evaluate(model, test_loader, device, bypass_mixer=True)
    perm = permutation_check(model, test_loader, device)
    result = {
        "mse": test_m["mse"],
        "mae": test_m["mae"],
        "mse_nomixer": test_nomix["mse"],
        "mae_nomixer": test_nomix["mae"],
        "perm_max_abs_diff": perm,
        "best_val_mse": best_val,
        "params": n_params,
        "history": history,
    }
    config = {
        "dataset": args.dataset,
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "seed": args.seed,
        "d_model": args.d_model,
        "k_in": args.k_in,
        "k_out": args.k_out,
        "dropout": args.dropout,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "train_epochs": args.train_epochs,
        "patience": args.patience,
        "loss_alpha": alpha,
        "ablation": ablation,
        "mixer_type": mixer_type,
        "n_channels": int(train_set.n_channels),
        "channel_ids": list(map(int, channel_ids)) if channel_ids is not None else "all",
    }
    row = {"exp_name": name, **{k: v for k, v in config.items() if k != "channel_ids"},
           "channel_ids": args.channel_ids if getattr(args, "channel_ids", "") else "all",
           "mse": result["mse"], "mae": result["mae"],
           "mse_nomixer": result["mse_nomixer"], "mae_nomixer": result["mae_nomixer"],
           "perm_max_abs_diff": perm, "best_val_mse": best_val, "params": n_params,
           "device": str(device)}
    append_csv(out_dir / "summary.csv", row)
    torch.save(model.state_dict(), out_dir / f"{name}.pt")
    write_json(out_dir / f"{name}.json", {"config": config, "result": result})
    if save_predictions:
        p, t = collect_predictions(model, test_loader, device)
        np.savez_compressed(out_dir / f"{name}_testpred.npz", pred=p.astype(np.float16), true=t.astype(np.float16))
    print(json.dumps({k: v for k, v in row.items()}, indent=2, default=str), flush=True)
    return row
