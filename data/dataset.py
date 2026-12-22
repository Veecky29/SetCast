"""Benchmark datasets for SetCast with chronological splits and train-only scaling.

Splits follow the standard long-term forecasting protocol:
  ETT hourly (ETTh1, ETTh2)   : 12 / 4 / 4 months = 6:2:2
  ETT 15-minute (ETTm1, ETTm2): 12 / 4 / 4 months = 6:2:2
  Electricity, Exchange, Weather: 7:1:2 by number of rows
Each variable is standardized with a StandardScaler fitted on the training split only.
"""
from __future__ import annotations

import os
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Electricity", "Exchange", "Weather"]

DATASET_META = {
    "ETTh1": {"subdir": "ETT-small", "file": "ETTh1.csv", "kind": "ett_h"},
    "ETTh2": {"subdir": "ETT-small", "file": "ETTh2.csv", "kind": "ett_h"},
    "ETTm1": {"subdir": "ETT-small", "file": "ETTm1.csv", "kind": "ett_m"},
    "ETTm2": {"subdir": "ETT-small", "file": "ETTm2.csv", "kind": "ett_m"},
    "Weather": {"subdir": "weather", "file": "weather.csv", "kind": "custom"},
    "Electricity": {"subdir": "electricity", "file": "electricity.csv", "kind": "custom"},
    "Exchange": {"subdir": "exchange_rate", "file": "exchange_rate.csv", "kind": "custom"},
}


def dataset_path(root_path: str, dataset: str) -> str:
    meta = DATASET_META[dataset]
    return os.path.join(root_path, meta["subdir"], meta["file"])


def _borders_ett_hour(seq_len: int):
    border1s = [0, 12 * 30 * 24 - seq_len, 12 * 30 * 24 + 4 * 30 * 24 - seq_len]
    border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
    return border1s, border2s


def _borders_ett_minute(seq_len: int):
    border1s = [0, 12 * 30 * 24 * 4 - seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - seq_len]
    border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
    return border1s, border2s


def _borders_custom(n_rows: int, seq_len: int):
    num_train = int(n_rows * 0.7)
    num_test = int(n_rows * 0.2)
    num_vali = n_rows - num_train - num_test
    border1s = [0, num_train - seq_len, n_rows - num_test - seq_len]
    border2s = [num_train, num_train + num_vali, n_rows]
    return border1s, border2s


class ForecastingDataset(Dataset):
    """Sliding windows (lookback, future) from one chronological split."""

    def __init__(
        self,
        root_path: str,
        dataset: str,
        flag: str = "train",
        seq_len: int = 96,
        pred_len: int = 96,
        scale: bool = True,
        channel_ids: Optional[Sequence[int]] = None,
    ):
        assert flag in ("train", "val", "test")
        assert dataset in DATASET_META, f"Unknown dataset {dataset}"
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.flag = flag
        self.set_type = {"train": 0, "val": 1, "test": 2}[flag]
        self.scale = scale
        kind = DATASET_META[dataset]["kind"]
        self._read(dataset_path(root_path, dataset), kind, channel_ids)

    def _read(self, path: str, kind: str, channel_ids: Optional[Sequence[int]]):
        df_raw = pd.read_csv(path)
        cols = list(df_raw.columns)
        if cols[0].lower() in ("date", "datetime", "time"):
            value_cols = cols[1:]
        else:
            value_cols = cols
        df_data = df_raw[value_cols]
        self.n_channels_full = df_data.shape[1]
        if channel_ids is not None:
            channel_ids = list(channel_ids)
            df_data = df_data.iloc[:, channel_ids]
            self.channel_ids = np.asarray(channel_ids, dtype=np.int64)
        else:
            self.channel_ids = np.arange(self.n_channels_full, dtype=np.int64)

        n_rows = len(df_data)
        if kind == "ett_h":
            border1s, border2s = _borders_ett_hour(self.seq_len)
        elif kind == "ett_m":
            border1s, border2s = _borders_ett_minute(self.seq_len)
        else:
            border1s, border2s = _borders_custom(n_rows, self.seq_len)

        self.scaler = StandardScaler()
        if self.scale:
            train_data = df_data[border1s[0] : border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values.astype(np.float32)

        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
        self.data_x = data[border1:border2].astype(np.float32)
        self.data_y = self.data_x

    @property
    def n_channels(self) -> int:
        return self.data_x.shape[1]

    def __len__(self) -> int:
        return max(len(self.data_x) - self.seq_len - self.pred_len + 1, 0)

    def __getitem__(self, index: int):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end
        r_end = r_begin + self.pred_len
        return self.data_x[s_begin:s_end], self.data_y[r_begin:r_end]


def make_channel_split(
    n_channels: int,
    holdout_frac: float = 0.2,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split channel indices into (seen, unseen) for variable sensor-set experiments."""
    rng = np.random.RandomState(seed)
    ids = np.arange(n_channels)
    rng.shuffle(ids)
    n_unseen = max(1, int(round(n_channels * holdout_frac)))
    unseen = np.sort(ids[:n_unseen])
    seen = np.sort(ids[n_unseen:])
    return seen, unseen


def get_enc_in(root_path: str, dataset: str) -> int:
    """Number of variables in a dataset file."""
    df = pd.read_csv(dataset_path(root_path, dataset), nrows=2)
    cols = list(df.columns)
    if cols[0].lower() in ("date", "datetime", "time"):
        return len(cols) - 1
    return len(cols)


def build_loaders(
    root_path: str,
    dataset: str,
    seq_len: int = 96,
    pred_len: int = 96,
    batch_size: int = 32,
    num_workers: int = 0,
    channel_ids: Optional[Sequence[int]] = None,
):
    """Train (shuffled, drop_last), validation and test loaders."""
    common = dict(
        root_path=root_path,
        dataset=dataset,
        seq_len=seq_len,
        pred_len=pred_len,
        channel_ids=channel_ids,
    )
    train_set = ForecastingDataset(flag="train", **common)
    val_set = ForecastingDataset(flag="val", **common)
    test_set = ForecastingDataset(flag="test", **common)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, drop_last=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, drop_last=False)
    return train_set, val_set, test_set, train_loader, val_loader, test_loader
