"""Shared helpers for DREAMT data_100Hz files (used by check_data.py and convert_dreamt_to_hdf5.py).

PSG bounds: keep the span that is scored as sleep and recorded by the PSG:
  - drop the preparation period, labeled 'P' (EEG is already recording then, so it has to go by label)
  - drop leading/trailing stretches where the EEG/EOG channels are missing or flat
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FS = 100  # DREAMT data_100Hz sampling rate

# normalized column name -> (SleepFM modality, canonical channel name written to HDF5)
PSG_CHANNELS = {
    "c4-m1": ("BAS", "C4-M1"),
    "f4-m1": ("BAS", "F4-M1"),
    "o2-m1": ("BAS", "O2-M1"),
    "fp1-o2": ("BAS", "Fp1-O2"),
    "t3-cz": ("BAS", "T3-CZ"),
    "cz-t4": ("BAS", "CZ-T4"),
    "e1": ("BAS", "E1"),
    "e2": ("BAS", "E2"),
    "chin": ("EMG", "CHIN"),
    "lat": ("EMG", "LAT"),
    "rat": ("EMG", "RAT"),
    "ptaf": ("RESP", "PTAF"),
    "flow": ("RESP", "FLOW"),
    "thorax": ("RESP", "THORAX"),
    "abdomen": ("RESP", "ABDOMEN"),
    "snore": ("RESP", "SNORE"),
    "sao2": ("RESP", "SAO2"),
    "ecg": ("EKG", "ECG"),
}
# channels used to decide whether the PSG is recording
PSG_DETECT = ["c4-m1", "f4-m1", "o2-m1", "fp1-o2", "t3-cz", "cz-t4", "e1", "e2"]

STAGE5 = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4}  # same order as SleepFM and src/sleep_data_utils.py
STAGE4 = {"W": 0, "N1": 1, "N2": 1, "N3": 2, "R": 3}  # wake / light / deep / REM


def read_subject(path: str | Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, engine="pyarrow")
    except ImportError:  # pyarrow is faster but optional
        df = pd.read_csv(path)
    df.columns = df.columns.str.lower().str.replace(" ", "")  # same rule as feature_extraction_apnea.py
    df["sleep_stage"] = df["sleep_stage"].astype(str).str.strip()
    return df


def psg_present_mask(df: pd.DataFrame, win_s: float = 30.0, eps: float = 1e-9) -> np.ndarray:
    """Per-sample bool: True inside win_s windows where at least one EEG/EOG channel is non-NaN and not flat."""
    cols = [c for c in PSG_DETECT if c in df.columns]
    if not cols:
        raise ValueError("no EEG/EOG columns found to detect PSG recording")
    n = len(df)
    win = int(win_s * FS)
    n_win = int(np.ceil(n / win))
    present = np.zeros(n_win, dtype=bool)
    x = df[cols].to_numpy(dtype=float)
    for w in range(n_win):
        seg = x[w * win:(w + 1) * win]
        ok = np.isfinite(seg).mean(axis=0) > 0.5
        if not ok.any():
            continue
        std = np.nanstd(seg[:, ok], axis=0)
        present[w] = bool(np.any(std > eps))
    return np.repeat(present, win)[:n]


def psg_bounds(df: pd.DataFrame) -> tuple[int, int]:
    """[start, stop) row indices: first to last sample that is both not 'P' and inside PSG recording.
    Gaps in the middle of the night are kept (reported separately); any 'P' rows left in the middle
    get label -1 downstream and are dropped from training/evaluation."""
    present = psg_present_mask(df) & (df["sleep_stage"].to_numpy() != "P")
    idx = np.flatnonzero(present)
    if idx.size == 0:
        raise ValueError("no non-P samples with PSG recording")
    start, stop = int(idx[0]), int(idx[-1]) + 1
    # refine start to the first sample with a finite, changing EEG/EOG value
    cols = [c for c in PSG_DETECT if c in df.columns]
    head = df[cols].iloc[start:start + 30 * FS].to_numpy(dtype=float)
    prev = np.vstack([np.full((1, head.shape[1]), np.nan), head[:-1]])
    # finite, and either the first finite value after a gap or different from the previous sample
    changing = np.isfinite(head) & (~np.isfinite(prev) | (head != prev))
    first = np.flatnonzero(changing.any(axis=1))
    if first.size and stage_ok(df, start + int(first[0])):
        start += int(first[0])
    return start, stop


def stage_ok(df: pd.DataFrame, i: int) -> bool:
    return df["sleep_stage"].iat[i] != "P"


def window_labels(stage: np.ndarray, win_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Majority label and purity (share of samples carrying that label) per non-overlapping window."""
    n_win = len(stage) // win_samples
    labels, purity = [], []
    for w in range(n_win):
        vals, counts = np.unique(stage[w * win_samples:(w + 1) * win_samples], return_counts=True)
        k = int(np.argmax(counts))
        labels.append(vals[k])
        purity.append(counts[k] / win_samples)
    return np.asarray(labels), np.asarray(purity)
