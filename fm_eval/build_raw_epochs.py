"""Raw-signal 30 s epochs at 64 Hz for the CNN / CNN-LSTM models.

Per subject: same span as the converter (meta/<sid>.json: P removed, grid offset applied), so epoch e
matches epochs_30s/<sid>.csv. Each channel: NaN gaps linearly filled, resampled 100 -> 64 Hz with
scipy's polyphase filter (includes anti-aliasing), z-scored over the night, clipped to +-10 SD.
A channel that is empty for the whole night is written as zeros.

Output <out_dir>/<sid>.npz:
  psg      (n_epochs, 18, 1920) float16   channels in dreamt_utils.PSG_CHANNELS order
  wearable (n_epochs, 8, 1920)  float16   bvp, acc_x, acc_y, acc_z, eda, temp, hr, ibi
  stage5, stage4, purity        per epoch (labels -1 = Missing)

  python fm_eval/build_raw_epochs.py --raw_dir /gscratch/scrubbed/yehong/dreamt/data_100Hz \
      --conv_dir /gscratch/stf/yehong/dreamt_sleepfm --out_dir /gscratch/stf/yehong/dreamt_raw64 --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dreamt_utils import FS, PSG_CHANNELS  # noqa: E402

TARGET_FS = 64
UP, DOWN = 16, 25  # 100 Hz * 16 / 25 = 64 Hz
EPOCH_S = 30
WEARABLE = ["bvp", "acc_x", "acc_y", "acc_z", "eda", "temp", "hr", "ibi"]


def prep_channel(x: pd.Series | None, n_out: int) -> np.ndarray:
    if x is None:
        return np.zeros(n_out, dtype=np.float32)
    x = pd.to_numeric(x, errors="coerce")
    if x.notna().sum() < FS * 60:
        return np.zeros(n_out, dtype=np.float32)
    x = x.interpolate(limit_direction="both").to_numpy(dtype=np.float64)
    y = resample_poly(x, UP, DOWN)[:n_out]
    sd = y.std()
    y = (y - y.mean()) / sd if sd > 0 else y - y.mean()
    return np.clip(y, -10, 10).astype(np.float32)


def process(csv_path: str, conv_dir: str, out_dir: str) -> str:
    sid = Path(csv_path).stem.split("_")[0]
    out_path = Path(out_dir) / f"{sid}.npz"
    if out_path.exists():
        return f"{sid} skipped (exists)"
    meta_path = Path(conv_dir) / "meta" / f"{sid}.json"
    lab_path = Path(conv_dir) / "epochs_30s" / f"{sid}.csv"
    if not meta_path.exists() or not lab_path.exists():
        return f"{sid} skipped (not converted)"
    meta = json.loads(meta_path.read_text())

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.lower().str.replace(" ", "")
    df = df.iloc[meta["psg_start_row"]:meta["psg_stop_row"]].reset_index(drop=True)

    lab = pd.read_csv(lab_path)
    spe = TARGET_FS * EPOCH_S
    n_ep = min(len(lab), len(df) // (FS * EPOCH_S))
    n_out = n_ep * spe

    def stack(cols):
        sig = np.stack([prep_channel(df[c] if c in df.columns else None, n_out) for c in cols])
        return sig.reshape(len(cols), n_ep, spe).transpose(1, 0, 2).astype(np.float16)

    psg = stack(list(PSG_CHANNELS))
    wear = stack(WEARABLE)
    lab = lab.iloc[:n_ep]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez(tmp, psg=psg, wearable=wear, stage5=lab["stage5"].to_numpy(np.int8),
             stage4=lab["stage4"].to_numpy(np.int8), purity=lab["purity"].to_numpy(np.float32))
    os.replace(tmp, out_path)
    return f"{sid} done ({n_ep} epochs)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--conv_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    files = sorted(Path(args.raw_dir).glob("*.csv"))[: args.limit]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process, str(f), args.conv_dir, args.out_dir): f for f in files}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                print(f"[{i}/{len(files)}] {fut.result()}", flush=True)
            except Exception as e:
                print(f"[{i}/{len(files)}] {futs[fut].name} ERROR {e!r}", flush=True)


if __name__ == "__main__":
    main()
