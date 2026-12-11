"""Convert DREAMT data_100Hz CSVs into SleepFM's HDF5 input format.

Signal processing is SleepFM's own (sleepfm/preprocessing/preprocessing.py, EDFToHDF5Converter):
resample_signals() low-passes only when the source rate is above the target (not the case here,
100 Hz -> 128 Hz), linearly interpolates to 128 Hz and z-scores each channel over the night;
save_to_hdf5() writes one float16 dataset per channel.

What this script adds for DREAMT:
  - keeps only the PSG span (drops the preparation period, which is labeled W from v2.1 on)
  - shifts the start onto the scoring grid, per subject, using the offsets check_data.py found
    (--offsets_csv), or one global --offset_s
  - fills short NaN gaps by linear interpolation before resampling (SleepFM's resample_signals
    silently drops a channel that ends up NaN, which would misalign channel names)
  - calls resample_signals one channel at a time so names stay aligned
  - writes labels: 5 s rows in SleepFM's label CSV format (for the staging model, run 1b) and a
    30 s epoch table (for our probes)

Outputs under --out_dir:
  dreamt/<sid>.hdf5         SleepFM input (one dataset per PSG channel, 128 Hz)
  labels_5s/<sid>.csv       Start,Stop,StageName,StageNumber,EmbeddingNumber (StageNumber -1 = Missing)
  epochs_30s/<sid>.csv      sid,epoch,t_start_s,stage,stage5,stage4,purity
  meta/<sid>.json           PSG bounds, channels per modality, NaN fractions

Run inside the SleepFM conda env (env.yml from the sleepfm-clinical repo):
  python fm_eval/convert_dreamt_to_hdf5.py --raw_dir <DREAMT>/data_100Hz \
      --out_dir /gscratch/stf/$USER/dreamt_sleepfm --sleepfm_dir /gscratch/stf/$USER/sleepfm-clinical \
      --offsets_csv fm_eval/out/data_check.csv
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dreamt_utils import FS, PSG_CHANNELS, STAGE4, STAGE5, psg_bounds, read_subject, window_labels  # noqa: E402

TARGET_FS = 128
TOKEN_S = 5    # SleepFM embedding resolution
EPOCH_S = 30   # scoring epoch


def load_sleepfm_converter(sleepfm_dir: Path, out_dir: Path):
    sys.path.insert(0, str(sleepfm_dir / "sleepfm" / "preprocessing"))
    from preprocessing import EDFToHDF5Converter  # SleepFM's own preprocessing class

    # root_dir is only globbed for EDFs, which we don't use
    return EDFToHDF5Converter(root_dir=tempfile.mkdtemp(), target_dir=str(out_dir), resample_rate=TARGET_FS)


def convert_subject(path: Path, out_dir: Path, conv, offset_s: float) -> str:
    sid = path.stem.split("_")[0]
    h5_path = out_dir / "dreamt" / f"{sid}.hdf5"
    if h5_path.exists():
        return f"{sid} skipped (exists)"

    df = read_subject(path)
    start, stop = psg_bounds(df)
    start += int(round(offset_s * FS))
    df = df.iloc[start:stop].reset_index(drop=True)

    signals, names, modalities, nan_frac, dropped = [], [], {}, {}, []
    for col, (modality, name) in PSG_CHANNELS.items():
        if col not in df.columns:
            continue
        x = pd.to_numeric(df[col], errors="coerce")
        nan_frac[name] = float(x.isna().mean())
        if x.notna().sum() < FS * 60:  # under a minute of data: drop the channel
            dropped.append(name)
            continue
        x = x.interpolate(limit_direction="both").to_numpy(dtype=float)
        signals.append(conv.resample_signals([x], np.array([float(FS)]))[0])
        names.append(name)
        modalities.setdefault(modality, []).append(name)

    missing_modalities = sorted({"BAS", "RESP", "EKG", "EMG"} - set(modalities))
    if missing_modalities:
        # SleepFM's data loader skips any file lacking a modality, so flag it loudly
        print(f"WARNING {sid}: no channels for {missing_modalities}; SleepFM will skip this subject", flush=True)

    # write HDF5 atomically so a preempted job never leaves a half-written file
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = h5_path.with_suffix(".hdf5.tmp")
    conv.save_to_hdf5(signals, names, [], [], str(tmp))
    os.replace(tmp, h5_path)

    stage = df["sleep_stage"].to_numpy()

    # 5 s labels, one row per SleepFM embedding
    lab5, _ = window_labels(stage, TOKEN_S * FS)
    k = np.arange(len(lab5))
    (out_dir / "labels_5s").mkdir(exist_ok=True)
    pd.DataFrame({
        "Start": k * TOKEN_S,
        "Stop": (k + 1) * TOKEN_S,
        "StageName": lab5,
        "StageNumber": [STAGE5.get(s, -1) for s in lab5],
        "EmbeddingNumber": k,
    }).to_csv(out_dir / "labels_5s" / f"{sid}.csv", index=False)

    # 30 s epoch table
    lab30, pur30 = window_labels(stage, EPOCH_S * FS)
    e = np.arange(len(lab30))
    (out_dir / "epochs_30s").mkdir(exist_ok=True)
    pd.DataFrame({
        "sid": sid,
        "epoch": e,
        "t_start_s": e * EPOCH_S,
        "stage": lab30,
        "stage5": [STAGE5.get(s, -1) for s in lab30],
        "stage4": [STAGE4.get(s, -1) for s in lab30],
        "purity": pur30,
    }).to_csv(out_dir / "epochs_30s" / f"{sid}.csv", index=False)

    (out_dir / "meta").mkdir(exist_ok=True)
    meta = {
        "sid": sid,
        "psg_start_row": int(start),
        "psg_stop_row": int(stop),
        "offset_s": offset_s,
        "n_samples_128hz": int(len(signals[0])) if signals else 0,
        "channels": modalities,
        "dropped_channels": dropped,
        "nan_fraction": nan_frac,
        "missing_modalities": missing_modalities,
    }
    (out_dir / "meta" / f"{sid}.json").write_text(json.dumps(meta, indent=2))
    return f"{sid} done ({len(names)} channels, {(stop - start) / FS / 3600:.2f} h)"


def load_offsets(path: str | None, min_gain: float) -> dict[str, float]:
    """Per-subject grid offset from check_data.py: use best_offset_s only when it raises
    30 s label purity by more than min_gain over offset 0."""
    if not path:
        return {}
    chk = pd.read_csv(path)
    chk = chk[chk["best_offset_s"].notna()]
    gain = chk["best_purity"] - chk["purity_offset0"]
    return {r.sid: (float(r.best_offset_s) if g > min_gain else 0.0) for r, g in zip(chk.itertuples(), gain)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--sleepfm_dir", required=True, help="clone of github.com/zou-group/sleepfm-clinical")
    ap.add_argument("--offset_s", type=float, default=0.0, help="global shift onto the scoring grid (seconds)")
    ap.add_argument("--offsets_csv", default=None, help="check_data.py output; per-subject offsets override --offset_s")
    ap.add_argument("--min_purity_gain", type=float, default=0.01, help="only shift a subject if purity improves by more than this")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conv = load_sleepfm_converter(Path(args.sleepfm_dir), out_dir)

    offsets = load_offsets(args.offsets_csv, args.min_purity_gain)
    files = sorted(Path(args.raw_dir).glob("*.csv"))[: args.limit]
    for i, f in enumerate(files, 1):
        try:
            off = offsets.get(f.stem.split("_")[0], args.offset_s)
            print(f"[{i}/{len(files)}] {convert_subject(f, out_dir, conv, off)} offset={off:g}s", flush=True)
        except Exception as e:
            print(f"[{i}/{len(files)}] {f.name} ERROR {e!r}", flush=True)


if __name__ == "__main__":
    main()
