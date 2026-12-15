"""Day 1 sanity check on raw DREAMT 100 Hz CSVs, run before re-cutting 30 s epochs.

Per subject it reports:
  - PSG span bounds: minutes dropped before (preparation period 'P', or no PSG) and after;
    minutes of PSG gaps and of leftover 'P' labels in the middle of the night
  - stage counts inside the PSG span, and labels seen in the pre-PSG span
  - NaN fraction per column inside the PSG span (feature_extraction_apnea.py turns any column
    with a NaN into a 0/1 indicator, so this shows which signals get lost)
  - 30 s grid purity: share of 30 s epochs holding a single stage label, for a grid starting
    at the PSG start and for 1 s offsets. Purity near 1.0 at offset 0 means the grid matches the scoring.

Usage:
  python fm_eval/check_data.py --raw_dir /path/to/dreamt/data_100Hz --out fm_eval/out/data_check.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dreamt_utils import FS, psg_bounds, psg_present_mask, read_subject  # noqa: E402


def grid_purity(stage: np.ndarray, t: np.ndarray, t0: float, epoch_sec: float) -> float:
    idx = np.floor((t - t0) / epoch_sec).astype(np.int64)
    ok = idx >= 0
    n_labels = pd.Series(stage[ok]).groupby(idx[ok]).nunique()
    return float((n_labels == 1).mean())


def check_subject(path: Path, epoch_sec: float) -> dict:
    df = read_subject(path)
    start, stop = psg_bounds(df)
    present = psg_present_mask(df)[start:stop]

    t = df["timestamp"].to_numpy(dtype=float)
    stage = df["sleep_stage"].to_numpy()
    t_in, s_in = t[start:stop], stage[start:stop]
    t_1hz, s_1hz = t_in[::FS], s_in[::FS]  # purity only needs ~1 Hz resolution
    offsets = np.arange(0.0, epoch_sec, 1.0)
    pur = [grid_purity(s_1hz, t_1hz, t_in[0] + o, epoch_sec) for o in offsets]

    row = {
        "sid": path.stem.split("_")[0],
        "n_rows": len(df),
        "dt_median": float(np.median(np.diff(t[:10_000]))),
        "pre_psg_min": start / FS / 60,
        "post_psg_min": (len(df) - stop) / FS / 60,
        "psg_hours": (stop - start) / FS / 3600,
        "mid_gap_min": float((~present).sum()) / FS / 60,
        "P_min_total": float((stage == "P").sum()) / FS / 60,
        "P_min_inside_span": float((stage[start:stop] == "P").sum()) / FS / 60,
        "pre_psg_labels": ",".join(sorted(set(stage[:start]))) if start else "",
        "purity_offset0": pur[0],
        "best_offset_s": float(offsets[int(np.argmax(pur))]),
        "best_purity": float(np.max(pur)),
    }
    row.update({f"n_{k}": int(v) for k, v in pd.Series(s_in).value_counts().items()})
    nan = df.iloc[start:stop].isna().mean()
    row.update({f"nan_{c}": float(v) for c, v in nan.items() if v > 0})
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True, help="DREAMT data_100Hz folder with S*_whole_df.csv files")
    ap.add_argument("--out", default="fm_eval/out/data_check.csv")
    ap.add_argument("--epoch_sec", type=float, default=30.0)
    ap.add_argument("--limit", type=int, default=None, help="check only the first N subjects")
    args = ap.parse_args()

    files = sorted(Path(args.raw_dir).glob("*.csv"))[: args.limit]
    if not files:
        raise SystemExit(f"No CSVs in {args.raw_dir}")

    rows = []
    for i, f in enumerate(files, 1):
        try:
            rows.append(check_subject(f, args.epoch_sec))
            print(f"[{i}/{len(files)}] {f.name} ok", flush=True)
        except Exception as e:  # keep going, report at the end
            rows.append({"sid": f.stem.split("_")[0], "error": repr(e)})
            print(f"[{i}/{len(files)}] {f.name} ERROR {e!r}", flush=True)

    res = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)

    print("\n=== summary ===")
    print(f"subjects: {len(res)}  errors: {res['error'].notna().sum() if 'error' in res else 0}")
    for col in ["psg_hours", "pre_psg_min", "post_psg_min", "mid_gap_min", "P_min_total", "P_min_inside_span", "dt_median",
                "purity_offset0", "best_offset_s", "best_purity"]:
        if col in res:
            print(f"{col:>15}: median {res[col].median():.3f}  min {res[col].min():.3f}  max {res[col].max():.3f}")
    if "pre_psg_labels" in res:
        print("labels seen before span start:", res["pre_psg_labels"].value_counts().to_dict())
    if "error" in res and res["error"].notna().any():
        print("errors:")
        for r in res[res["error"].notna()].itertuples():
            print(f"  {r.sid}: {r.error}")
    stage_cols = sorted(c for c in res.columns if c.startswith("n_") and c != "n_rows")
    print("stage samples inside PSG span:", {c[2:]: int(res[c].sum()) for c in stage_cols})
    nan_cols = sorted(c for c in res.columns if c.startswith("nan_"))
    if nan_cols:
        print("columns with NaNs inside PSG span -> median NaN fraction, #subjects affected:")
        for c in nan_cols:
            print(f"  {c[4:]:>20}: {res[c].median():.3f}, {res[c].notna().sum()}")
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
