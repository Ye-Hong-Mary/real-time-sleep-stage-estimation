"""Hand-crafted features on the aligned 30 s epochs, using the existing extractor unchanged.

For each subject this:
  - reads the raw CSV and keeps the same span the converter used (meta/<sid>.json: P removed,
    grid offset applied), so epoch e here is epoch e in epochs_30s/<sid>.csv
  - applies the same column mapping and NaN handling as src/feature_extraction_apnea.process_one_subject
  - calls src/feature_extraction_apnea.extract_full_multimodal with epoch_sec=30 and the band-power
    look-back set to 0 (EXTENDED_EPOCH_SEC), so history enters only through explicit lags later
  - joins the converter's majority labels and purity, and reports how often the extractor's own
    first-sample label disagrees with them (should be ~0 on an aligned grid)

Output: <out_dir>/<sid>.csv, one row per 30 s epoch.

  python fm_eval/features_30s.py --raw_dir /gscratch/scrubbed/yehong/dreamt/data_100Hz \
      --conv_dir /gscratch/stf/yehong/dreamt_sleepfm --out_dir /gscratch/stf/yehong/dreamt_features_30s --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import types
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EPOCH_S = 30
FS = 100


def load_extractor():
    """Import src/feature_extraction_apnea.py without needing config/ to load every YAML it lists."""
    if "config" not in sys.modules:
        stub = types.ModuleType("config")
        stub.dir_config = types.SimpleNamespace(data=types.SimpleNamespace(compiled=".", processed="."))
        sys.modules["config"] = stub
    sys.path.insert(0, str(REPO / "src"))
    import feature_extraction_apnea as fe

    fe.EXTENDED_EPOCH_SEC = 0  # band power over the epoch itself; no look-back
    return fe


def process(csv_path: str, conv_dir: str, out_dir: str) -> str:
    import warnings

    warnings.filterwarnings("ignore")
    fe = load_extractor()
    sid = Path(csv_path).stem.split("_")[0]
    out_path = Path(out_dir) / f"{sid}.csv"
    if out_path.exists():
        return f"{sid} skipped (exists)"
    meta_path = Path(conv_dir) / "meta" / f"{sid}.json"
    lab_path = Path(conv_dir) / "epochs_30s" / f"{sid}.csv"
    if not meta_path.exists() or not lab_path.exists():
        return f"{sid} skipped (not converted)"
    meta = json.loads(meta_path.read_text())

    df_original = pd.read_csv(csv_path)
    df_original.columns = df_original.columns.str.lower().str.replace(" ", "")
    df_original = df_original.iloc[meta["psg_start_row"]:meta["psg_stop_row"]].reset_index(drop=True)

    # same mapping and NaN handling as process_one_subject
    df = pd.DataFrame()
    for old_var, new_var in fe.vars_to_consider.items():
        if old_var in df_original.columns:
            df[new_var] = df_original[old_var]
    for col in [c for c, n in df.isnull().sum().items() if n > 0]:
        df[col] = df[col].notna().astype(int)
    signals = [s for s in fe.vars_to_consider.values() if s not in {
        "timestamp", "sleep_stage", "apnea_obstructive", "apnea_central", "apnea_hypopnea", "apnea_mixed"}]
    df["sleep_stage"] = df["sleep_stage"].astype("category")

    feats = fe.extract_full_multimodal(df, signals=signals, epoch_sec=EPOCH_S, fs=FS)
    feats = feats.rename(columns={"epoch_id": "epoch", "sleep_stage": "stage_first_sample"})

    lab = pd.read_csv(lab_path)
    merged = lab.merge(feats, on="epoch", how="inner")
    mismatch = float((merged["stage_first_sample"].astype(str) != merged["stage"].astype(str)).mean())
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path.with_suffix(".csv.tmp"), index=False)
    os.replace(out_path.with_suffix(".csv.tmp"), out_path)
    return f"{sid} done ({len(merged)} epochs, first-sample vs majority label mismatch {mismatch:.3f})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--conv_dir", required=True, help="--out_dir of convert_dreamt_to_hdf5.py (meta/, epochs_30s/)")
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
