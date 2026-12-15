"""LightGBM on 30 s hand-crafted features: channels x metadata x history ablation.

Grid (16 fits):
  channels  psg | psg+wearable   (wearable = features from the E4: bvp_, ibi_, eda_, temp_, hr_, acc_)
  metadata  without | with       (feature_metadata_cols from config/sleep-model.yaml; mean_sao2 is
                                  computed from the same night, so "with" counts as offline)
  history   none | 1-2 | 1-4 | 1-10 past epochs (lags of the lag features, computed within subject)
Each fit is scored three ways: raw predictions, causal mode filter (current + 2 past epochs,
real-time OK) and centered mode filter (1 past + 1 future epoch, offline only).

Same epochs for every fit: epochs without a valid label are dropped; early epochs whose lags fall
before the start of the night keep NaN lags (LightGBM handles them), so no rows are lost to history.
Hyperparameters: the tuned LightGBM params in models/lgb_featured/metadata.json, class-balanced weights,
trained on train subjects, scored on val and test subjects.

  python fm_eval/lgbm_ablation.py --feat_dir /gscratch/stf/yehong/dreamt_features_30s \
      --split_file data/processed/splits/subject_split_seed42_ratio_64_16_20.json \
      --metadata_csv data/processed/participant_info_preprocessed.csv --out_dir fm_eval/out/lgbm_30s
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

REPO = Path(__file__).resolve().parents[1]
STAGES = ["W", "N1", "N2", "N3", "R"]
WEARABLE_PREFIXES = ("bvp_", "ibi_", "eda_", "temp_", "hr_", "acc_")
NON_FEATURES = {"sid", "epoch", "t_start_s", "stage", "stage5", "stage4", "purity", "epoch_start", "epoch_end",
                "stage_first_sample", "sleep_stage_transition", "sleep_stage_trans_prop",
                "apnea_obstructive", "apnea_central", "apnea_hypopnea", "apnea_mixed"}
RATIO_CHANNELS = ["eeg_c4", "eeg_f4", "eeg_o2", "eeg_fp1", "eeg_t3", "eeg_cz"]
LAG_FEATURES = ["eeg_c4_bp_delta", "eeg_o2_bp_theta", "eog_e2_bp_slow", "eeg_cz_bp_delta",
                "eeg_cz_bp_high_gamma", "hr_mean", "temp_mean"]  # same list as notebooks 2.1 / 2.3
HISTORY = {"none": (), "1-2": (1, 2), "1-4": (1, 2, 3, 4), "1-10": tuple(range(1, 11))}


def add_ratios(df: pd.DataFrame, eps: float = 1e-6) -> pd.DataFrame:
    """Same relative band powers and ratios as SleepFeaturePipeline._add_ratios."""
    new = {}
    for ch in RATIO_CHANNELS:
        if f"{ch}_bp_delta" not in df:
            continue
        d, t, a, s, b = (df[f"{ch}_bp_{k}"] for k in ("delta", "theta", "alpha", "sigma", "beta"))
        tot = d + t + a + s + b
        new.update({
            f"{ch}_bp_delta_rel": d / (tot + eps), f"{ch}_bp_theta_rel": t / (tot + eps),
            f"{ch}_bp_alpha_rel": a / (tot + eps), f"{ch}_bp_sigma_rel": s / (tot + eps),
            f"{ch}_bp_beta_rel": b / (tot + eps), f"{ch}_bp_delta_over_theta": d / (t + eps),
            f"{ch}_bp_delta_over_alpha": d / (a + eps), f"{ch}_bp_theta_over_alpha": t / (a + eps),
            f"{ch}_bp_sigma_over_delta": s / (d + eps),
        })
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def add_lags(df: pd.DataFrame, cols: list[str], lags: tuple[int, ...]) -> tuple[pd.DataFrame, list[str]]:
    """Lags within each subject, ordered by epoch, so no value crosses into another night."""
    if not lags:
        return df, []
    g = df.sort_values(["sid", "epoch"]).groupby("sid", sort=False)
    new = {f"{c}_lag{k}": g[c].shift(k) for c in cols for k in lags}
    out = pd.DataFrame(new).reindex(df.index)
    return pd.concat([df, out], axis=1), list(new)


def mode_filter(y: np.ndarray, past: int, future: int) -> np.ndarray:
    """Most common label in [i-past, i+future]; ties keep the current label."""
    out = y.copy()
    for i in range(len(y)):
        win = y[max(0, i - past): i + future + 1]
        cnt = Counter(win.tolist())
        top = max(cnt.values())
        out[i] = y[i] if cnt[y[i]] == top else max(cnt, key=cnt.get)
    return out


def smooth_by_subject(pred: np.ndarray, sids: np.ndarray, past: int, future: int) -> np.ndarray:
    out = pred.copy()
    for s in np.unique(sids):
        m = sids == s
        out[m] = mode_filter(pred[m], past, future)
    return out


def score(y, p) -> dict:
    f1s = f1_score(y, p, average=None, labels=range(5))
    return {"macro_f1": f1_score(y, p, average="macro", labels=range(5)), "kappa": cohen_kappa_score(y, p),
            "accuracy": accuracy_score(y, p), **{f"f1_{s}": v for s, v in zip(STAGES, f1s)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", required=True, help="output of features_30s.py")
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--metadata_csv", required=True, help="processed participant info with the metadata columns")
    ap.add_argument("--config", default=str(REPO / "config" / "sleep-model.yaml"))
    ap.add_argument("--lgb_params", default=str(REPO / "models" / "lgb_featured" / "metadata.json"))
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--min_purity", type=float, default=0.0)
    ap.add_argument("--n_jobs", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path(args.config).read_text())
    meta_cols = list(cfg["data"]["feature_metadata_cols"])
    sid_col = cfg["data"].get("subject_col_meta", "sid")
    params = json.loads(Path(args.lgb_params).read_text())["best_params"]

    df = pd.concat([pd.read_csv(p) for p in sorted(Path(args.feat_dir).glob("*.csv"))], ignore_index=True)
    df = df[(df["stage5"] >= 0) & (df["purity"] >= args.min_purity)].reset_index(drop=True)
    df = add_ratios(df)

    meta = pd.read_csv(args.metadata_csv)
    meta[sid_col] = meta[sid_col].astype(str)
    missing_meta = [c for c in meta_cols if c not in meta.columns]
    if missing_meta:
        raise SystemExit(f"metadata columns not in {args.metadata_csv}: {missing_meta}")
    df = df.merge(meta[[sid_col] + meta_cols].rename(columns={sid_col: "sid"}), on="sid", how="left")

    feat_all = [c for c in df.columns if c not in NON_FEATURES and c not in meta_cols
                and not c.endswith("_range") and pd.api.types.is_numeric_dtype(df[c])]
    feat_by_channels = {
        "psg": [c for c in feat_all if not c.startswith(WEARABLE_PREFIXES)],
        "psg+wearable": feat_all,
    }

    split = json.loads(Path(args.split_file).read_text())
    part = {k: df["sid"].isin(set(map(str, split[f"{k}_subjects"]))).to_numpy() for k in ("train", "val", "test")}
    y = df["stage5"].to_numpy().astype(int)
    sids = df["sid"].to_numpy()
    print(f"epochs train {part['train'].sum()}  val {part['val'].sum()}  test {part['test'].sum()}  "
          f"| features psg {len(feat_by_channels['psg'])}, psg+wearable {len(feat_all)}, metadata {len(meta_cols)}",
          flush=True)

    rows, preds = [], []
    for channels, with_meta, hist in itertools.product(feat_by_channels, [False, True], HISTORY):
        lag_src = [c for c in LAG_FEATURES if c in feat_by_channels[channels]]
        d, lag_cols = add_lags(df, lag_src, HISTORY[hist])
        cols = feat_by_channels[channels] + lag_cols + (meta_cols if with_meta else [])
        X = d[cols].to_numpy(dtype=np.float32)
        clf = LGBMClassifier(objective="multiclass", num_class=5, random_state=42, n_jobs=args.n_jobs,
                             verbosity=-1, **params)
        tr = part["train"]
        clf.fit(X[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
        run = {"channels": channels, "metadata": with_meta, "history": hist, "n_features": len(cols)}
        for split_name in ("val", "test"):
            m = part[split_name]
            raw = clf.predict(X[m])
            variants = {
                "none": raw,
                "causal_k3": smooth_by_subject(raw, sids[m], past=2, future=0),
                "centered_k3": smooth_by_subject(raw, sids[m], past=1, future=1),
            }
            for smoothing, p in variants.items():
                rows.append({**run, "split": split_name, "smoothing": smoothing, **score(y[m], p)})
            if split_name == "test":
                preds.append(pd.DataFrame({**{k: v for k, v in run.items() if k != "n_features"},
                                           "sid": sids[m], "epoch": d.loc[m, "epoch"].to_numpy(),
                                           "y_true": y[m], "y_pred": raw}))
        last = rows[-3]
        print(f"{channels:>13} meta={str(with_meta):5} history={hist:>4} | test macro-F1 {last['macro_f1']:.4f} "
              f"kappa {last['kappa']:.4f} N1 {last['f1_N1']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(out_dir / "results.csv", index=False)  # save as we go

    pd.concat(preds).to_csv(out_dir / "test_predictions.csv", index=False)
    res = pd.DataFrame(rows)
    table = res[(res.split == "test") & (res.smoothing == "none")].pivot_table(
        index=["channels", "metadata"], columns="history", values="macro_f1")[list(HISTORY)]
    print("\nTest macro-F1, no smoothing (rows: channels x metadata, columns: history)\n", table.round(4))
    print(f"\nsaved {out_dir / 'results.csv'}")


if __name__ == "__main__":
    main()
