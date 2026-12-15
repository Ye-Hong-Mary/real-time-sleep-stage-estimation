"""Causal LSTM (or single-epoch MLP) on the hand-crafted 30 s features, as a twin of CNN-LSTM.

Same as train_raw_nn.py except the per-epoch vector: instead of a CNN on raw signal, each 30 s epoch
is the hand-crafted feature vector from features_30s.py (the same feature set as lgbm_ablation.py:
psg = 205 / psg+wearable = 241 features incl. the band-power ratios; no metadata, no lags; the LSTM
supplies the history). A small projection (Linear -> 128, ReLU, dropout) feeds the same 128-unit causal
LSTM and head, with the same chunked training, inner early stopping on held-out TRAINING subjects,
class weights, optimizer, and evaluation as train_raw_nn.py.

Optional --subject_norm night|causal: z-score each feature within each night first (see lgbm_ablation).
Preprocessing, fitted on training subjects only: per-feature median for NaN/inf (0 for a feature that is
never defined in training), then z-score, clipped to +-10.

  python fm_eval/train_feature_lstm.py --feat_dir /gscratch/stf/yehong/dreamt_features_30s \
      --split_file data/processed/splits/subject_split_seed42_ratio_64_16_20.json \
      --out_dir fm_eval/out/nn --model lstm --context 10 --channels psg
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lgbm_ablation import NON_FEATURES, WEARABLE_PREFIXES, add_ratios, subject_normalize  # noqa: E402
from train_raw_nn import fit, split_inner  # noqa: E402  (same training / evaluation)


class FeatureNet(nn.Module):
    def __init__(self, n_features: int, use_lstm: bool, hidden: int = 128, n_classes: int = 5):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Dropout(0.2))
        if use_lstm:
            self.lstm = nn.LSTM(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x):  # (B, L, F) -> (B, L, K)
        e = self.enc(x)
        if hasattr(self, "lstm"):
            e, _ = self.lstm(e)
        return self.head(e)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", required=True)
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--channels", default="psg", choices=["psg", "psg+wearable"])
    ap.add_argument("--model", default="lstm", choices=["mlp", "lstm"], help="mlp = single epoch, no context")
    ap.add_argument("--context", type=int, default=10)
    ap.add_argument("--max_passes", type=int, default=50)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch_epochs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--inner_frac", type=float, default=0.15)
    ap.add_argument("--subject_norm", default="none", choices=["none", "night", "causal"])
    ap.add_argument("--norm_keep_raw", default="none", choices=["none", "eeg_eog"],
                    help="eeg_eog: leave every eeg_*/eog_* feature un-normalized per night")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    context = args.context if args.model == "lstm" else 1
    tag = f"feat{args.model}_{args.channels}" + (f"_ctx{context}" if args.model == "lstm" else "") + \
        (f"_norm-{args.subject_norm}" if args.subject_norm != "none" else "") + \
        (f"_keep-{args.norm_keep_raw}" if args.subject_norm != "none" and args.norm_keep_raw != "none" else "")
    out_dir = Path(args.out_dir) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    df = pd.concat([pd.read_csv(p) for p in sorted(Path(args.feat_dir).glob("*.csv"))], ignore_index=True)
    df = add_ratios(df).sort_values(["sid", "epoch"]).reset_index(drop=True)
    cols = [c for c in df.columns if c not in NON_FEATURES and not c.endswith("_range")
            and pd.api.types.is_numeric_dtype(df[c])]
    if args.channels == "psg":
        cols = [c for c in cols if not c.startswith(WEARABLE_PREFIXES)]

    df = subject_normalize(df, cols, args.subject_norm, args.norm_keep_raw)  # per night, before global standardization
    split = json.loads(Path(args.split_file).read_text())
    groups = {k: set(map(str, split[f"{k}_subjects"])) for k in ("train", "val", "test")}
    X = df[cols].to_numpy(dtype=np.float64)
    X[~np.isfinite(X)] = np.nan
    tr = df["sid"].isin(groups["train"]).to_numpy()
    with np.errstate(all="ignore"):
        med = np.nanmedian(X[tr], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)  # a feature that is never defined in training becomes a constant 0
    X = np.where(np.isnan(X), med, X)
    mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
    X = np.clip((X - mu) / np.where(sd > 0, sd, 1.0), -10, 10).astype(np.float32)

    y = df["stage5"].to_numpy().astype(np.int64)  # -1 = Missing, ignored in loss and scoring
    data = {k: {} for k in groups}
    for sid, idx in df.groupby("sid").indices.items():
        for k, members in groups.items():
            if sid in members:
                data[k][sid] = (X[idx], y[idx])
    inner_sids = split_inner(data, args.inner_frac)
    print(f"[{tag}] device {device} | load {time.time() - t0:.0f}s | features {len(cols)}", flush=True)

    net = FeatureNet(len(cols), use_lstm=args.model == "lstm").to(device)
    fit(net, data, context, args, device, tag, out_dir, rng, inner_sids)


if __name__ == "__main__":
    main()
