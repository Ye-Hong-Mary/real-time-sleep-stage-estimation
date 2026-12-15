"""LightGBM on 30 s hand-crafted features: channels x metadata x history ablation.

Grid (16 fits):
  channels  psg | psg+wearable   (wearable = features from the E4: bvp_, ibi_, eda_, temp_, hr_, acc_)
  metadata  without | with       (feature_metadata_cols from config/sleep-model.yaml; mean_sao2 is
                                  computed from the same night, so "with" counts as offline)
  history   none | 1-2 | 1-4 | 1-10 past epochs (lags of the lag features, computed within subject)
Each fit is scored three ways: raw predictions, causal mode filter (current + 2 past epochs,
real-time OK) and centered mode filter (1 past + 1 future epoch, offline only).

Optional --subject_norm night|causal z-scores every feature within each subject's night (metadata
excluded) before lags are built; use a separate --out_dir per mode so tuning reruns for it.

Same epochs for every fit: epochs without a valid label are dropped; early epochs whose lags fall
before the start of the night keep NaN lags (LightGBM handles them), so no rows are lost to history.
Hyperparameters: tuned once for the 30 s setup with the same Optuna objective and search space as
notebook 2.1 (TPE seed 42, median pruner, 4-fold GroupKFold over TRAINING subjects only, balanced
weights, macro-F1), on the reference configuration psg+wearable / no metadata / no history. Saved to
<out_dir>/tuned_params.json and reused by all 16 fits (and by re-runs; delete the file to retune).
Needs: pip install --no-compile optuna
Compare configurations on validation (printed); test scores are saved in results.csv for reporting the
configurations chosen on validation, not for choosing between them.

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


def tune_params(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_trials: int, n_jobs: int) -> tuple[dict, float]:
    """Same objective and search space as objective_lgb in notebooks/2.1-sleepstage_basemodels.ipynb."""
    import optuna
    from sklearn.model_selection import GroupKFold

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 300, 900),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 16, 96),
            "max_depth": trial.suggest_categorical("max_depth", [-1, 3, 4, 5, 6, 8]),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
            "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 1.0),
        }
        scores = []
        for fold, (a, b) in enumerate(GroupKFold(n_splits=4).split(X, y, groups), start=1):
            m = LGBMClassifier(objective="multiclass", num_class=5, random_state=42, n_jobs=n_jobs, verbosity=-1, **params)
            m.fit(X[a], y[a], sample_weight=compute_sample_weight("balanced", y[a]))
            scores.append(f1_score(y[b], m.predict(X[b]), average="macro"))
            trial.report(float(np.mean(scores)), step=fold)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=2))
    study.optimize(objective, n_trials=n_trials,
                   callbacks=[lambda st, t: print(f"  trial {t.number:2d} {t.state.name:8s} "
                                                  f"CV macro-F1 {t.value if t.value is not None else float('nan'):.4f} "
                                                  f"(best {st.best_value:.4f})", flush=True)])
    return study.best_params, float(study.best_value)


KEEP_RAW = {"none": (), "eeg_eog": ("eeg_", "eog_")}  # feature prefixes left un-normalized per night


def subject_normalize(df: pd.DataFrame, cols: list[str], mode: str, keep_raw: str = "none") -> pd.DataFrame:
    """Z-score each feature within each subject's night.
    night  : whole-night mean/std (uses future epochs: offline only)
    causal : running mean/std over the epochs so far, current included (real-time compatible);
             the first epoch of a night, with no spread yet, becomes 0"""
    cols = [c for c in cols if not c.startswith(KEEP_RAW[keep_raw])]  # e.g. keep EEG/EOG absolute amplitude
    if mode == "none" or not cols:
        return df
    df = df.copy()
    order = df.sort_values(["sid", "epoch"]).index
    g = df.loc[order].groupby("sid", sort=False)[cols]
    if mode == "night":
        mu, sd = g.transform("mean"), g.transform("std")
    elif mode == "causal":
        mu = g.expanding().mean().reset_index(level=0, drop=True)
        sd = g.expanding().std().reset_index(level=0, drop=True)
    else:
        raise ValueError(mode)
    mu, sd = mu.reindex(df.index), sd.reindex(df.index)
    sd = sd.where(sd > 0).fillna(1.0)
    df[cols] = (df[cols] - mu) / sd
    return df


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
    ap.add_argument("--tune_trials", type=int, default=50, help="Optuna trials (notebook 2.1 used 50)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--min_purity", type=float, default=0.0)
    ap.add_argument("--subject_norm", default="none", choices=["none", "night", "causal"],
                    help="z-score features within each night: whole night (offline) or running (real-time)")
    ap.add_argument("--norm_keep_raw", default="none", choices=list(KEEP_RAW),
                    help="eeg_eog: leave every eeg_*/eog_* feature (spectral and amplitude) un-normalized")
    ap.add_argument("--n_jobs", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path(args.config).read_text())
    meta_cols = list(cfg["data"]["feature_metadata_cols"])
    sid_col = cfg["data"].get("subject_col_meta", "sid")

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
    df = subject_normalize(df, feat_all, args.subject_norm, args.norm_keep_raw)  # before lags, so lags are too
    n_norm = 0 if args.subject_norm == "none" else sum(not c.startswith(KEEP_RAW[args.norm_keep_raw]) for c in feat_all)
    print(f"subject normalization: {args.subject_norm}, kept raw: {args.norm_keep_raw} "
          f"({n_norm} of {len(feat_all)} features normalized)", flush=True)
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

    # tune once on the reference configuration, training subjects only
    tuned_path = out_dir / "tuned_params.json"
    if tuned_path.exists():
        tuned = json.loads(tuned_path.read_text())
        print(f"reusing tuned hyperparameters from {tuned_path} (CV macro-F1 {tuned['cv_macro_f1']:.4f})", flush=True)
    else:
        tr = part["train"]
        X_ref = df.loc[tr, feat_by_channels["psg+wearable"]].to_numpy(dtype=np.float32)
        print(f"tuning on psg+wearable / no metadata / no history: {args.tune_trials} trials, "
              f"4-fold GroupKFold over {len(set(sids[tr]))} training subjects", flush=True)
        best_params, best_cv = tune_params(X_ref, y[tr], sids[tr], args.tune_trials, args.n_jobs)
        tuned = {"reference": "psg+wearable, no metadata, no history", "cv_macro_f1": best_cv, "params": best_params}
        tuned_path.write_text(json.dumps(tuned, indent=2))
        print(f"best CV macro-F1 {best_cv:.4f}  params {best_params}", flush=True)
    params = tuned["params"]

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
            if split_name == "test":  # saved for final reporting only
                preds.append(pd.DataFrame({**{k: v for k, v in run.items() if k != "n_features"},
                                           "sid": sids[m], "epoch": d.loc[m, "epoch"].to_numpy(),
                                           "y_true": y[m], "y_pred": raw}))
        v = rows[-6]  # validation, no smoothing
        print(f"{channels:>13} meta={str(with_meta):5} history={hist:>4} | val macro-F1 {v['macro_f1']:.4f} "
              f"kappa {v['kappa']:.4f} N1 {v['f1_N1']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(out_dir / "results.csv", index=False)  # save as we go

    pd.concat(preds).to_csv(out_dir / "test_predictions.csv", index=False)
    res = pd.DataFrame(rows)
    for sm in ("none", "causal_k3", "centered_k3"):
        table = res[(res.split == "val") & (res.smoothing == sm)].pivot_table(
            index=["channels", "metadata"], columns="history", values="macro_f1")[list(HISTORY)]
        print(f"\nValidation macro-F1, smoothing={sm} (rows: channels x metadata, columns: history)\n", table.round(4))
    print("\nTest scores are in results.csv (split == 'test'): read them only for configurations chosen on validation.")
    print(f"\nsaved {out_dir / 'results.csv'}")


if __name__ == "__main__":
    main()
