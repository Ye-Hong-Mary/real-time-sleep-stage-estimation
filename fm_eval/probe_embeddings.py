"""Train heads on frozen SleepFM embeddings 

Inputs
  --emb_dir     <run_dir>/dreamt from generate_embeddings.py: one HDF5 per subject with datasets
                BAS, RESP, EKG, EMG, each (n_tokens, 128); token k covers seconds 5k..5k+5 after PSG start
  --labels_dir  epochs_30s/ from convert_dreamt_to_hdf5.py
  --split_file  your existing subject split JSON (train_subjects / val_subjects / test_subjects)

Per 30 s epoch e: mean of tokens 6e..6e+5 for each modality, concatenated (4 x 128 = 512 dims).
Epochs past the last embedded token (generate_embeddings.py skips the final partial 5 min chunk)
and epochs labeled Missing are dropped.

Protocol: hyperparameters by 4-fold subject-grouped CV inside the training subjects; validation
subjects only for comparing runs (printed); test scores saved in the results JSON for reporting the
runs chosen on validation.
  linear  standardize + multinomial logistic regression, class-balanced, C in {0.01, 0.1, 1, 10}
  lgbm    LightGBM, class-balanced; number of trees = mean early-stopping point across the CV folds
          (pip install --no-compile lightgbm)

Examples
  # run 1c (pretrained) and 1d (random weights: point --emb_dir at that run)
  python fm_eval/probe_embeddings.py --emb_dir <run_dir>/dreamt --labels_dir <labels>/epochs_30s \
      --split_file <split.json> --out_dir fm_eval/out/probe_pretrained --heads linear lgbm
  # H2: 10 random training subjects, draw 0
  ... --n_train_subjects 10 --draw 0
  # H3: brain signals only
  ... --modalities BAS
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

TOKENS_PER_EPOCH = 6  # 30 s / 5 s
CLASS_NAMES = {"stage5": ["W", "N1", "N2", "N3", "R"], "stage4": ["W", "Light", "Deep", "R"]}


def build_table(emb_dir: Path, labels_dir: Path, modalities: list[str], label_col: str, min_purity: float):
    X, y, sids, epochs, skipped = [], [], [], [], []
    for lab_path in sorted(labels_dir.glob("*.csv")):
        sid = lab_path.stem
        h5 = emb_dir / f"{sid}.hdf5"
        if not h5.exists():
            skipped.append(f"{sid}: no embeddings")
            continue
        with h5py.File(h5, "r") as f:
            missing = [m for m in modalities if m not in f]
            if missing:
                skipped.append(f"{sid}: missing {missing}")
                continue
            tokens = [f[m][:].astype(np.float32) for m in modalities]  # each (n_tokens, 128)
        n_tok = min(t.shape[0] for t in tokens)
        lab = pd.read_csv(lab_path)
        n_ep = min(len(lab), n_tok // TOKENS_PER_EPOCH)
        lab = lab.iloc[:n_ep]
        feats = np.concatenate(
            [t[: n_ep * TOKENS_PER_EPOCH].reshape(n_ep, TOKENS_PER_EPOCH, -1).mean(axis=1) for t in tokens], axis=1
        )
        keep = (lab[label_col].to_numpy() >= 0) & (lab["purity"].to_numpy() >= min_purity)
        keep &= np.isfinite(feats).all(axis=1)
        X.append(feats[keep])
        y.append(lab[label_col].to_numpy()[keep])
        sids.append(np.full(keep.sum(), sid))
        epochs.append(lab["epoch"].to_numpy()[keep])
    if not X:
        raise SystemExit("no subjects with both labels and embeddings")
    return np.concatenate(X), np.concatenate(y).astype(int), np.concatenate(sids), np.concatenate(epochs), skipped


def scores(y_true, y_pred, n_classes):
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=range(n_classes))),
        "per_class_f1": f1_score(y_true, y_pred, average=None, labels=range(n_classes)).round(4).tolist(),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion": confusion_matrix(y_true, y_pred, labels=range(n_classes)).tolist(),
    }


def fit_linear(X, y, groups, n_classes, seed, n_folds=4):
    folds = list(GroupKFold(n_splits=n_folds).split(X, y, groups))
    best = None
    for C in [0.01, 0.1, 1.0, 10.0]:
        f1s = []
        for a, b in folds:
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=seed))
            clf.fit(X[a], y[a])
            f1s.append(f1_score(y[b], clf.predict(X[b]), average="macro", labels=range(n_classes)))
        print(f"  linear C={C:<5} CV macro-F1 {np.mean(f1s):.4f} (+-{np.std(f1s):.4f})", flush=True)
        if best is None or np.mean(f1s) > best[0]:
            best = (float(np.mean(f1s)), C)
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(C=best[1], class_weight="balanced", max_iter=3000, random_state=seed))
    clf.fit(X, y)
    return clf, {"C": best[1], "cv_macro_f1": best[0]}


def fit_lgbm(X, y, groups, n_classes, seed, n_folds=4):
    import lightgbm as lgb

    kw = dict(learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
              class_weight="balanced", random_state=seed, verbose=-1)
    iters, f1s = [], []
    for a, b in GroupKFold(n_splits=n_folds).split(X, y, groups):
        clf = lgb.LGBMClassifier(n_estimators=2000, **kw)
        clf.fit(X[a], y[a], eval_set=[(X[b], y[b])], eval_sample_weight=[compute_sample_weight("balanced", y[b])],
                callbacks=[lgb.early_stopping(100, verbose=False)])
        iters.append(clf.best_iteration_)
        f1s.append(f1_score(y[b], clf.predict(X[b]), average="macro", labels=range(n_classes)))
    n_est = int(np.mean(iters))
    print(f"  lgbm trees per fold {iters} -> {n_est}; CV macro-F1 {np.mean(f1s):.4f} (+-{np.std(f1s):.4f})", flush=True)
    clf = lgb.LGBMClassifier(n_estimators=n_est, **kw)
    clf.fit(X, y)
    return clf, {"n_estimators": n_est, "cv_macro_f1": float(np.mean(f1s))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_dir", required=True)
    ap.add_argument("--labels_dir", required=True)
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--heads", nargs="+", default=["linear", "lgbm"], choices=["linear", "lgbm"])
    ap.add_argument("--modalities", nargs="+", default=["BAS", "RESP", "EKG", "EMG"])
    ap.add_argument("--label", default="stage5", choices=["stage5", "stage4"])
    ap.add_argument("--min_purity", type=float, default=0.0, help="drop epochs whose majority label covers less than this")
    ap.add_argument("--n_train_subjects", type=int, default=None, help="H2: random subset of training subjects")
    ap.add_argument("--draw", type=int, default=0, help="H2: which random subset")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_classes = len(CLASS_NAMES[args.label])

    X, y, sids, epochs, skipped = build_table(
        Path(args.emb_dir), Path(args.labels_dir), args.modalities, args.label, args.min_purity
    )
    for s in skipped:
        print("skipped", s)

    split = json.loads(Path(args.split_file).read_text())
    train_s, val_s, test_s = (set(map(str, split[k])) for k in ("train_subjects", "val_subjects", "test_subjects"))
    present = set(sids)
    if args.n_train_subjects:
        pool = sorted(train_s & present)
        rng = np.random.default_rng(1000 + args.draw)
        train_s = set(rng.choice(pool, size=min(args.n_train_subjects, len(pool)), replace=False))
    tr, va, te = (np.isin(sids, list(s)) for s in (train_s, val_s, test_s))
    unassigned = sorted(present - train_s - val_s - test_s) if not args.n_train_subjects else []
    if unassigned:
        print(f"note: {len(unassigned)} subjects with embeddings are not in the split file: {unassigned[:5]}...")
    print(f"epochs  train {tr.sum()} ({len(set(sids[tr]))} subj)  val {va.sum()} ({len(set(sids[va]))})  "
          f"test {te.sum()} ({len(set(sids[te]))})  dims {X.shape[1]}", flush=True)

    tag = f"{args.label}_{'-'.join(args.modalities)}" + (
        f"_n{args.n_train_subjects}_d{args.draw}" if args.n_train_subjects else "_all")
    results = {
        "emb_dir": args.emb_dir, "label": args.label, "modalities": args.modalities,
        "n_train_subjects": len(set(sids[tr])), "draw": args.draw if args.n_train_subjects else None,
        "class_names": CLASS_NAMES[args.label], "epochs": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
        "skipped": skipped, "heads": {},
    }
    fitters = {"linear": fit_linear, "lgbm": fit_lgbm}
    for head in args.heads:
        print(f"[{head}]", flush=True)
        model, chosen = fitters[head](X[tr], y[tr], sids[tr], n_classes, args.seed)
        pred = model.predict(X[te])
        val_scores = scores(y[va], model.predict(X[va]), n_classes)
        res = {"chosen": chosen, "val": val_scores, "test": scores(y[te], pred, n_classes)}
        results["heads"][head] = res
        print(f"  VAL macro-F1 {val_scores['macro_f1']:.4f}  kappa {val_scores['kappa']:.4f}  "
              f"per-class {dict(zip(CLASS_NAMES[args.label], val_scores['per_class_f1']))}", flush=True)
        pd.DataFrame({"sid": sids[te], "epoch": epochs[te], "y_true": y[te], "y_pred": pred}).to_csv(
            out_dir / f"pred_{head}_{tag}.csv", index=False)

    (out_dir / f"results_{tag}.json").write_text(json.dumps(results, indent=2))
    print(f"saved {out_dir / f'results_{tag}.json'} (test scores inside, for final reporting only)")


if __name__ == "__main__":
    main()
