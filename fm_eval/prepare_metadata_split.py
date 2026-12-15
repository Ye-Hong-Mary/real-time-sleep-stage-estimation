"""Rebuild the processed participant metadata and the subject split on a new machine.

Metadata: same steps as notebooks/0.1-preprocessing.ipynb (cells 5-11), except the subject column
stays "sid" (what config/sleep-model.yaml expects). Written to the config's data.metadata_csv path.
Split: src/sleep_data_utils.load_or_create_subject_split with the config's subject list, seed and
ratio. It shuffles S002..S103 with random.Random(seed), so it reproduces the split used for the
earlier results. An existing split file is reused, never overwritten.

  python fm_eval/prepare_metadata_split.py --participant_csv /gscratch/scrubbed/yehong/dreamt/participant_info.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder

REPO = Path(__file__).resolve().parents[1]

SYN2CAN = {  # copied from notebooks/0.1-preprocessing.ipynb
    "sleep apnea": "osa", "sleep apena": "osa", "osa": "osa", "h/o osa": "osa",
    "snore": "snoring", "snoring": "snoring", "snorts": "snoring", "snort": "snoring",
    "difficulty breathing": "dyspnea", "diffifulty breathing": "dyspnea", "difficulty staying asleep": "insomnia",
    "bruxism": "bruxism", "grinds teeth": "bruxism", "grind teeth": "bruxism",
    "fatigue": "fatigue", "chronic fatigue": "fatigue", "hypersomnia": "hypersomnia", "eds": "eds",
    "rbd": "rbd", "rls": "rls",
    "headache": "migraine", "morning headaches": "migraine", "migraine": "migraine",
    "none": None,
    "asthma": "asthma", "body pain": "body_pain", "gerd": "gerd", "anxiety": "anxiety", "depression": "depression",
    "dyspnea": "dyspnea", "diabetes": "diabetes", "arrhythmia": "arrhythmia", "cad": "cad",
    "hypertension": "hypertension", "mci": "mci",
}


def normalize(items, synmap):
    out = []
    for h in items if isinstance(items, list) else []:
        mapped = synmap.get(h.lower().strip(), h.lower().strip())
        if mapped is not None:
            out.append(mapped)
    return list(dict.fromkeys(out))


def build_metadata(raw: pd.DataFrame) -> pd.DataFrame:
    m = raw.copy()
    m.columns = m.columns.str.lower().str.replace(" ", "_")
    m["mean_sao2"] = m["mean_sao2"].apply(lambda r: int(str(r)[:-1]) if str(r).endswith("%") else r)
    for col in ("sleep_disorders", "medical_history"):
        m[col] = m[col].fillna("").apply(lambda x: [s.strip() for s in x.split(",")] if x else [])
    m["medical_history_norm"] = m["medical_history"].apply(lambda x: normalize(x, SYN2CAN))
    m["sleep_disorders_norm"] = m["sleep_disorders"].apply(lambda x: normalize(x, SYN2CAN))

    enc = OneHotEncoder(drop="first", sparse_output=False, dtype=int)
    g = enc.fit_transform(m[["gender"]])
    m = m.join(pd.DataFrame(g, columns=enc.get_feature_names_out(["gender"]))).drop(columns="gender")
    for col, prefix in (("sleep_disorders_norm", "sd_"), ("medical_history_norm", "med_")):
        mlb = MultiLabelBinarizer()
        ohe = mlb.fit_transform(m[col])
        m = m.join(pd.DataFrame(ohe, columns=[f"{prefix}{d.replace(' ', '_')}" for d in mlb.classes_]))
    m = m.drop(columns=["sleep_disorders_norm", "sleep_disorders", "medical_history_norm", "medical_history"])
    m["ahi_stratum"] = pd.cut(m["ahi"], bins=[-np.inf, 5, 15, 30, np.inf], labels=["normal", "mild", "moderate", "severe"])
    m.columns = m.columns.str.lower().str.replace(" ", "_")
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--participant_csv", required=True, help="DREAMT participant_info.csv")
    ap.add_argument("--config", default=str(REPO / "config" / "sleep-model.yaml"))
    args = ap.parse_args()

    config_path = Path(args.config).resolve()
    cfg = yaml.safe_load(config_path.read_text())

    # metadata
    meta = build_metadata(pd.read_csv(args.participant_csv))
    want = list(cfg["data"]["feature_metadata_cols"])
    missing = [c for c in want if c not in meta.columns]
    meta_path = (config_path.parent / cfg["data"]["metadata_csv"]).resolve()
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta.to_csv(meta_path, index=False)
    print(f"metadata: {meta.shape[0]} subjects, {meta.shape[1]} columns -> {meta_path}")
    if missing:
        print(f"WARNING: config metadata columns not produced: {missing}")

    # split, with the repo's own functions
    sys.path.insert(0, str(REPO / "src"))
    import sleep_data_utils as sdu

    s = cfg["subjects"]
    subjects = sdu.build_subject_list(s["prefix"], s["start"], s["end"],
                                      small_batch_test=s.get("small_batch_test", False),
                                      small_batch_limit=s.get("small_batch_limit", 35))
    ratio = cfg["split"].get("across_subject_ratio", cfg["split"]["within_subject_ratio"])
    split_path = (config_path.parent / sdu.render_subject_split_file_template(
        cfg["split"]["subject_split_file"], seed=cfg["split"]["seed"], ratio=ratio)).resolve()
    existed = split_path.exists()
    split = sdu.load_or_create_subject_split(subjects, split_path, ratio=ratio, seed=cfg["split"]["seed"])
    print(f"split ({'existing file reused' if existed else 'created'}): train {len(split['train_subjects'])}, "
          f"val {len(split['val_subjects'])}, test {len(split['test_subjects'])} -> {split_path}")
    have = set(meta["sid"].astype(str))
    for k in ("train_subjects", "val_subjects", "test_subjects"):
        absent = sorted(set(split[k]) - have)
        if absent:
            print(f"  {k}: not in DREAMT ({len(absent)}): {absent}")


if __name__ == "__main__":
    main()
