"""How many 30 s epochs of each stage are in train / val / test, and per validation subject.

  python fm_eval/stage_counts.py --labels_dir /gscratch/stf/yehong/dreamt_sleepfm/epochs_30s \
      --split_file data/processed/splits/subject_split_seed42_ratio_64_16_20.json
"""
import argparse
import json
from pathlib import Path

import pandas as pd

STAGES = ["W", "N1", "N2", "N3", "R"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_dir", required=True)
    ap.add_argument("--split_file", required=True)
    args = ap.parse_args()

    df = pd.concat([pd.read_csv(p) for p in sorted(Path(args.labels_dir).glob("*.csv"))], ignore_index=True)
    df = df[df["stage5"] >= 0]
    split = json.loads(Path(args.split_file).read_text())
    where = {s: k for k in ("train", "val", "test") for s in map(str, split[f"{k}_subjects"])}
    df["split"] = df["sid"].map(where)
    df["stage"] = df["stage5"].map(dict(enumerate(STAGES)))

    counts = pd.crosstab(df["split"], df["stage"]).reindex(index=["train", "val", "test"], columns=STAGES)
    pct = counts.div(counts.sum(axis=1), axis=0) * 100
    subj = df.groupby("split")["sid"].nunique().reindex(["train", "val", "test"])
    print("epochs per stage (30 s each)\n", counts.assign(subjects=subj), "\n")
    print("percent of epochs\n", pct.round(1), "\n")

    for k in ("val", "test"):
        per = pd.crosstab(df.loc[df.split == k, "sid"], df.loc[df.split == k, "stage"]).reindex(columns=STAGES, fill_value=0)
        print(f"{k} subjects: {len(per)}, with zero N3: {(per['N3'] == 0).sum()}, "
              f"with < 10 N3 epochs (5 min): {(per['N3'] < 10).sum()}")
        if k == "val":
            print(per.sort_values("N3", ascending=False).to_string(), "\n")


if __name__ == "__main__":
    main()
