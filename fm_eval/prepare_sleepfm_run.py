"""Set up a run directory so SleepFM's own pipeline/generate_embeddings.py runs unchanged on DREAMT.

generate_embeddings.py needs:
  - model_path/{best.pt, config.json} with config["data_path"] set (the shipped config lacks it)
  - a split JSON whose entries contain the dataset name ("dreamt/<sid>.hdf5")
  - a channel_groups JSON that lists every channel name; its loader silently drops unknown names,
    so DREAMT's extra names (Fp1-O2, CZ-T4, LAT, RAT, PTAF, FLOW) are added to their modality

It writes embeddings to model_path/dreamt/<sid>.hdf5 (per 5 s, one dataset per modality:
BAS, RESP, EKG, EMG, each n_tokens x 128) and model_path/dreamt_5min_agg/.

Usage:
  python fm_eval/prepare_sleepfm_run.py --sleepfm_dir /gscratch/stf/$USER/sleepfm-clinical \
      --data_dir /gscratch/stf/$USER/dreamt_sleepfm --run_dir /gscratch/stf/$USER/sleepfm_runs/pretrained
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dreamt_utils import PSG_CHANNELS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sleepfm_dir", required=True)
    ap.add_argument("--data_dir", required=True, help="--out_dir of convert_dreamt_to_hdf5.py")
    ap.add_argument("--run_dir", required=True, help="where embeddings will be written (not inside data_dir)")
    args = ap.parse_args()

    repo = Path(args.sleepfm_dir) / "sleepfm"
    data_dir = Path(args.data_dir).resolve()
    run_dir = Path(args.run_dir).resolve()
    if run_dir == data_dir:
        raise SystemExit("run_dir must differ from data_dir (both get a dreamt/ subfolder)")
    run_dir.mkdir(parents=True, exist_ok=True)

    # model weights + config with data_path
    shutil.copy(repo / "checkpoints" / "model_base" / "best.pt", run_dir / "best.pt")
    config = json.loads((repo / "checkpoints" / "model_base" / "config.json").read_text())
    config["data_path"] = str(data_dir)
    (run_dir / "config.json").write_text(json.dumps(config, indent=4))

    # split: every converted subject under "test" (no training happens here)
    files = sorted(p.name for p in (data_dir / "dreamt").glob("*.hdf5"))
    if not files:
        raise SystemExit(f"no converted files in {data_dir / 'dreamt'}")
    split = {"train": [], "validation": [], "test": [f"dreamt/{f}" for f in files]}
    (run_dir / "dataset_split.json").write_text(json.dumps(split, indent=2))

    # channel groups + DREAMT names
    groups = json.loads((repo / "configs" / "channel_groups.json").read_text())
    added = []
    for modality, name in PSG_CHANNELS.values():
        if name not in groups[modality]:
            groups[modality].append(name)
            added.append(f"{modality}:{name}")
    (run_dir / "channel_groups_dreamt.json").write_text(json.dumps(groups, indent=2))

    print(f"run_dir: {run_dir}")
    print(f"subjects: {len(files)}")
    print(f"channel names added: {added}")
    print("\nnext (from the sleepfm-clinical/sleepfm/pipeline folder, on a GPU node):")
    print(f"  python generate_embeddings.py --model_path {run_dir} --dataset_name dreamt "
          f"--channel_groups_path {run_dir}/channel_groups_dreamt.json "
          f"--split_path {run_dir}/dataset_split.json --splits test --num_workers 4 --batch_size 16")


if __name__ == "__main__":
    main()
