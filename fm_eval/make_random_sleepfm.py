"""Run 1d: SleepFM with random weights, as a control for pretraining.

Copies an already-prepared run folder (config.json, dataset_split.json, channel_groups_dreamt.json from
prepare_sleepfm_run.py) and writes a best.pt holding a freshly initialized SetTransformer with the same
architecture and the same "module." key names the pretrained checkpoint uses. The embedding job
(slurm/sleepfm_embed_gpu.sbatch) and probe_embeddings.py then run unchanged on the new folder.

Run in the SleepFM env (needs torch and the sleepfm-clinical repo):
  python fm_eval/make_random_sleepfm.py --sleepfm_dir /gscratch/stf/yehong/sleepfm-clinical \
      --pretrained_run_dir /gscratch/stf/yehong/sleepfm_runs/pretrained \
      --run_dir /gscratch/stf/yehong/sleepfm_runs/random --seed 0
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sleepfm_dir", required=True)
    ap.add_argument("--pretrained_run_dir", required=True)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src, dst = Path(args.pretrained_run_dir), Path(args.run_dir)
    if dst.resolve() == src.resolve():
        raise SystemExit("run_dir must differ from pretrained_run_dir")
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "dataset_split.json", "channel_groups_dreamt.json"):
        shutil.copy(src / name, dst / name)

    sys.path.insert(0, str(Path(args.sleepfm_dir) / "sleepfm"))
    from models.models import SetTransformer

    cfg = json.loads((dst / "config.json").read_text())
    torch.manual_seed(args.seed)
    model = SetTransformer(cfg["in_channels"], cfg["patch_size"], cfg["embed_dim"], cfg["num_heads"],
                           cfg["num_layers"], pooling_head=cfg["pooling_head"], dropout=cfg["dropout"])
    state = {f"module.{k}": v for k, v in model.state_dict().items()}  # same key names as the pretrained file

    pretrained = torch.load(src / "best.pt", map_location="cpu")["state_dict"]
    if set(state) != set(pretrained) or any(state[k].shape != pretrained[k].shape for k in state):
        raise SystemExit("random model does not match the pretrained checkpoint's keys/shapes")
    torch.save({"state_dict": state, "note": f"random init, seed {args.seed}"}, dst / "best.pt")
    n = sum(v.numel() for v in state.values())
    print(f"wrote random-init best.pt ({n / 1e6:.2f}M parameters, seed {args.seed}) to {dst}")
    print(f"next: sbatch fm_eval/slurm/sleepfm_embed_gpu.sbatch {args.sleepfm_dir} {dst}")


if __name__ == "__main__":
    main()
