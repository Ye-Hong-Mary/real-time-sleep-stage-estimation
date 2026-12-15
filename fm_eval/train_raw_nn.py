"""CNN and causal CNN-LSTM sleep staging from raw 30 s epochs (output of build_raw_epochs.py).

Models
  cnn       CNN encoder on one 30 s epoch -> linear head. No context.
  cnn_lstm  The same encoder on every epoch, then a unidirectional (causal) LSTM over the last
            --context epochs; predicts the newest epoch. Real-time compatible: past only.

CNN encoder (--depth 4 or 8 conv blocks after a stride-2 stem; the first min(depth, 5) blocks halve
time) and readout:
  avg       mean over time bins: how much of each pattern occurred anywhere in the epoch
  avg_last  [mean over time, last time bin]: adds the state at the end of the epoch

Training: chunks of --context consecutive epochs (random offsets each pass) so each epoch is encoded
once per chunk; loss on every position of the chunk. Evaluation uses exactly --context epochs ending
at each target (fewer at the start of a night). Class-weighted cross-entropy, AdamW.

Protocol: --inner_frac of the TRAINING subjects are held out for early stopping (the only
hyperparameter chosen here); the validation subjects are evaluated once, with the final model, and
printed for comparing runs; test scores go only into results.json, for reporting the runs chosen on
validation. Uses a GPU if one is visible, else CPU.

  python fm_eval/train_raw_nn.py --data_dir /gscratch/stf/yehong/dreamt_raw64 --split_file <split.json> \
      --channels psg --model cnn_lstm --context 10 --depth 4 --readout avg --out_dir fm_eval/out/nn
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score, f1_score

STAGES = ["W", "N1", "N2", "N3", "R"]


# ----------------------------------------------------------------------------- data
def load_subjects(data_dir: Path, sids: list[str], channels: str, label: str) -> dict:
    out = {}
    for sid in sids:
        p = data_dir / f"{sid}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        x = z["psg"] if channels == "psg" else np.concatenate([z["psg"], z["wearable"]], axis=1)
        out[sid] = (x, z[label].astype(np.int64))
    return out


def chunk_batches(data: dict, context: int, batch_size: int, rng: np.random.Generator):
    """Training chunks of `context` consecutive epochs, random offset per subject each pass."""
    starts = []
    for sid, (_, y) in data.items():
        off = int(rng.integers(0, context)) if len(y) > context else 0
        starts += [(sid, s) for s in range(off, max(len(y) - context + 1, 1), context)]
    rng.shuffle(starts)
    for i in range(0, len(starts), batch_size):
        xs, ys = [], []
        for sid, s in starts[i:i + batch_size]:
            x, y = data[sid]
            xs.append(x[s:s + context])
            ys.append(y[s:s + context])
        L = min(len(a) for a in ys)
        yield np.stack([a[:L] for a in xs]), np.stack([a[:L] for a in ys])


# ----------------------------------------------------------------------------- model
class Encoder(nn.Module):
    def __init__(self, in_ch: int, depth: int, readout: str, width: int = 128):
        super().__init__()
        chans = [32, 64, 64, 128, 128, 128, 128, 128][:depth]
        chans = [min(c, width) for c in chans]
        layers = [nn.Conv1d(in_ch, 32, 15, stride=2, padding=7), nn.BatchNorm1d(32), nn.ReLU()]
        prev = 32
        for i, c in enumerate(chans):
            layers += [nn.Conv1d(prev, c, 7, padding=3), nn.BatchNorm1d(c), nn.ReLU()]
            if i < 5:
                layers.append(nn.MaxPool1d(2))
            prev = c
        self.net = nn.Sequential(*layers, nn.Dropout(0.2))
        self.readout = readout
        self.out_dim = prev * (2 if readout == "avg_last" else 1)

    def forward(self, x):  # x: (N, C, T)
        h = self.net(x)  # (N, D, T')
        avg = h.mean(dim=-1)
        return torch.cat([avg, h[..., -1]], dim=-1) if self.readout == "avg_last" else avg


class Net(nn.Module):
    def __init__(self, in_ch, depth, readout, model, n_classes=5, hidden=128):
        super().__init__()
        self.enc = Encoder(in_ch, depth, readout)
        self.model = model
        if model == "cnn_lstm":
            self.lstm = nn.LSTM(self.enc.out_dim, hidden, batch_first=True)
            self.head = nn.Linear(hidden, n_classes)
        else:
            self.head = nn.Linear(self.enc.out_dim, n_classes)

    def encode(self, x):  # x: (B, L, C, T) -> (B, L, D)
        B, L = x.shape[:2]
        return self.enc(x.flatten(0, 1)).view(B, L, -1)

    def forward(self, x):  # logits for every position: (B, L, K)
        e = self.encode(x)
        if self.model == "cnn_lstm":
            e, _ = self.lstm(e)
        return self.head(e)


# ----------------------------------------------------------------------------- eval
@torch.no_grad()
def predict_subject(net: Net, x: np.ndarray, context: int, device, enc_batch=256) -> np.ndarray:
    net.eval()
    embs = []
    for i in range(0, len(x), enc_batch):
        xb = torch.from_numpy(x[i:i + enc_batch].astype(np.float32)).to(device)
        embs.append(net.enc(xb))
    e = torch.cat(embs)  # (n, D)
    if not hasattr(net, "lstm"):
        return net.head(e).argmax(-1).cpu().numpy()
    preds = []
    for t in range(len(e)):  # exactly `context` epochs ending at t
        seq = e[max(0, t - context + 1): t + 1].unsqueeze(0)
        out, _ = net.lstm(seq)
        preds.append(net.head(out[0, -1]).argmax(-1).item())
    return np.asarray(preds)


def evaluate(net, data, context, device):
    ys, ps, per_subj = [], [], {}
    for sid, (x, y) in data.items():
        p = predict_subject(net, x, context, device)
        m = y >= 0
        ys.append(y[m]); ps.append(p[m])
        # a subject can lack a stage (e.g. no N3): count that stage's F1 as 0 without a warning
        per_subj[sid] = float(f1_score(y[m], p[m], average="macro", labels=range(5), zero_division=0))
    y, p = np.concatenate(ys), np.concatenate(ps)
    f1s = f1_score(y, p, average=None, labels=range(5))
    return {"macro_f1": float(f1_score(y, p, average="macro", labels=range(5))),
            "kappa": float(cohen_kappa_score(y, p)), "accuracy": float((y == p).mean()),
            **{f"f1_{s}": float(v) for s, v in zip(STAGES, f1s)}, "per_subject_macro_f1": per_subj}


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--channels", default="psg", choices=["psg", "psg+wearable"])
    ap.add_argument("--model", default="cnn", choices=["cnn", "cnn_lstm"])
    ap.add_argument("--context", type=int, default=10, help="epochs of past context (cnn_lstm); chunk length")
    ap.add_argument("--depth", type=int, default=4, choices=[4, 8])
    ap.add_argument("--readout", default="avg", choices=["avg", "avg_last"])
    ap.add_argument("--label", default="stage5", choices=["stage5"])
    ap.add_argument("--max_passes", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch_epochs", type=int, default=256, help="30 s epochs per training batch")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--inner_frac", type=float, default=0.15, help="share of training subjects held out for early stopping")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (default: all)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    context = args.context if args.model == "cnn_lstm" else 1
    tag = f"{args.model}_{args.channels}_d{args.depth}_{args.readout}" + (f"_ctx{context}" if args.model == "cnn_lstm" else "")
    out_dir = Path(args.out_dir) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    split = json.loads(Path(args.split_file).read_text())
    t0 = time.time()
    data = {k: load_subjects(Path(args.data_dir), list(map(str, split[f"{k}_subjects"])), args.channels, args.label)
            for k in ("train", "val", "test")}
    inner_sids = split_inner(data, args.inner_frac)
    in_ch = next(iter(data["train"].values()))[0].shape[1]
    print(f"[{tag}] device {device} | load {time.time() - t0:.0f}s | channels {in_ch}", flush=True)
    net = Net(in_ch, args.depth, args.readout, args.model).to(device)
    fit(net, data, context, args, device, tag, out_dir, rng, inner_sids)


def split_inner(data: dict, frac: float) -> list[str]:
    """Move a fixed share of TRAINING subjects into data["inner"] for early stopping (same subjects every run)."""
    train_sids = sorted(data["train"])
    n_inner = max(1, int(round(frac * len(train_sids))))
    inner_sids = sorted(np.random.default_rng(1234).choice(train_sids, size=n_inner, replace=False).tolist())
    data["inner"] = {s: data["train"].pop(s) for s in inner_sids}
    return inner_sids


def fit(net, data, context, args, device, tag, out_dir, rng, inner_sids) -> dict:
    """Train with early stopping on data["inner"]; then evaluate val once (printed) and test (saved only)."""
    y_tr = np.concatenate([y[y >= 0] for _, y in data["train"].values()])
    counts = np.bincount(y_tr, minlength=5)
    weights = torch.tensor(counts.sum() / (5 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    print(f"[{tag}] subjects train {len(data['train'])} inner(early stop) {len(data['inner'])} val {len(data['val'])} "
          f"test {len(data['test'])} | train epochs {len(y_tr)}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    chunks_per_batch = max(1, args.batch_epochs // context)

    best, best_state, bad, history = -1.0, None, 0, []
    for p in range(1, args.max_passes + 1):
        net.train()
        t1, losses = time.time(), []
        for xb, yb in chunk_batches(data["train"], context, chunks_per_batch, rng):
            x = torch.from_numpy(xb.astype(np.float32)).to(device)
            y = torch.from_numpy(yb).to(device)
            logits = net(x)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), weight=weights, ignore_index=-1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        inner_scores = evaluate(net, data["inner"], context, device)
        history.append({"pass": p, "train_loss": float(np.mean(losses)), "inner_macro_f1": inner_scores["macro_f1"],
                        "seconds": time.time() - t1})
        print(f"[{tag}] pass {p:2d} loss {np.mean(losses):.4f} inner (early-stop) macro-F1 "
              f"{inner_scores['macro_f1']:.4f} ({time.time() - t1:.0f}s)", flush=True)
        if inner_scores["macro_f1"] > best:
            best, bad = inner_scores["macro_f1"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            torch.save(best_state, out_dir / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                break

    net.load_state_dict(best_state)
    val = evaluate(net, data["val"], context, device)
    test = evaluate(net, data["test"], context, device)
    res = {"args": vars(args), "tag": tag, "best_inner_macro_f1": best, "inner_subjects": inner_sids,
           "val": val, "test": test, "history": history}
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    print(f"[{tag}] best VAL macro-F1 {val['macro_f1']:.4f} kappa {val['kappa']:.4f} "
          f"per-stage {[round(val[f'f1_{s}'], 3) for s in STAGES]} (test saved in results.json)", flush=True)
    return res


if __name__ == "__main__":
    main()
