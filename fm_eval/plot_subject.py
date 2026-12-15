"""Look at one night: does the signal change with the scored stage the way it should?

Panels (one PNG):
  A  hypnogram (scored stages)
  B  C4-M1 spectrogram per 30 s epoch, 0.5-25 Hz, log power
  C  C4-M1 relative delta power (0.5-4 Hz / 0.5-25 Hz) per epoch, by stage: N3 should sit clearly highest
  D  one typical 30 s epoch per stage (the epoch with the median relative delta for that stage):
     C4-M1 (EEG), E1 (EOG), CHIN (EMG)

Uses build_raw_epochs.py output (64 Hz, z-scored per night, so amplitudes are in SD units).
Default subject: the validation subject with the most N3.

  python fm_eval/plot_subject.py --data_dir /gscratch/stf/yehong/dreamt_raw64 \
      --split_file data/processed/splits/subject_split_seed42_ratio_64_16_20.json --out fm_eval/out/plots
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import welch  # noqa: E402

FS = 64
STAGES = ["W", "N1", "N2", "N3", "R"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # categorical slots 1-5, fixed order
HYPNO_ORDER = ["N3", "N2", "N1", "R", "W"]  # bottom to top, the usual hypnogram layout
CH = {"C4-M1 (EEG)": 0, "E1 (EOG)": 6, "CHIN (EMG)": 8}  # indices in dreamt_utils.PSG_CHANNELS order
TEXT, GRID = "#3d3d3d", "#e5e5e5"


def pick_subject(data_dir: Path, split_file: str | None) -> str:
    cands = sorted(p.stem for p in data_dir.glob("*.npz"))
    if split_file:
        val = set(map(str, json.loads(Path(split_file).read_text())["val_subjects"]))
        cands = [s for s in cands if s in val] or cands
    return max(cands, key=lambda s: int((np.load(data_dir / f"{s}.npz")["stage5"] == 3).sum()))


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.yaxis.label.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split_file", default=None)
    ap.add_argument("--sid", default=None)
    ap.add_argument("--out", default="fm_eval/out/plots")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    sid = args.sid or pick_subject(data_dir, args.split_file)
    z = np.load(data_dir / f"{sid}.npz")
    x = z["psg"].astype(np.float32)  # (n_epochs, 18, 1920)
    y = z["stage5"].astype(int)
    n = len(y)
    hours = np.arange(n) * 30 / 3600

    f, psd = welch(x[:, CH["C4-M1 (EEG)"]], fs=FS, nperseg=FS * 4, axis=-1)  # (n_epochs, n_freq)
    band = (f >= 0.5) & (f <= 25)
    delta = (f >= 0.5) & (f <= 4)
    rel_delta = psd[:, delta].sum(1) / psd[:, band].sum(1)

    fig = plt.figure(figsize=(12, 11), facecolor="white")
    gs = fig.add_gridspec(5, 5, height_ratios=[1.0, 1.4, 1.3, 1.6, 0.05], hspace=0.75, wspace=0.25)

    # A hypnogram
    ax = fig.add_subplot(gs[0, :])
    ypos = np.array([HYPNO_ORDER.index(STAGES[s]) if s >= 0 else np.nan for s in y], dtype=float)
    ax.step(hours, ypos, where="post", color=TEXT, lw=1.2)
    ax.set_yticks(range(5), HYPNO_ORDER)
    ax.set_xlim(0, hours[-1] + 30 / 3600)
    ax.set_ylabel("scored stage")
    ax.set_title(f"{sid}: {n} epochs ({n * 30 / 3600:.1f} h); N3 epochs: {(y == 3).sum()}", loc="left",
                 fontsize=10, color=TEXT)
    ax.grid(axis="x", color=GRID, lw=0.6)
    style(ax)

    # B spectrogram
    ax = fig.add_subplot(gs[1, :], sharex=fig.axes[0])
    logp = 10 * np.log10(psd[:, band].T + 1e-12)
    lo, hi = np.percentile(logp, [2, 98])
    im = ax.pcolormesh(hours, f[band], logp, shading="auto", cmap="Blues", vmin=lo, vmax=hi)
    ax.set_ylabel("C4-M1 Hz")
    style(ax)
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.02)
    cb.set_label("dB (z-scored signal)", fontsize=8, color=TEXT)
    cb.ax.tick_params(labelsize=7, colors=TEXT)

    # C relative delta by stage
    ax = fig.add_subplot(gs[2, :2])
    data = [rel_delta[y == k] for k in range(5)]
    bp = ax.boxplot([d if len(d) else [np.nan] for d in data], widths=0.55, showfliers=False, patch_artist=True,
                    medianprops={"color": TEXT, "lw": 1.5})
    for patch, c in zip(bp["boxes"], COLORS):
        patch.set_facecolor(c)
        patch.set_alpha(0.85)
        patch.set_edgecolor("white")
    ax.set_xticks(range(1, 6), [f"{s}\nn={len(d)}" for s, d in zip(STAGES, data)])
    ax.set_ylabel("relative delta power\n(0.5-4 / 0.5-25 Hz)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    style(ax)

    ax = fig.add_subplot(gs[2, 2:], sharex=fig.axes[0])
    for k in range(5):
        m = y == k
        ax.scatter(hours[m], rel_delta[m], s=8, color=COLORS[k], label=STAGES[k], edgecolors="white", linewidths=0.3)
    ax.set_xlabel("hours from PSG start")
    ax.set_ylabel("relative delta")
    ax.legend(ncol=5, fontsize=8, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), labelcolor=TEXT,
              handletextpad=0.2, columnspacing=0.8)
    ax.grid(color=GRID, lw=0.6)
    style(ax)

    # D example epochs
    t = np.arange(x.shape[-1]) / FS
    for k, stage in enumerate(STAGES):
        ax = fig.add_subplot(gs[3, k])
        idx = np.flatnonzero(y == k)
        if idx.size == 0:
            ax.text(0.5, 0.5, f"no {stage}", ha="center", va="center", color=TEXT, transform=ax.transAxes)
            ax.axis("off")
            continue
        e = idx[np.argsort(rel_delta[idx])[len(idx) // 2]]
        for j, (name, ch) in enumerate(CH.items()):
            ax.plot(t, x[e, ch] - 6 * j, color=COLORS[k] if j == 0 else TEXT, lw=0.5)
        ax.set_yticks([-6 * j for j in range(len(CH))], [n.split(" ")[0] for n in CH] if k == 0 else [])
        ax.set_ylim(-6 * len(CH) + 2, 4)
        ax.set_title(f"{stage}  (epoch {e}, {e * 30 / 3600:.2f} h)", fontsize=9, color=TEXT)
        ax.set_xlabel("s")
        style(ax)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{sid}_overview.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"saved {path}")
    print("median relative delta by stage:", {s: round(float(np.median(d)), 3) if len(d) else None
                                              for s, d in zip(STAGES, data)})


if __name__ == "__main__":
    main()
