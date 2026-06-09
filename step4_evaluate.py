"""STEP 4 — Evaluate training.

Produces, under output/stats/ and output/samples/:
  - loss_curve.png   : per-step training loss (raw + smoothed) with per-epoch averages
  - lr_schedule.png  : learning-rate schedule
  - metrics.csv      : per-step loss + lr
  - training_report.md : summary (final/best epoch-avg loss)
  - samples/epoch_XX.png : the 3 sample images per epoch, combined into a labeled row

Loss/LR are read from the kohya TensorBoard logs. Diffusion training loss is noisy
and only weakly tracks quality — use the per-epoch trend + sample grids together.
"""

from __future__ import annotations

import csv
import glob
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
TB_DIR = OUT / "logs" / "tensorboard"
SAMPLE_DIR = OUT / "lora" / "sample"
STATS = OUT / "stats"
SAMPLES_OUT = OUT / "samples"
EPOCHS = 10


def load_tb_scalars() -> dict[str, list[tuple[int, float]]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ev = glob.glob(str(TB_DIR / "**" / "events.out.tfevents*"), recursive=True)
    if not ev:
        print("WARNING: no TensorBoard event files found in", TB_DIR)
        return {}
    logdir = str(Path(sorted(ev)[-1]).parent)
    acc = EventAccumulator(logdir, size_guidance={"scalars": 0})
    acc.Reload()
    return {t: [(e.step, e.value) for e in acc.Scalars(t)]
            for t in acc.Tags().get("scalars", [])}


def smooth(ys: list[float], k: int = 25) -> list[float]:
    out = []
    for i in range(len(ys)):
        lo = max(0, i - k)
        out.append(sum(ys[lo:i + 1]) / (i - lo + 1))
    return out


def main() -> None:
    STATS.mkdir(parents=True, exist_ok=True)
    SAMPLES_OUT.mkdir(parents=True, exist_ok=True)
    data = load_tb_scalars()
    print("scalar tags:", list(data.keys()))

    loss_tag = next((t for t in data if t.lower() == "loss/average"), None) \
        or next((t for t in data if "loss" in t.lower()), None)
    lr_tags = [t for t in data if "lr" in t.lower()]

    report = ["# Training report — mngstyle_v1", ""]

    # ---- loss curve ----
    if loss_tag:
        steps = [s for s, _ in data[loss_tag]]
        loss = [v for _, v in data[loss_tag]]
        sm = smooth(loss)
        # per-epoch averages
        per_epoch = []
        n = len(loss)
        for e in range(EPOCHS):
            a, b = e * n // EPOCHS, (e + 1) * n // EPOCHS
            if b > a:
                per_epoch.append(sum(loss[a:b]) / (b - a))
        ep_x = [(e + 0.5) * n / EPOCHS for e in range(len(per_epoch))]

        plt.figure(figsize=(10, 5))
        plt.plot(range(len(loss)), loss, color="#cccccc", lw=0.7, label="loss (per step)")
        plt.plot(range(len(sm)), sm, color="#1f77b4", lw=1.6, label="loss (smoothed)")
        plt.plot(ep_x, per_epoch, "o-", color="#d62728", lw=2, ms=6, label="per-epoch average")
        for e, y in enumerate(per_epoch):
            plt.annotate(f"e{e+1}", (ep_x[e], y), textcoords="offset points", xytext=(0, 8),
                         ha="center", fontsize=8, color="#d62728")
        plt.xlabel("optimization step"); plt.ylabel("loss")
        plt.title("Training loss over steps / epochs  (diffusion loss is noisy — see samples too)")
        plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
        plt.savefig(STATS / "loss_curve.png", dpi=120); plt.close()
        print("wrote", STATS / "loss_curve.png")

        report.append("## Per-epoch average training loss")
        for e, y in enumerate(per_epoch):
            report.append(f"- epoch {e+1}: {y:.4f}")
        best = min(range(len(per_epoch)), key=lambda i: per_epoch[i]) + 1
        report.append(f"\nLowest epoch-avg loss: **epoch {best}** "
                      f"({min(per_epoch):.4f}). NOTE: lowest train loss != best style; "
                      f"confirm with the sample grids.")
    else:
        report.append("No loss scalar found in TensorBoard logs.")

    # ---- LR schedule ----
    if lr_tags:
        plt.figure(figsize=(10, 4))
        for t in lr_tags:
            xs = [s for s, _ in data[t]]; ys = [v for _, v in data[t]]
            plt.plot(xs, ys, label=t)
        plt.xlabel("step"); plt.ylabel("learning rate"); plt.title("LR schedule (cosine)")
        plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
        plt.savefig(STATS / "lr_schedule.png", dpi=120); plt.close()
        print("wrote", STATS / "lr_schedule.png")

    # ---- metrics.csv ----
    if loss_tag:
        with open(STATS / "metrics.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["step", "loss"])
            for s, v in data[loss_tag]:
                w.writerow([s, f"{v:.6f}"])
        print("wrote", STATS / "metrics.csv")

    # ---- per-epoch sample grids ----
    samples = sorted(SAMPLE_DIR.glob("*.png"))
    by_epoch: dict[int, list[Path]] = {}
    for p in samples:
        m = re.search(r"_e0*(\d+)_", p.name)
        if m:
            by_epoch.setdefault(int(m.group(1)), []).append(p)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    except Exception:
        font = ImageFont.load_default()
    for ep, imgs in sorted(by_epoch.items()):
        imgs = sorted(imgs)
        thumbs = [Image.open(p).convert("RGB") for p in imgs]
        w = sum(t.width for t in thumbs); h = max(t.height for t in thumbs)
        grid = Image.new("RGB", (w, h + 30), "white")
        d = ImageDraw.Draw(grid); d.text((6, 6), f"epoch {ep}", fill="black", font=font)
        x = 0
        for t in thumbs:
            grid.paste(t, (x, 30)); x += t.width
        grid.save(SAMPLES_OUT / f"epoch_{ep:02d}.png")
    print(f"wrote {len(by_epoch)} epoch sample grids -> {SAMPLES_OUT}")

    (STATS / "training_report.md").write_text("\n".join(report), encoding="utf-8")
    print("wrote", STATS / "training_report.md")


if __name__ == "__main__":
    main()
