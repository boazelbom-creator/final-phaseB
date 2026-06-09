"""STEP 2 — Validation split + kohya folder arrangement.

Reads the Phase-1 dataset (922 image/caption pairs), holds out ~5% (fixed seed) as a
validation set, and arranges the rest into kohya's expected `img/1_mngstyle/` layout.
Paths are resolved relative to this script, so it can be run from anywhere.
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent                 # colab_train/
SRC = HERE.parent / "dataset_enrich" / "data" / "train"  # the 922 pairs
TRAIN_DIR = HERE / "dataset" / "img" / "1_mngstyle"      # kohya: <repeats>_<name>
VAL_DIR = HERE / "output" / "val_set"                    # held-out validation pairs

VAL_FRAC = 0.05
SEED = 42


def main() -> None:
    pngs = sorted(SRC.glob("*.png"))
    pairs = [(p, p.with_suffix(".txt")) for p in pngs if p.with_suffix(".txt").exists()]
    assert pairs, f"no image/caption pairs found in {SRC}"
    print(f"found {len(pairs)} image/caption pairs in {SRC}")

    rng = random.Random(SEED)
    shuffled = pairs[:]
    rng.shuffle(shuffled)
    n_val = round(len(pairs) * VAL_FRAC)
    val, train = shuffled[:n_val], shuffled[n_val:]

    for d in (TRAIN_DIR, VAL_DIR):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    for dst, group in ((TRAIN_DIR, train), (VAL_DIR, val)):
        for img, txt in group:
            shutil.copy2(img, dst / img.name)
            shutil.copy2(txt, dst / txt.name)

    assert len(train) + len(val) == len(pairs)
    print(f"train: {len(train)}  ->  {TRAIN_DIR}")
    print(f"val:   {len(val)}  ->  {VAL_DIR}   (seed={SEED}, frac={VAL_FRAC})")
    print("sample train captions:")
    for img, txt in train[:3]:
        print(f"  {img.name}: {txt.read_text(encoding='utf-8').strip()[:90]}")


if __name__ == "__main__":
    main()
