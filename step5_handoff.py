"""STEP 5 — Designate the chosen LoRA + auto-generate the Phase-3 handoff.

Copies the chosen epoch's checkpoint to a clearly-named final file and writes
PHASE2_HANDOFF.md (to output/ and ../agent_inference/) with the real run values.
"""

from __future__ import annotations

import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
LORA_DIR = OUT / "lora"
AGENT = HERE.parent / "agent_inference"

CHOSEN_EPOCH = 8
BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5 (v1-5-pruned-emaonly.safetensors)"
TRIGGER = "mngstyle"

chosen_src = LORA_DIR / f"mngstyle_v1-{CHOSEN_EPOCH:06d}.safetensors"
final_lora = LORA_DIR / f"mngstyle_final_e{CHOSEN_EPOCH:02d}.safetensors"

HANDOFF = f"""# Phase 2 → Phase 3 Handoff (auto-generated)

The manga-style LoRA is trained. This file carries everything Phase 3
(`agent_inference`: local Stable Diffusion + LoRA + Claude agent) needs.

## Trained LoRA
- **File (bundled here):** `agent_inference/lora/mngstyle_final_e{CHOSEN_EPOCH:02d}.safetensors`
  (chosen checkpoint `mngstyle_v1-{CHOSEN_EPOCH:06d}.safetensors`; original also kept in
  `colab_train/output/lora/`)
- **Chosen epoch: {CHOSEN_EPOCH}** — picked by **visual quality of the samples**, not loss.
  (The fisherman portrait was crispest/highest-contrast at epoch 8, and the wolf/city
  held up well — best generalization across subjects.)

## Inference parity — MUST match training or the style won't reproduce
- **Base model:** {BASE_MODEL}
  - local file on this machine: `colab_train/models/v1-5-pruned-emaonly.safetensors`
    (4 GB; re-downloadable from the repo id above if missing)
- **clip_skip:** 1
- **resolution:** 512 (use hires-fix / upscaling for higher-res output)
- **LoRA architecture:** network_dim 64 / network_alpha 64

## Prompting
- **Trigger word:** `{TRIGGER}` — put it at the FRONT of every prompt.
- **Style:** bold black-and-white manga line art, high contrast. NOTE: this LoRA came
  out **dark / heavy-black, high-contrast** — stronger than the dataset's lighter
  "clean lines on cream paper" look.
- **Recommended LoRA weight: 0.7–0.8** to soften toward the cleaner look; 1.0 for the
  full dramatic high-contrast version. Tune to taste.
- **Negative prompt (known-good):** `color, colored, low contrast, blurry, photo, 3d render, sketch, watermark, text`
- **Example prompts:**
  - `{TRIGGER}, a wolf howling at the moon on a cliff`
  - `{TRIGGER}, portrait of an old fisherman with a pipe`
  - `{TRIGGER}, a futuristic city skyline at night`

## Training facts
- Dataset: 876 train images / 46 held-out validation (from the 922 Phase-1 pairs).
- Trainer: kohya sd-scripts `train_network.py`, SD 1.5 @ 512.
- Hyperparameters (Run 2): unet_lr 2e-4, text_encoder_lr 1e-4, network_dim 64 /
  alpha 64, batch 2 + grad-accum 2 (effective batch 4), cosine, AdamW8bit, bf16,
  gradient checkpointing, cache_latents_to_disk, sdpa, keep_tokens 1, noise_offset 0.05,
  10 epochs, ~2,190 optimization steps, seed 42.
- **Observations:** Run 1 (unet_lr 5e-5, alpha 32) under-trained — samples stayed
  photo-realistic/colored. Run 2 with ~8× stronger learning imprinted the B&W style;
  it clearly took by ~epoch 5 and was strong by epoch 8–10. **Training loss is flat and
  uninformative here (~0.10) — judge by samples, not loss.** Run 1 archived in
  `colab_train/output_run1/`.

## Bundled in this `agent_inference/` folder
- `lora/mngstyle_final_e{CHOSEN_EPOCH:02d}.safetensors` — the trained LoRA (use this)
- `examples/epoch08_samples.png` — example outputs (wolf / fisherman / city) for reference
- `sample_prompts.txt` — monitoring prompts (with the negative prompt + settings)
- `PHASE2_HANDOFF.md` — this file
(The 4 GB base SD 1.5 model is NOT bundled — see its local path above.)

## How to use in Phase 3
1. Load the base SD 1.5 model above.
2. Apply this LoRA at weight ~0.7–0.8.
3. Set clip_skip 1, resolution 512 (hires-fix for higher res).
4. Prepend `{TRIGGER}` to the prompt; use the negative prompt above.
"""


def main() -> None:
    if not chosen_src.exists():
        raise SystemExit(f"chosen checkpoint not found: {chosen_src}")
    shutil.copy2(chosen_src, final_lora)
    print(f"designated final LoRA -> {final_lora.name}")

    (OUT / "PHASE2_HANDOFF.md").write_text(HANDOFF, encoding="utf-8")
    AGENT.mkdir(parents=True, exist_ok=True)
    (AGENT / "PHASE2_HANDOFF.md").write_text(HANDOFF, encoding="utf-8")
    print(f"wrote handoff -> {OUT / 'PHASE2_HANDOFF.md'}")
    print(f"copied handoff -> {AGENT / 'PHASE2_HANDOFF.md'}")


if __name__ == "__main__":
    main()
