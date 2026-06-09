# colab_train — Phase 2: Training the Manga-Style LoRA

**Phase 2 of 3.** This stage trains a **style LoRA** for Stable Diffusion on the 922
image/caption pairs from Phase 1, producing a `.safetensors` LoRA that renders any
subject in the dataset's bold black-and-white manga line-art style.

> Despite the folder name, training runs **locally** (see *Local, not Colab* below).
> Authoritative spec: `PRD.md`. Build prompt: `PHASE2_LOCAL_PROMPT.md`. Carry-over
> context: `PHASE1_HANDOFF.md`. Output for Phase 3: `PHASE2_HANDOFF.md`.

---

## The 3 phases
1. **dataset_enrich** — built the 922-pair dataset.
2. **colab_train** (this) — train the LoRA. **← you are here**
3. **agent_inference** — local Stable Diffusion + the LoRA + a Claude agent.

The thread through all three is the trigger word **`mngstyle`** — stamped on every
caption in Phase 1, bound to the style here, and typed to invoke it in Phase 3.

---

## Pipeline

```
bash run_phase2.sh          # orchestrates the steps
```

| Step | Script | What it does |
|---|---|---|
| 1 | `step1_setup_env.sh` | venv + Blackwell PyTorch + kohya `sd-scripts` + SD 1.5 base |
| 2 | `step2_prepare_data.py` | hold out ~46 validation images, arrange ~876 into `img/1_mngstyle/` |
| 3 | `step3_train.sh` | `accelerate launch train_network.py …` (tee'd to the log) |
| 4 | `step4_evaluate.py` | loss/LR plots, metrics, per-epoch sample grids, report |
| 5 | `step5_handoff.py` | designate the chosen LoRA + auto-write `PHASE2_HANDOFF.md` |

**Trainer:** kohya-ss `sd-scripts`. **Base model:** Stable Diffusion 1.5 @ 512.
**Everything writes under one `output/` folder** (LoRA + per-epoch checkpoints, logs,
config, stats/plots, sample grids, handoff).

---

## Result — the style took (epoch 1 → epoch 8)

Each grid is the same three monitoring prompts (`mngstyle, …`): **wolf · old fisherman ·
city skyline**, generated with a fixed seed so epochs are directly comparable.

**Epoch 1** — the style hasn't taken yet; the fisherman is a realistic **color photo**
(that's base SD 1.5 leaking through), the city is colored:

![epoch 1](readme_assets/run2_epoch01.png)

**Epoch 8 (chosen)** — bold **black-and-white, high-contrast** across *all three*
subjects; the fisherman is a crisp manga-style portrait:

![epoch 8](readme_assets/run2_epoch08.png)

That progression from "colored photo" to "B&W manga" is exactly what a style LoRA
learning its target looks like.

---

## Dilemmas & decisions

### Local, not Colab
Phase 2 was meant for Google Colab, but Colab's AI assistant kept causing friction and
the Anthropic credit balance was a worry. Meanwhile the laptop's **RTX 5060 (8 GB,
Blackwell)** is perfectly capable of SD 1.5 LoRA training. **Decision: train locally in
WSL** — no upload, no disconnects, data already on disk, and far less hassle. (The one
risk — Blackwell-compatible PyTorch — was resolved with a CUDA 12.8 build.)

### Why Run 1 failed (and Run 2 worked)
**Run 1** used `unet_lr 5e-5` with `network_alpha 32` (on the advice that a larger
dataset wants a lower LR). The result: the LoRA **barely moved off the base model** — its
samples stayed photo-realistic / colored, never reaching the B&W style. The learning was
simply **too gentle**: a low LR, *and* `alpha 32 / dim 64` scales the effective LR down by
another ½.

**Run 2** corrected this: `unet_lr 2e-4` (4×) and `alpha 64` (= dim, no down-scaling) —
together **~8× stronger learning**. That was enough to imprint the style (clear by ~epoch
5, strong by epoch 8). Lesson: for **style** imprinting, the LR needs to be assertive; the
"lower LR for big datasets" rule of thumb worked against us here.

### Why epoch 8, not epoch 10 (or epoch 9)
We **save a checkpoint every epoch and pick the best by eye**, not by the metric. Across
all three subjects, **epoch 8** had the crispest, cleanest fisherman and held up well on
the wolf and city. Epoch 9 had the *lowest loss* but a softer/grayer fisherman; epoch 10
was fine but not better than 8. For a style LoRA, **the eyes win** — so epoch 8 is the
shipped LoRA.

### Why the loss improvement is *not* important
The training-loss curve is nearly **flat (~0.11 → ~0.10)** — and almost **identical
between Run 1 (failed) and Run 2 (succeeded)**. That's the key insight: **diffusion
training loss measures noise-prediction error, which barely reflects whether the style was
learned.** Run 2's loss looked the same as Run 1's, yet its *samples* were dramatically
better. So we judge by **sample images**, not the loss number. (The loss plot is in
`output/stats/loss_curve.png` for completeness — just don't use it to pick the epoch.)

### Other decisions
- **SD 1.5 @ 512** — native resolution (reliable), light on the 8 GB GPU; higher detail
  can be recovered at inference via hires-fix. (Source images are 1024, downscaled.)
- **Trigger `mngstyle`, `keep_tokens 1`** — pins the trigger at the front so caption
  shuffling can't bury it.
- **batch 2 + gradient_accumulation 2 (= effective batch 4)** — fits 8 GB while keeping
  the intended batch size; plus `cache_latents_to_disk` + gradient checkpointing for VRAM.
- **~46-image validation holdout + fixed sample seed** — for an overfitting signal and
  clean epoch-to-epoch comparison.
- **Dark / high-contrast outcome** — the LoRA came out heavier-black than the dataset's
  cream-paper look, so Phase 3 should start at **LoRA weight ~0.7–0.8** to soften it.

---

## Outputs

```
output/
  lora/mngstyle_final_e08.safetensors   # the chosen LoRA (epoch 8)
  lora/mngstyle_v1-0000XX.safetensors   # all 10 per-epoch checkpoints
  logs/train_log.txt                    # full training log
  stats/  loss_curve.png  lr_schedule.png  metrics.csv  training_report.md
  samples/epoch_01.png … epoch_10.png   # per-epoch sample grids
  PHASE2_HANDOFF.md                     # → also copied to ../agent_inference/
output_run1/                            # the failed Run 1, archived for comparison
```

**Handoff to Phase 3:** `agent_inference/` receives the LoRA + `PHASE2_HANDOFF.md` with
the exact inference settings (base model, clip_skip 1, res 512, trigger `mngstyle`,
weight 0.7–0.8, negative prompt). Reproduce those at inference or the style won't render.

---

## Environment
- WSL2 (Ubuntu) · **RTX 5060 8 GB (Blackwell sm_120)**, CUDA 12.9 driver
- PyTorch 2.11 + cu128, kohya `sd-scripts`, in `train_venv/` (gitignored)
- Training time: ~34 min for ~2,190 optimization steps
