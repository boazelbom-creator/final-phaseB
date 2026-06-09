# Phase 2 — Build Prompt: Train the Manga-Style LoRA LOCALLY (WSL + RTX 5060)

> Spec for setting up and running LoRA training **locally in WSL** on an RTX 5060 8 GB —
> no Google Colab, no upload, no Drive. The data is already on disk. Read
> `PHASE1_HANDOFF.md` alongside this. (Folder is named `colab_train` for legacy reasons;
> training is now local.)

---

## 0. Objective
Set up a local training environment and train a **style LoRA** for Stable Diffusion on the
922-pair manga dataset, log **statistics/graphs**, evaluate on a **held-out validation
set**, generate sample images per epoch, and output `mngstyle_v1.safetensors` plus an
auto-generated Phase-3 handoff. Deliverable = a reproducible set of **WSL commands +
config + small helper scripts**, runnable step by step.

---

## 1. Project context (3 phases)
1. **`dataset_enrich`** (done) — produced **922 image/caption pairs** at
   `C:\dev\courseAI\project\dataset_enrich\data\train\` (`image.png` + `image.txt`).
   GitHub: `https://github.com/boazelbom-creator/final-phaseA`.
2. **`colab_train`** (this) — **train the LoRA locally in WSL.** ← you are here
3. **`agent_inference`** (next) — local: SD + trained LoRA + Claude agent.

### Critical facts carried over from Phase 1
- **Style, not subject.** One uniform style — **bold black & white manga line art, high
  contrast, cream/sepia paper** — across many subjects. It's a **STYLE LoRA**: learn the
  style, generalize to any subject. Keep subject variety.
- **Trigger `mngstyle`** begins every caption; it's the style handle. Keep it pinned at the
  front → `keep_tokens: 1`. Captions = `mngstyle, ` + original subject, verbatim — **never
  edit caption text.**
- **LoRA ↔ SD:** a LoRA is weight-deltas on a base SD model. **SD 1.5 is loaded during
  training** (LoRA learns deltas against it) **and again at inference**. Base model /
  resolution / clip_skip MUST match between Phase 2 and Phase 3.

---

## 2. Hardware & environment (LOCAL)
- **Machine:** Windows 11 + **WSL2 (Ubuntu)**. Work entirely in WSL.
- **GPU:** **RTX 5060 Laptop, 8 GB** (Blackwell, compute capability **sm_120**), driver
  576.65, **CUDA 12.9** — confirmed visible in WSL via `nvidia-smi`.
- **PyTorch:** must be a build that **supports Blackwell `sm_120`** — i.e. a recent CUDA
  12.x wheel (e.g. **cu128**, torch ≥ 2.7). A CPU or old-CUDA torch will NOT run on this
  GPU. First step is to install it and confirm `torch.cuda.is_available()` + a GPU tensor op.
- **Dedicated venv:** create a fresh `train_venv` (Python 3.12) for the trainer — keep it
  separate from the Phase-1 pipeline venv.
- **No Colab, no Drive, no zip upload** — inputs and outputs are local folders.

---

## 3. Inputs & outputs (LOCAL)
- **Input:** the existing `dataset_enrich/data/train/` (922 `.png` + `.txt`). No zipping or
  uploading — the trainer reads it directly (after the split/arrange step below).
- **ALL outputs go under ONE folder** — `colab_train/output/` (set via a single variable).
  Nothing is written anywhere else. **Capture every training console message to a log file**
  (tee stdout+stderr), not just the terminal, so the whole run is inspectable afterward.
  Required structure:
```
colab_train/output/
  lora/
    mngstyle_v1.safetensors            # final chosen LoRA (the parameter file)
    checkpoints/                       # per-epoch: mngstyle_v1-000001.safetensors ...
  logs/
    train_log.txt                      # FULL captured training messages (stdout + stderr)
    tensorboard/                       # TensorBoard event files
  config/
    training_config.toml               # exact training config used
    resolved_params.json               # all hyperparameters + base model + seed (reproducibility)
  stats/
    loss_curve.png  lr_schedule.png  val_loss.png   # the plots, saved as PNG
    metrics.csv                        # per-step/epoch: train loss, val loss, lr
    training_report.md                 # human-readable summary (final/best losses, chosen epoch, timings)
  samples/
    epoch_01.png ... epoch_10.png      # per-epoch sample-image grids
  PHASE2_HANDOFF.md                    # auto-generated handoff (also copied to ../agent_inference/)
```

---

## 4. Trainer & base model
- **Trainer:** **kohya-ss `sd-scripts`** (`train_network.py`) — reads our image+`.txt`
  format natively. Install into `train_venv`.
- **Base model:** **Stable Diffusion 1.5 @ 512** (native res → reliable; Phase 3 adds
  detail via hires-fix). The `runwayml/stable-diffusion-v1-5` HF repo was removed — use a
  mirror such as `stable-diffusion-v1-5/stable-diffusion-v1-5`. Download once to a local
  models dir / HF cache. Make it an editable variable.
- **Not used in training:** the Phase-1 CLIP **ViT** (diagnostic only). SD 1.5 training uses
  VAE + UNet (the LoRA adapts the UNet) + CLIP **text** encoder. No vision transformer.

---

## 5. Dataset arrangement + validation split
kohya expects `<train_data_dir>/<repeats>_<name>/`. Use **1 repeat**.
From the local `data/train/`:
1. **Hold out ~5% (~46 pairs), fixed seed** → `.../val/` (NOT trained on; for val-loss +
   fidelity check).
2. Put the remaining **~876 pairs** into `.../img/1_mngstyle/`.
3. **Assert** train+val == 922; print a couple captions to confirm `mngstyle` is at front.
4. (Optional speed tip: copy the dataset into the WSL filesystem `~/` rather than reading
   from `/mnt/c/...` — native ext4 is faster for many-small-file I/O.)

---

## 6. Hyperparameters (tuned for 8 GB VRAM; style LoRA, SD 1.5 @ 512)
| Param | Value | Note |
|---|---|---|
| `resolution` | **512** | SD 1.5 native |
| `network_dim` (rank) | **64** | capacity for style detail |
| `network_alpha` | **32** | half of rank |
| `train_batch_size` | **2** | fits 8 GB |
| `gradient_accumulation_steps` | **2** | → **effective batch 4** (matches the original plan) |
| `max_train_epochs` | **10** | save every epoch, **pick the best** |
| `learning_rate` (unet) | **5e-5** | lowered for the larger dataset |
| `text_encoder_lr` | **2.5e-5** | half of unet |
| `lr_scheduler` | cosine | |
| `optimizer_type` | AdamW8bit | low VRAM |
| `mixed_precision` | **bf16** | Blackwell handles bf16 well (stabler than fp16) |
| `gradient_checkpointing` | true | **needed for 8 GB** |
| `cache_latents` + `cache_latents_to_disk` | true | **precompute latents → frees VAE VRAM, faster** |
| `xformers` or `sdpa` | enabled | memory-efficient attention |
| `caption_extension` | `.txt` | our captions |
| `keep_tokens` | **1** | pins `mngstyle` |
| `shuffle_caption` | true | light regularization |
| `clip_skip` | 1 | **record for Phase 3** |
| `noise_offset` | 0.05 | high-contrast B&W |
| `save_every_n_epochs` | 1 | local checkpoints |
| `save_model_as` | safetensors | Phase-3 format |
| `output_name` | `mngstyle_v1` | → `mngstyle_v1.safetensors` |

**Step math:** with effective batch 4 → `optimizer_steps = 876 × 10 / 4 ≈ 2,190`. A step =
one optimizer update (one effective batch), NOT one image. ~2,000–2,500 is the style-LoRA
sweet spot. Tune from samples + validation curve.

**8 GB OOM playbook (if it won't fit):** ensure `cache_latents_to_disk` + gradient
checkpointing are on → drop `train_batch_size` to 1 (raise `gradient_accumulation_steps` to
4 to keep effective batch 4) → as a last resort, lower `network_dim` to 32.

---

## 7. Statistics, graphs & evaluation (required)
Enable **TensorBoard logging** (`--log_with tensorboard --logging_dir output/logs/tensorboard`)
and a plotting script that **saves every graph as a PNG into `output/stats/`** (plus
`metrics.csv` and `training_report.md`). Produce:
1. **Training-loss curve** (per step, smoothed) — primary trend.
2. **Learning-rate schedule** curve.
3. **Validation-loss overlaid on training loss** — the key **overfitting** signal (val loss
   flattens/rises while train loss falls → pick the earlier epoch). Compute val loss on the
   held-out set each epoch; if the kohya version lacks native validation, run a small manual
   eval pass over `val/`.
4. **Per-epoch sample-image grids** — for a style LoRA, the most important judge.
5. **Post-training fidelity check:** generate from the held-out **prompts** (with
   `mngstyle`) and show **side-by-side** with the real held-out images.

⚠️ Diffusion training loss is noisy and only weakly tracks quality — rely on the
**validation curve + sample grids**, not the absolute loss.

Sample prompts (vary subjects, use the trigger):
```
mngstyle, a wolf howling at the moon on a cliff
mngstyle, portrait of an old fisherman with a pipe
mngstyle, a futuristic city skyline at night
```
Negative: `color, colored, low contrast, blurry, photo, 3d render`

---

## 8. Runbook (steps, in order)
1. **Verify GPU** — `nvidia-smi`; then in `train_venv`, confirm `torch.cuda.is_available()`
   is True, print device name (RTX 5060), and run a tiny GPU tensor op. **Do this before
   anything else** — it's the make-or-break.
2. **Create `train_venv`** (Python 3.12) and install **Blackwell-compatible PyTorch** (cu12x
   wheel), then kohya `sd-scripts` + its requirements; non-interactive `accelerate config`
   (single GPU, bf16).
3. **Download base SD 1.5** mirror locally.
4. **Prepare data** — split off ~46 validation pairs (fixed seed), arrange ~876 into
   `img/1_mngstyle/`, assert counts, print sample captions.
5. **Write training config** (TOML/args) from the variables, incl. TensorBoard logging +
   per-epoch sampling.
6. **Train** — `accelerate launch train_network.py ...`, **teeing all output to
   `output/logs/train_log.txt`**; write the config to `output/config/`; checkpoint each
   epoch to `output/lora/checkpoints/`.
7. **Graphs & evaluation** — render loss/LR/validation curves + per-epoch sample grids +
   held-out side-by-side; **save plots to `output/stats/`, sample grids to
   `output/samples/`, and a `metrics.csv` + `training_report.md`**; help pick the best epoch.
8. **Export + auto-handoff** — copy the chosen LoRA to `output/lora/mngstyle_v1.safetensors`,
   then **auto-write `PHASE2_HANDOFF.md`** (see §8a).

### 8a. REQUIRED: auto-generate `PHASE2_HANDOFF.md` for Phase 3
At the end, **write a markdown handoff** populated **programmatically from the actual run**
(not hard-coded), save it to **`output/PHASE2_HANDOFF.md`** (and copy to `agent_inference/`),
and print it. It must contain:
- **Trained LoRA:** exact filename + local path.
- **Chosen checkpoint:** which **epoch** and **why** (val-loss + sample notes).
- **Base model:** exact SD 1.5 mirror id used.
- **Inference parity:** `clip_skip` (=1), `resolution` (=512), note to use hires-fix for
  higher-res output.
- **LoRA architecture:** rank/alpha (64/32).
- **Trigger + prompting:** `mngstyle` at the front; style description; recommended LoRA
  **weight range** (~0.7–1.0, tune); known-good negative prompt; 2–3 example prompts.
- **Training facts:** ~876 train / ~46 val, total steps, key hyperparameters, and
  **observations** (which epoch overfit, artifacts).
- **"How to use in Phase 3":** load base SD 1.5 → apply LoRA at the recommended weight →
  set clip_skip/res → prepend `mngstyle`.

---

## 9. Gotchas
- **Blackwell PyTorch** — must be a cu12.x build supporting `sm_120`; verify GPU before
  installing the rest.
- **8 GB VRAM** — keep `cache_latents_to_disk` + gradient checkpointing on; use the OOM
  playbook in §6 if needed.
- **Don't over-train** — train 10 epochs but PICK the best by validation curve + samples.
- **Phase-3 parity** — base model / clip_skip(=1) / resolution(=512) must be reused at
  inference. Hires-fix/upscaling adds detail above 512.
- **WSL I/O** — reading thousands of files from `/mnt/c/...` is slower than native ext4;
  optionally copy the dataset into `~/` for the training run.

---

## 10. Coding requirements
- Reproducible WSL commands + one config holding every editable value; well-commented.
- Clear progress + assertions (GPU present, dataset counts).
- No hard-coded secrets. **Never edit caption text.**
- Steps safe to re-run; training resumable from the latest checkpoint.
- **Every artifact** — training log, LoRA + per-epoch checkpoints, config, stats/plots,
  sample grids, metrics, report, handoff — is written **under `output/` only**. No scattered
  files elsewhere; the output folder is a complete, self-contained record of the run.
