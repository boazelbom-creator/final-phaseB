# PRD — colab_train (Phase 2)
## Local LoRA Training for the Manga-Style Model

---

## 1. Overview

**Goal:** Train a **style LoRA** for Stable Diffusion 1.5 on the 922 image/caption pairs
produced in Phase 1, **locally in WSL on an RTX 5060 8 GB GPU**, and output a
`mngstyle_v1.safetensors` LoRA (plus full logs, statistics, plots, and an auto-generated
Phase-3 handoff) into a single `output/` folder.

**Entry point:** `bash run_phase2.sh` (orchestrates the stages; long-running steps can also
be run individually).

**Input:** `../dataset_enrich/data/train/` — 922 `.png` images, each with a matching `.txt`
caption (`mngstyle, ` + subject). Read directly; **no zipping, no upload, no cloud.**

**Output:** `colab_train/output/` — the LoRA, per-epoch checkpoints, training log,
config, statistics/plots, sample grids, and `PHASE2_HANDOFF.md`.

> Companion docs: **`PHASE2_LOCAL_PROMPT.md`** (build spec) and **`PHASE1_HANDOFF.md`**
> (carry-over context). This PRD is the authoritative requirements document.

---

## 2. Context

### Broader project (3 phases)
This is **Phase 2 of 3**:
1. **dataset_enrich** (done) — produced the 922-pair training set.
2. **colab_train** (this) — train the LoRA **locally** (folder name is legacy; not Colab).
3. **agent_inference** — local: SD 1.5 + the trained LoRA + a Claude agent.

### Carry-over facts (from Phase 1) that constrain this phase
- **Style LoRA, not subject.** One uniform style (bold B&W manga line art, high contrast,
  cream paper) across many subjects. Must learn the **style** and generalize. Keep variety.
- **Trigger `mngstyle`** is the front token of every caption → pin with `keep_tokens: 1`.
- **Captions are final** — never edit caption text.
- **LoRA ↔ SD:** a LoRA is weight-deltas on a base SD model. SD 1.5 is loaded during
  training *and* inference; base model / `clip_skip` / resolution must match Phase 3.

---

## 3. Project structure

```
colab_train/
    PRD.md                     # this file
    PHASE2_LOCAL_PROMPT.md     # build spec
    PHASE1_HANDOFF.md          # carry-over context

    run_phase2.sh              # orchestrator (runs the stages in order)
    step1_setup_env.sh         # create train_venv, install Blackwell PyTorch + kohya
    step2_prepare_data.py      # validation split + kohya folder arrangement + asserts
    step3_train.sh             # accelerate launch train_network.py (tee'd to log)
    step4_evaluate.py          # parse logs -> plots, metrics.csv, sample grids, report
    step5_handoff.py           # auto-generate PHASE2_HANDOFF.md from the run

    config/
        train_config.toml      # the kohya training config (generated from the spec)

    train_venv/                # dedicated venv (gitignored)
    sd-scripts/                # cloned kohya trainer (gitignored)
    output/                    # ALL run artifacts (see §7)
    train.zip                  # legacy: dataset zip, only if training elsewhere
```

---

## 4. Environment & setup

- **OS/shell:** Windows 11 + **WSL2 (Ubuntu)**; all work in WSL bash.
- **GPU:** **RTX 5060 Laptop, 8 GB** — Blackwell, compute capability **sm_120**, driver
  576.65, **CUDA 12.9** (confirmed visible via `nvidia-smi` in WSL).
- **Python:** 3.12 inside a dedicated **`train_venv`** (separate from the Phase-1 pipeline
  venv).
- **PyTorch:** MUST be a build supporting Blackwell `sm_120` — a recent **CUDA 12.x** wheel
  (e.g. cu128, torch ≥ 2.7). **Gate:** before anything else, confirm
  `torch.cuda.is_available()` is `True`, print the device name, and run a tiny GPU tensor op.
- **Trainer:** kohya-ss **`sd-scripts`** (`train_network.py`) cloned locally + its
  requirements; `accelerate` configured non-interactively (single GPU, bf16).
- **Base model:** Stable Diffusion 1.5 mirror (the `runwayml` repo was removed — use e.g.
  `stable-diffusion-v1-5/stable-diffusion-v1-5`), downloaded once to a local models dir / HF
  cache. Editable variable.
- **No cloud:** no Colab, no Google Drive, no uploads. Inputs and outputs are local.

---

## 5. Configuration (`config/train_config.toml`)

All editable values live in one config; the table below is **locked with the user**.

| Param | Value | Note |
|---|---|---|
| `resolution` | 512 | SD 1.5 native (source images are 1024, downscaled) |
| `network_module` | `networks.lora` | standard LoRA |
| `network_dim` (rank) | 64 | capacity for style detail |
| `network_alpha` | 32 | half of rank |
| `train_batch_size` | 2 | fits 8 GB |
| `gradient_accumulation_steps` | 2 | → **effective batch 4** |
| `max_train_epochs` | 10 | save every epoch, pick the best |
| `learning_rate` (unet) | 5e-5 | lowered for the larger dataset |
| `text_encoder_lr` | 2.5e-5 | half of unet |
| `lr_scheduler` | cosine | |
| `optimizer_type` | AdamW8bit | low VRAM |
| `mixed_precision` | bf16 | Blackwell-friendly, stabler than fp16 |
| `gradient_checkpointing` | true | needed for 8 GB |
| `cache_latents` + `cache_latents_to_disk` | true | frees VAE VRAM, faster |
| attention | xformers or sdpa | memory-efficient |
| `caption_extension` | `.txt` | our captions |
| `keep_tokens` | 1 | pins `mngstyle` to the front |
| `shuffle_caption` | true | light regularization |
| `clip_skip` | 1 | **record for Phase 3** |
| `noise_offset` | 0.05 | high-contrast B&W |
| `save_every_n_epochs` | 1 | per-epoch checkpoints |
| `save_model_as` | safetensors | Phase-3 format |
| `output_name` | `mngstyle_v1` | → `mngstyle_v1.safetensors` |
| `seed` | fixed | reproducibility |

**Step math:** `optimizer_steps = (876 train × 1 repeat × 10 epochs) / 4 effective batch ≈
2,190`. A step = one optimizer update (one effective batch), not one image. Sweet spot for a
style LoRA is ~2,000–2,500 steps.

**8 GB OOM playbook:** keep `cache_latents_to_disk` + gradient checkpointing on → drop
`train_batch_size` to 1 (raise `gradient_accumulation_steps` to 4) → last resort, rank 32.

---

## 6. Pipeline stages

### STEP 1 — `step1_setup_env.sh`
Create `train_venv` (3.12) → install **Blackwell-compatible PyTorch** → verify CUDA sees the
5060 (hard gate) → clone & install kohya `sd-scripts` → non-interactive `accelerate config`
→ download the SD 1.5 base model.

### STEP 2 — `step2_prepare_data.py`
From `../dataset_enrich/data/train/`: hold out **~46 pairs (5%, fixed seed)** into
`output/val_set/`; arrange the remaining **~876** into `dataset/img/1_mngstyle/`.
**Assert** train + val == 922; print sample captions confirming `mngstyle` is at the front.

### STEP 3 — `step3_train.sh`
`accelerate launch train_network.py` with `config/train_config.toml`, **teeing all stdout +
stderr to `output/logs/train_log.txt`**, TensorBoard logging to `output/logs/tensorboard/`,
per-epoch checkpoints to `output/lora/checkpoints/`, and per-epoch sample generation.
Resumable from the latest checkpoint after an interruption.

### STEP 4 — `step4_evaluate.py`
Parse logs/TensorBoard → write to `output/stats/`: **training-loss curve**, **LR-schedule
curve**, **validation-loss overlaid on training loss** (overfitting signal), per-epoch
**sample grids** (`output/samples/`), `metrics.csv`, and a `training_report.md` (final/best
losses, recommended best epoch, timings). Run the **held-out fidelity check** (generate from
val prompts with `mngstyle`, show side-by-side with the real val images).

### STEP 5 — `step5_handoff.py`
Auto-generate **`PHASE2_HANDOFF.md`** (see §9) populated programmatically from the run; save
to `output/` and copy to `../agent_inference/`.

### Orchestrator — `run_phase2.sh`
Runs the stages in order with clear headers; tolerant of re-runs; prints total elapsed time.

---

## 7. Output folder (single source of truth)

**Every artifact is written under `output/` — nothing scattered elsewhere.**

```
output/
  lora/
    mngstyle_v1.safetensors        # final chosen LoRA
    checkpoints/                   # mngstyle_v1-000001.safetensors ... (per epoch)
  logs/
    train_log.txt                  # full captured training messages (stdout+stderr)
    tensorboard/                   # event files
  config/
    train_config.toml              # exact config used
    resolved_params.json           # hyperparameters + base model + seed
  stats/
    loss_curve.png  lr_schedule.png  val_loss.png
    metrics.csv                    # per-step/epoch loss, val loss, lr
    training_report.md             # human-readable summary
  samples/
    epoch_01.png ... epoch_10.png  # per-epoch sample grids
  val_set/                         # the ~46 held-out validation pairs
  PHASE2_HANDOFF.md                # auto-generated (also copied to ../agent_inference/)
```

---

## 8. Statistics & evaluation (required)

- **Training-loss curve** (smoothed) and **LR-schedule** curve.
- **Validation loss** computed each epoch on the held-out set, **overlaid on training loss**
  — the primary **overfitting** signal; used to choose the best epoch.
- **Per-epoch sample grids** with the trigger and varied subjects — the main qualitative
  judge for a style LoRA. Negative prompt: `color, colored, low contrast, blurry, photo, 3d
  render`.
- **Held-out fidelity check** — generate from validation prompts and compare side-by-side
  with the real validation images.
- ⚠️ Diffusion training loss is noisy and only weakly tracks quality — decisions rely on the
  **validation curve + samples**, not absolute loss.

**Best-epoch selection:** pick the checkpoint just before validation loss flattens/rises and
where samples look best — not automatically the last epoch.

---

## 9. Phase-3 handoff (auto-generated)

`step5_handoff.py` writes `PHASE2_HANDOFF.md` from the actual run, containing: trained LoRA
filename + path; chosen epoch + rationale; exact base model id; **inference parity**
(`clip_skip` = 1, `resolution` = 512, use hires-fix for higher res); rank/alpha; trigger
`mngstyle` + style description + recommended LoRA **weight range** (~0.7–1.0) + known-good
negative prompt + example prompts; dataset/step/hyperparameter facts + observations; and a
"How to use in Phase 3" section. Copied into `../agent_inference/` for the next phase.

---

## 10. Coding requirements & success criteria

**Requirements**
- One config holds every editable value; scripts are well-commented with clear `print()`
  progress and assertions (GPU present, dataset counts).
- No hard-coded secrets; **never edit caption text**.
- Steps are re-runnable; training resumable from the latest checkpoint.
- **All artifacts under `output/` only** — a complete, self-contained record of the run.

**Success criteria**
- `torch.cuda.is_available()` is True on the 5060; training runs to completion without OOM.
- `output/` contains the LoRA + checkpoints + log + config + stats/plots + samples + report
  + handoff.
- Sample grids show the **B&W manga style applied to varied subjects** with the `mngstyle`
  trigger; a sensible best epoch is identifiable from the validation curve.
- `PHASE2_HANDOFF.md` is generated with accurate, run-derived values for Phase 3.

---

## 11. Risks & gotchas

- **Blackwell PyTorch** — must be a cu12.x build supporting `sm_120`; verify the GPU before
  installing the rest of the stack. (Colab Pro remains a fallback if local setup stalls.)
- **8 GB VRAM** — rely on cache-latents + gradient checkpointing; use the §5 OOM playbook.
- **Over-training** — train 10 epochs but select the best by validation + samples.
- **Phase-3 parity** — reuse base model / clip_skip / resolution at inference, or the style
  won't reproduce.
- **WSL I/O** — many-small-file reads from `/mnt/c/...` are slower than native ext4;
  optionally stage the dataset in `~/` for the run.
