# Phase 1 → Phase 2 Handoff

> Read this first. It carries everything decided/produced in Phase 1 that Phase 2
> (local LoRA training in WSL) needs. The companion file **`PHASE2_LOCAL_PROMPT.md`** is
> the build spec for the training setup — use them together.

---

## TL;DR — what to do in Phase 2
1. Take the **922 image/caption pairs** from Phase 1 (at `dataset_enrich/data/train/`).
2. Train **locally in WSL on the RTX 5060 8 GB** — no Colab, no upload; the data's already
   on disk. (The `train.zip` here is only needed if you ever train elsewhere.)
3. Follow `PHASE2_LOCAL_PROMPT.md` to set up kohya `sd-scripts` + Blackwell PyTorch and
   train a **style LoRA** on **SD 1.5 @ 512** (rank 64, effective batch 4, 10 epochs,
   ~46-image validation holdout, loss/val graphs).
4. Output `mngstyle_v1.safetensors` (+ checkpoints) to a local `output/` dir for Phase 3.

---

## The dataset (Phase 1 deliverable)
- **Location:** `C:\dev\courseAI\project\dataset_enrich\data\train\`
- **922 images** (`.png`) each with a **matching `.txt` caption** (same basename).
- Already filtered (resolution/sharpness/brightness/dedup/text), color-screened to
  black-and-white, and manually reviewed by the user. **Training-ready as-is — do not
  re-filter or re-caption.**
- Source funnel: 1047 raw → 970 auto-filtered → 922 after manual review.

## Style — what the LoRA must learn
- **Bold black & white manga line art, high contrast, on cream/sepia paper.**
- This style is **uniform across the whole set**; that uniformity IS the thing to learn.
- **Subjects vary widely on purpose** (men & women portraits, animals, architecture,
  vehicles, food, landscapes). This is a **STYLE LoRA**, not a subject/character LoRA —
  it must apply the style to *any* subject. Keep subject diversity; do not collapse it.

## Captioning — already done, don't change it
- Every caption = **`mngstyle, ` + the original subject description, verbatim**.
  Example: `mngstyle, Portrait of a jazz musician playing a saxophone under a streetlight. Super bold line portrait illustrations.`
- **`mngstyle` is the trigger word** — the handle used to invoke the style at inference.
- Rationale (decided in Phase 1): for a style LoRA you describe what *varies* (subject)
  and bind the *constant* (style) to a trigger word. We deliberately **rejected** verbose
  Claude enrichment (added no signal, risked hallucination, cost money).
- **Training implication:** set **`keep_tokens: 1`** so caption shuffling never moves
  `mngstyle` off the front.

## Recommended training setup (LOCKED — full details in PHASE2_LOCAL_PROMPT.md)
- **Base model:** Stable Diffusion **1.5 @ 512** (SD 1.5 is natively 512 → reliable;
  Phase 3 adds detail via hires-fix). Source images are 1024×1024, downscaled to 512.
  NOTE: the old `runwayml/stable-diffusion-v1-5` HF repo was removed — use a mirror
  such as `stable-diffusion-v1-5/stable-diffusion-v1-5`.
- **Trainer:** kohya-ss `sd-scripts` `train_network.py` (reads our image+`.txt` format).
- **Folder layout for kohya:** `.../img/1_mngstyle/` (1 repeat — 922 imgs is plenty).
- **Validation split:** hold out **~5% (~46 images, fixed seed)** for a val-loss
  overfitting signal + a visual fidelity check. Trains on the remaining ~876.
- **Key params (locked, 8 GB-tuned):** `network_dim 64 / alpha 32`, lr **5e-5** (TE
  **2.5e-5**), **batch 2 + gradient_accumulation 2 = effective batch 4**, cosine, AdamW8bit,
  **bf16**, gradient checkpointing, **cache_latents_to_disk** (needed for 8 GB), **10 epochs**
  (save every epoch, **pick the best** — ~2,190 opt steps = 876×10/4), `keep_tokens: 1`,
  `caption_extension: .txt`, noise_offset 0.05, `clip_skip 1`, save as safetensors.
- **Statistics required:** TensorBoard loss curve, LR schedule, **validation-loss overlay
  (overfitting signal)**, per-epoch sample grids, held-out side-by-side fidelity check.
- **Don't over-train.** A "step" = one batch, not one image. ~2,000–2,500 steps is the
  sweet spot; pick the best epoch by **val-loss + samples**, not the last.
- **Sample prompts** (monitor with the trigger): `mngstyle, a wolf howling at the moon`,
  `mngstyle, portrait of an old fisherman`. Negative: `color, blurry, photo, 3d render`.

## Environment & logistics
- **Training runs LOCALLY in WSL2 (Ubuntu)** on the **RTX 5060 Laptop 8 GB** (Blackwell
  `sm_120`, driver 576.65, CUDA 12.9 — confirmed visible via `nvidia-smi`). No Colab.
- **PyTorch must support Blackwell `sm_120`** — install a recent CUDA 12.x wheel (e.g.
  cu128, torch ≥ 2.7) in a dedicated `train_venv`; verify `torch.cuda.is_available()` FIRST.
- **Inputs & outputs are local** — the trainer reads `dataset_enrich/data/train/` directly;
  **ALL outputs** (training log, LoRA + per-epoch checkpoints, config, stats/plots, sample
  grids, metrics, report, handoff) go under a single local `output/` dir. No upload, no Drive.
- **Cloud storage = Google Drive**, NOT OneDrive (OneDrive caused a sync/quota incident in
  Phase 1 — keep dev work off it).
- **Project lives at `C:\dev\courseAI\project\`** (moved out of OneDrive). WSL:
  `/mnt/c/dev/courseAI/project/`.
- **GitHub (Phase 1 code):** https://github.com/boazelbom-creator/final-phaseA
- **8 GB note:** SD 1.5 LoRA @ 512 fits with batch 2 + cache-latents + gradient
  checkpointing. Colab Pro (L4/A100) remains a fallback if local setup stalls.

## Phase 3 parity — the training run AUTO-WRITES these
Phase 3 (`agent_inference`: local SD + LoRA + Claude agent) must reproduce the exact
training conditions or the style won't render. Per `PHASE2_LOCAL_PROMPT.md §8a`, the
training run **auto-generates `PHASE2_HANDOFF.md`** at the end with the real run values —
saved into `agent_inference/` for the Phase 3 session. It captures (at minimum):
- LoRA filename (`mngstyle_v1.safetensors`)
- **Base model** used (the exact SD 1.5 mirror)
- **clip_skip** = 1
- **resolution** = 512 (use hires-fix/upscaling for higher-res output)
- **Trigger word** = `mngstyle`

## Decisions already made (don't re-litigate)
- Resolution **512**, rank **64**, **10 epochs** (save-all/pick-best), **~46-image
  validation holdout**, **effective batch 4** (batch 2 + grad-accum 2 on 8 GB), **local
  training on the RTX 5060** (not Colab). Still open: pick the exact SD 1.5 mirror checkpoint
  and lock it for Phase 3; confirm Blackwell-compatible PyTorch installs cleanly.

---

## How the pieces connect (summary)
- **Data** → read locally from `dataset_enrich/data/train/` → ~46 held out for validation →
  rest arranged for kohya. No zip/upload needed for local training.
- **Hyperparameters / trigger / style** → in the training config (from
  `PHASE2_LOCAL_PROMPT.md` + this handoff). The trigger is also already inside the captions.
- **Phase 3** → receives the auto-generated `PHASE2_HANDOFF.md` + the `.safetensors` LoRA.
