# k2lora: character LoRA for Krea 2, end to end

Point it at a folder of images of one character. It cleans the images, writes captions automatically,
trains a LoRA on **Krea 2 Raw**, tests it on **Krea 2 Turbo**, and writes an HTML report.

Each GPU step runs where you choose: on **your own NVIDIA GPU**, or on a rented cloud GPU on **Modal**, where your
machine only uploads, polls and downloads. You can mix them, for example captions on your GPU and training on Modal.

```
images/ ──prepare──▶ dataset/ ──caption──▶ *.txt + profile ──audit──▶ audit.md
                                  │                                   │
             Claude API │ Qwen3-VL (your GPU / Modal)                 ▼
                                    train (ostris/ai-toolkit, arch=krea2, Krea-2-Raw; your GPU / Modal H100 / fal)
                                                                      ▼
                    LoRA .safetensors ──eval (Krea-2-Turbo, 8 steps, with vs without LoRA)──▶ report.html
```

Krea's guidance for Krea 2 is to **train LoRAs on Raw and run them on Turbo**. This pipeline follows that.
Training uses [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit)'s built-in `krea2` architecture at a pinned
version (0.14.2): the `ostris/aitoolkit:0.14.2` Docker image, or the same commit for a native install.

## Stages

| stage | what happens | where it runs |
|---|---|---|
| `prepare` | EXIF fix, alpha flattening, upscales small images to a 512 px short side (`prepare.min_side`; Lanczos, from as low as `prepare.upscale_min_side`, 128), rejects anything smaller / extreme-aspect / corrupt files, removes exact and near duplicates (perceptual hash), downsizes to 2048px, numbered output + `manifest.jsonl`. Prints why images were dropped and stops if fewer than `prepare.min_images` (5) survive | CPU |
| `caption` | **Pass 1:** a vision model looks at a sample of the set and writes a *character profile*: fixed identity traits vs. things that vary, class word, trigger suggestion, test prompts, dataset warnings. **Pass 2:** one natural-language caption per image that starts with the trigger, describes everything that should stay controllable (outfit, pose, expression, framing, setting, lighting, medium), and leaves out the fixed identity so the trigger learns it. Every answer is validated against a schema, and unusable images (other people, watermarks, blur, collages) are flagged. A deterministic linter then checks every caption. | Claude API, Qwen3-VL on **your GPU**, or Qwen3-VL on Modal |
| `audit` | balance report: shot types, views, media, backgrounds and outfits, captions to review, warnings → `audit.md` | CPU |
| `train` | ai-toolkit on Krea 2 Raw. The job runs detached, so it keeps going if the CLI stops; progress, loss and ETA come from `status.json`. If it dies part-way, `k2lora train` resumes from the newest checkpoint. | **your GPU**, Modal, or fal.ai |
| `fetch` | puts the final LoRA at `runs/<project>/<project>_krea2_lora.safetensors` (downloads samples and logs from Modal) | local |
| `eval` | renders every test prompt on Krea 2 Turbo with the LoRA and without it (same seed), using ai-toolkit's inference engine | **your GPU** or Modal |
| `report` | `report.html`: profile, warnings, Turbo with vs. without the LoRA, sample grid by training step, and the dataset with its captions | local |

Every stage writes its result to `runs/<project>/state.json`. Re-running `k2lora run` picks up where the last
run stopped, and caption results are cached per image, so a re-run only redoes what changed.

## Install

```bash
pip install -e ".[all]"        # Python >= 3.10; the k2lora CLI itself never imports torch
```

Krea 2 weights are gated: on huggingface.co, accept the license for **krea/Krea-2-Raw** and **krea/Krea-2-Turbo**.

Then pick where the GPU work runs (or both).

### Option A: your own GPU

Requirements: an NVIDIA GPU and **driver 580 or newer**, because ai-toolkit 0.14.2 uses PyTorch 2.13 with CUDA 13
wheels. Linux, WSL2 and native Windows all work with ai-toolkit (`setup-local` runs ai-toolkit's documented
install on each); k2lora's local mode has been tested on Linux only so far.

| VRAM | training preset (`local.vram_preset: auto`) | what it sets |
|---|---|---|
| 70 GB+ (A100/H100 80GB) | `80gb` | bf16, nothing quantized |
| 40-70 GB (A6000, L40S, 6000 Ada) | `48gb` | bf16, text embeddings cached (text encoder unloaded) |
| 28-40 GB (RTX 5090) | `32gb` | 8-bit transformer and text encoder, cached text embeddings |
| 20-28 GB (RTX 3090 / 4090) | `24gb` | 8-bit + `low_vram` + cached text embeddings (ai-toolkit's own 24 GB recipe) |
| 14-20 GB (RTX 4060 Ti 16GB, 4080) | `16gb` | **4-bit** transformer (`qtype: uint4`), 8-bit text encoder, `low_vram`, cached text embeddings |
| 11-14 GB (RTX 3060 12GB, 4070, 5070) | `12gb` | as 16 GB, with 512/768 buckets only |
| under 11 GB | – | train on Modal and caption locally, or try `12gb` plus `train.layer_offloading: true` (slow) |

Why 12 GB works: Krea 2 Raw's transformer is 12B parameters, about 23 GB in bf16. ai-toolkit's 4-bit weight-only
quantization (`uint4`, groups of 64, any CUDA GPU) brings that to about 6.6 GB. The text encoder is only needed to
encode the captions once, and the VAE latents are cached on disk, so training holds little more than the 4-bit
transformer, the LoRA and gradient-checkpointed activations. The LoRA learns against a 4-bit base (as in QLoRA)
and is then used on the full-precision Turbo model, which costs a little fidelity compared with 8-bit or bf16
training. Loading quantizes the bf16 weights, so we estimate 32 GB or more of system RAM. The first run downloads
Krea 2 Raw (the 23 GB transformer plus the 4B text encoder and the VAE), and the eval downloads Turbo as well.

These presets are starting points built from ai-toolkit's features; k2lora has not measured them on each card.
Any `train.*` memory key you set yourself overrides the preset. If you hit out-of-memory, drop to
`resolutions: [512]`, then try `layer_offloading: true`. The Turbo eval uses the same settings; set
`eval.backend: modal` if it is too slow on your card.

Install ai-toolkit once. `native` (the default) clones it at the pinned commit into `~/ai-toolkit` with its own
venv, separate from k2lora's environment. `local.runner: docker` pulls the official image instead (this needs the
NVIDIA Container Toolkit).

```bash
k2lora setup-local --dry-run   # show the commands
```

```bash
k2lora setup-local
```

```bash
~/ai-toolkit/venv/bin/hf auth login   # or put HF_TOKEN=hf_... in .env
```

Start from [`configs/local.yaml`](configs/local.yaml) (everything local), or set `caption.backend: local`,
`train.backend: local` (eval follows training) in your `k2lora.yaml`.

### Option B: Modal (cloud GPU)

```bash
modal token new
```

```bash
modal secret create huggingface HF_TOKEN=hf_xxx
```

For Claude captions: `ant auth login` (or `export ANTHROPIC_API_KEY=...`). For fal training: `export FAL_KEY=...`.

### Check

```bash
k2lora init ./my_character_images --project mira --name "Mira"
```

```bash
k2lora doctor --local          # GPU, driver, VRAM preset, ai-toolkit env; imports torch there and checks HF access
```

```bash
k2lora doctor --remote         # Modal: deploys the app and checks HF access on a cheap CPU container
```

## Run

```bash
k2lora run --review            # prepare + caption + audit, then stop so you can read audit.md and edit captions
```

```bash
k2lora run                     # train -> fetch -> eval -> report (resumable; Ctrl-C does not stop training)
```

Individual stages: `k2lora prepare | caption [--force] | audit | train [--no-wait] [--force] | status [--log 30] | cancel | fetch [--checkpoints] | eval | report`.

Outputs in `runs/<project>/`:

```
<project>_krea2_lora.safetensors   final LoRA (latest run)
report.html                        open this first
audit.md, character_profile.json, captions.jsonl, sample_prompts.json, aitk_config.yaml
dataset/                           training images + .txt captions
excluded/                          images the captioner rejected, with the reason in captions.jsonl
outputs/<run_id>/dataset/          local runs: exactly what that run trained on
outputs/<run_id>/output/<name>/    samples per step, checkpoints, final LoRA
outputs/<run_id>/train.log, status.json
outputs/<run_id>/eval/             Turbo renders: lora_XX.png vs base_XX.png
```

## How the captioning is done

Captioning a character LoRA well comes down to a few rules, which k2lora enforces:

1. **Prose, not tags.** Krea 2's text encoder is Qwen3-VL, a vision-language model, so it learns from sentences.
   WD14/booru tags suit SD1.5/SDXL-era models, not Krea 2. A strong VLM writes the captions: Claude, or Qwen3-VL,
   which matches Krea 2's own encoder.
2. **Caption what should stay controllable; leave out the identity.** A profile pass over the whole set decides
   which traits are fixed (face, eyes, signature hair) and which vary. Per-image captions describe outfit, pose,
   framing, setting, lighting and medium, and leave the fixed traits for the trigger word to learn.
3. **Structured, validated output.** Each caption comes with labels (shot, view, outfit, setting, issues, keep).
   Claude enforces the schema server-side. Open models get the JSON schema in the prompt, pydantic validates the
   answer, and an invalid answer is retried once with the validation error.
4. **Deterministic checks after the model.** `fix_caption` removes quality tags (`masterpiece`, `8k`) and
   "The image shows" openers. `lint_caption` flags subjective words, identity traits that slipped into a caption,
   tag lists, and captions that are too long or too short. Flagged captions are listed in `audit.md`.
5. **A person reviews before training.** `k2lora run --review` stops after the audit, and you edit the `.txt` files.

The local captioner runs Qwen3-VL-8B-Instruct in a worker process inside the ai-toolkit environment, so the model
loads once per dataset. It runs in bf16 with 22 GB of VRAM or more and in NF4 4-bit below that
(`caption.local_quantize`); on cards under about 10 GB, use `caption.qwen_model: Qwen/Qwen3-VL-4B-Instruct`.
The worker exits when captioning finishes, so the GPU is free for training.

## Using the LoRA

Load it on **Krea 2 Turbo** (8 steps, CFG off) in ComfyUI, ai-toolkit or any Krea 2 runtime that supports LoRAs.
Start the prompt with the trigger and class word, then describe the rest in plain sentences:

```
mira_k2, a woman, sitting on the hood of a vintage car in the desert at golden hour, wind in her jacket, 35mm photograph
```

If identity is weak, try a later checkpoint or LoRA strength 1.1-1.3. If prompts stop being followed (outfit or
background always the same), use an earlier checkpoint. The sample grid in the report shows where that happens.

## Configuration

`k2lora init` writes a commented `k2lora.yaml`. Full reference: [`configs/example.yaml`](configs/example.yaml);
all-local example: [`configs/local.yaml`](configs/local.yaml). The settings that matter most:

- `character.trigger` / `character.name`: the trigger is derived from the name when left empty (`mira_k2`).
- `caption.backend`: `claude` (default, `claude-opus-5-5`), `local` (Qwen3-VL on your GPU), `qwen_modal`
  (Qwen3-VL on a Modal L40S) or `existing` (your own `.txt` files next to the images, still linted).
- `caption.omit_identity_traits`: on by default. Turn it off for very small or inconsistent datasets.
- `train.backend`: `local`, `modal` or `fal`. `train.steps: auto` is about 100 steps per image, clamped to
  1250-3000. Also `rank` (32), `lr` (1e-4), `resolutions` ([512, 768, 1024]) and `gpu` (Modal, H100).
- Memory: `train.quantize`, `qtype` (`qfloat8` or `uint4`), `cache_text_embeddings`, `low_vram`, `layer_offloading`.
  Chosen by `local.vram_preset` for local runs; on Modal, set `quantize: true` for GPUs under 48 GB.
- `local`: `runner` (`native` / `docker`), `aitk_dir`, `python`, `docker_image`, `gpu_index`, `vram_preset`.
- `eval.backend`: `auto` (local when training is local, otherwise Modal), `local` or `modal`.
- `train.backend: fal`: managed training on `fal-ai/krea-2-trainer`. Only `images_data_url`, `steps`, `learning_rate`
  and the `lora_file` output are confirmed from fal's docs. Pass anything else through `train.fal_extra_args`.
  fal lists the price as $0.0028 per step (about $5.60 for 2000 steps).

## Design notes (MLOps)

- **One GPU runtime, two places.** `k2lora/gpu/` (the ai-toolkit runner and the VLM worker) is standard-library only
  and runs unchanged in the Modal container, a local venv, or the Docker image. The k2lora CLI copies it into a small
  runtime folder on `PYTHONPATH`, so ai-toolkit's environment and k2lora's never share packages.
- **Reproducible:** pinned trainer (image tag or commit); the generated `aitk_config.yaml` is kept with each run,
  and local runs keep a snapshot of the dataset they trained on.
- **Detached and resumable:** Modal uses `Function.spawn` with the call id in `state.json`. Locally, the trainer is
  a detached process (its own session) that writes a heartbeat to `status.json`, so `k2lora status` and a re-run
  re-attach, and a crash, reboot or `cancel` resumes from the newest checkpoint. `--force` starts fresh.
- **Fail early:** `doctor --local` and the pre-launch check confirm the `krea2` arch, that PyTorch sees CUDA, and
  Hugging Face access to both gated repos before training starts. On Modal the same check runs on a CPU container.
- **Cheap re-runs:** weights are cached (Hugging Face cache locally, a `<volume>-cache` Volume on Modal). Captions are
  cached by image hash, prompt hash and model.

## Tests

```bash
pip install -e ".[all,dev]" && pytest
```

The tests cover image prep and dedupe, both captioning passes with a fake model, caption normalisation and linting,
the exact Anthropic request shape (a mock HTTP transport runs the real SDK), the ai-toolkit config, VRAM presets, the
Docker command line, and the Modal app definition (importable with only stdlib + modal, as in the container).
End-to-end runs cover two setups:
- a simulated Modal volume with fake GPU functions;
- a fake ai-toolkit `run.py` that trains, crashes on purpose and serves a fake inference engine. It is driven by the
  real detached local runner, so these tests exercise launch, progress parsing, crash and resume, and the eval HTTP
  path.
The local Qwen3-VL client is tested against a fake worker process that speaks the same protocol.

Not yet exercised: a run on a real GPU (locally or on Modal) and live calls to the Anthropic API or fal. Run
`k2lora doctor --local` / `--remote` first; it catches most setup problems before training starts.

## License

Krea 2 weights are under the Krea 2 Community License. Read it before any commercial use; larger companies need
a separate agreement with Krea. ai-toolkit and Qwen3-VL have their own licenses (MIT and Apache-2.0).
