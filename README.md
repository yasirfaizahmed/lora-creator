# k2lora: character LoRA for Krea 2, end to end

Point it at a folder of images of one character. It cleans the images, writes captions automatically,
trains a LoRA on **Krea 2 Raw** on a rented cloud GPU, tests it on **Krea 2 Turbo**, and writes an HTML report.
Your own GPU is never used. Your machine only orchestrates: it uploads, polls and downloads.

```
images/ ──prepare──▶ dataset/ ──caption──▶ *.txt + profile ──audit──▶ audit.md
                                                     │
                          ┌──────────── train (Modal H100, ostris/ai-toolkit, arch=krea2, Krea-2-Raw)
                          ▼
                    LoRA .safetensors ──eval (Krea-2-Turbo, 8 steps, with vs without LoRA)──▶ report.html
```

Krea's guidance for Krea 2 is to **train LoRAs on Raw and run them on Turbo**. This pipeline follows that.
Training uses [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit)'s built-in `krea2` architecture, with the
official Docker image pinned to `ostris/aitoolkit:0.14.2`.

## Stages

| stage | what happens | where it runs |
|---|---|---|
| `prepare` | EXIF fix, alpha flattening, rejects tiny / extreme-aspect / corrupt files, removes exact and near duplicates (perceptual hash), downsizes to 2048px, numbered output + `manifest.jsonl` | local CPU |
| `caption` | **Pass 1:** a vision model looks at a sample of the set and writes a *character profile*: fixed identity traits vs. things that vary, class word, trigger suggestion, test prompts, dataset warnings. **Pass 2:** one natural-language caption per image that starts with the trigger, describes everything that should stay controllable (outfit, pose, expression, framing, setting, lighting, medium), and leaves out the fixed identity so the trigger learns it. Also writes structured labels and flags unusable images (other people, watermarks, blur, collages). | Claude API (default), or Qwen3-VL on a Modal GPU |
| `audit` | balance report: shot types, views, media, backgrounds and outfits, plus warnings → `audit.md` | local CPU |
| `train` | uploads the dataset to a Modal Volume and spawns ai-toolkit on an H100. The job runs detached, so it keeps going if your laptop sleeps or the CLI stops. Progress, loss and ETA come from the volume. | Modal GPU (or fal.ai) |
| `fetch` | downloads the final LoRA, the per-step sample images and the log (`--checkpoints` for every intermediate save) | local |
| `eval` | renders every test prompt on Krea 2 Turbo with the LoRA and without it (same seed), using ai-toolkit's inference engine | Modal GPU |
| `report` | `report.html`: profile, warnings, Turbo with vs. without the LoRA, sample grid by training step, and the dataset with its captions | local |

Every stage writes its result to `runs/<project>/state.json`. Re-running `k2lora run` picks up where the last
run stopped, and caption results are cached per image, so a re-run only pays for what changed.

## Setup (once)

```bash
pip install -e ".[all]"        # Python >= 3.10; this pulls no torch or CUDA
```

Credentials:

```bash
ant auth login                 # Anthropic sign-in for captioning (or export ANTHROPIC_API_KEY=...)
```

```bash
modal token new                # Modal account for the GPU work
```

```bash
modal secret create huggingface HF_TOKEN=hf_xxx
```

Krea 2 weights are gated. On huggingface.co, accept the license for **krea/Krea-2-Raw** and **krea/Krea-2-Turbo**
with the account that owns `HF_TOKEN`. Optional: `export FAL_KEY=...` if you use `train.backend: fal`.

Then check everything. `--remote` deploys the Modal app and checks Hugging Face access on a cheap CPU container
before any GPU time is billed:

```bash
k2lora init ./my_character_images --project mira --name "Mira"
```

```bash
k2lora doctor --remote
```

## Run

```bash
k2lora run --review            # prepare + caption + audit, then stop so you can read audit.md and edit captions
```

```bash
k2lora run                     # train -> fetch -> eval -> report (resumable; Ctrl-C does not stop the remote job)
```

Individual stages: `k2lora prepare | caption [--force] | audit | train [--no-wait] | status [--log 30] | cancel | fetch [--checkpoints] | eval | report`.

Outputs in `runs/<project>/`:

```
<project>_krea2_lora.safetensors   final LoRA (latest run)
report.html                        open this first
audit.md, character_profile.json, captions.jsonl, sample_prompts.json, aitk_config.yaml
dataset/                           training images + .txt captions (exactly what was trained on)
excluded/                          images the captioner rejected, with the reason in captions.jsonl
outputs/<run_id>/output/...        samples per step, checkpoints (--checkpoints), train.log
outputs/<run_id>/eval/             Turbo renders: lora_XX.png vs base_XX.png
```

## Using the LoRA

Load it on **Krea 2 Turbo** (8 steps, CFG off) in ComfyUI, ai-toolkit or any Krea 2 runtime that supports LoRAs.
Start the prompt with the trigger and class word, then describe the rest in plain sentences:

```
mira_k2, a woman, sitting on the hood of a vintage car in the desert at golden hour, wind in her jacket, 35mm photograph
```

If identity is weak, try a later checkpoint or LoRA strength 1.1-1.3. If prompts stop being followed (outfit or
background always the same), use an earlier checkpoint. The sample grid in the report shows where that happens.

## Configuration

`k2lora init` writes a commented `k2lora.yaml`. Full reference: [`configs/example.yaml`](configs/example.yaml).
The settings that matter most:

- `character.trigger` / `character.name`: the trigger is derived from the name when left empty (`mira_k2`).
- `caption.backend`: `claude` (default, `claude-opus-5-5`, structured output), `qwen_modal`
  (Qwen3-VL-8B on a Modal L40S, open weights, no Anthropic key needed) or `existing` (your own `.txt` files next to the images).
- `caption.omit_identity_traits`: on by default. Turn it off for very small or inconsistent datasets.
- `train.steps: auto`: about 100 steps per image, clamped to 1250-3000. Also `rank` (32), `lr` (1e-4),
  `resolutions` ([512, 768, 1024]) and `gpu` (H100).
- `train.quantize: true`: needed on GPUs under 48 GB (for example `gpu: L40S` or `A100-40GB`); costs a little quality.
- `train.backend: fal`: managed training on `fal-ai/krea-2-trainer`. Only `images_data_url`, `steps`, `learning_rate`
  and the `lora_file` output are confirmed from fal's docs. Pass anything else through `train.fal_extra_args`.
  fal lists the price as $0.0028 per step (about $5.60 for 2000 steps). Eval still runs on Modal.

## Design notes (MLOps)

- **Reproducible:** pinned trainer image; the generated `aitk_config.yaml` is kept next to the run;
  every remote run has its own folder `runs/<project>/<timestamp>` on the volume.
- **Detached and resumable:** `Function.spawn`; the call id lives in `state.json`; `status.json` and `train.log` on
  the volume are committed every 3 minutes, which is what `k2lora status` reads.
- **Fail early, before paying:** `check_setup` runs on a CPU container. It checks that the image contains the
  `krea2` arch and that `HF_TOKEN` can read both gated repos.
- **Cheap re-runs:** weights are cached in a separate `<volume>-cache` Volume. Captions are cached by image hash
  and prompt hash.
- **Captioning safety net:** Claude calls use structured outputs, adaptive thinking, prompt caching for the shared
  system prompt, and server-side refusal fallback. A failed image falls back to a minimal caption, and the audit lists it.

## Tests

```bash
pip install -e ".[all,dev]" && pytest
```

The tests cover image prep and dedupe, both captioning passes with a fake model, caption normalisation, the exact
Anthropic request shape (a mock HTTP transport runs the real SDK), the ai-toolkit config, the Modal app definition
(importable with only stdlib + modal, as in the container), and a full `run` against a simulated Modal volume and
GPU functions.

Not yet exercised: a live run on Modal / fal / the Anthropic API. The first real run is the end-to-end check;
`k2lora doctor --remote` catches most setup problems before the GPU starts.

## License

Krea 2 weights are under the Krea 2 Community License. Read it before any commercial use; larger companies need
a separate agreement with Krea.
