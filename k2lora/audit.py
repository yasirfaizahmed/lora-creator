"""Stage 3: dataset audit. Turns the structured labels into a balance report and warnings."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .caption.pipeline import training_images
from .config import PipelineConfig
from .prepare import read_manifest


def _dist(counter: Counter, total: int) -> str:
    return ", ".join(f"{k} {v} ({100 * v / total:.0f}%)" for k, v in counter.most_common()) or "-"


def run_audit(cfg: PipelineConfig) -> tuple[str, list[str]]:
    manifest = read_manifest(cfg)
    records = [json.loads(l) for l in (cfg.run_dir / "captions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train = training_images(cfg)
    n = len(train)
    labels = [r["label"] for r in records if r.get("label") and not r.get("excluded")]
    warnings: list[str] = []

    if n < 8:
        warnings.append(f"Only {n} training images. 15-40 varied images gives much better identity and flexibility.")
    elif n > 150:
        warnings.append(f"{n} images is a lot for one character; consider pruning near-identical shots.")

    shots = Counter(l["shot"] for l in labels)
    views = Counter(l["view"] for l in labels)
    media = Counter(l["medium"].lower() for l in labels)
    settings = Counter(l["setting"].lower() for l in labels)
    outfits = Counter(l["outfit"].lower() for l in labels)
    if labels:
        top_shot, top_n = shots.most_common(1)[0]
        if top_n / len(labels) > 0.6:
            warnings.append(f"{100 * top_n / len(labels):.0f}% of images are '{top_shot}' shots; add other framings so the LoRA can render the full character.")
        if views.get("front", 0) / len(labels) > 0.8:
            warnings.append("Over 80% front views; add three-quarter / profile / back views.")
        if len(settings) <= 2 and len(labels) >= 8:
            warnings.append("Very few distinct backgrounds; the LoRA may bake the background into the character.")
        if len(outfits) == 1 and len(labels) >= 8:
            warnings.append("A single outfit in every image; it will be hard to change outfits at inference.")
    issues = Counter(i.lower() for l in labels for i in l.get("issues", []))
    failed = [r["image"] for r in records if r.get("error")]
    if failed:
        warnings.append(f"{len(failed)} image(s) fell back to a minimal caption because captioning failed: {', '.join(failed[:5])}")
    excluded = [r["image"] for r in records if r.get("excluded")]
    linted = [r for r in records if r.get("lint") and not r.get("excluded")]
    if linted:
        warnings.append(f"{len(linted)} caption(s) need a look (see 'Caption review' in audit.md).")

    profile = {}
    pp = cfg.run_dir / "character_profile.json"
    if pp.exists():
        profile = json.loads(pp.read_text())["profile"]
        warnings.extend(f"Captioner: {w}" for w in profile.get("dataset_warnings", []))
    prompts = json.loads((cfg.run_dir / "sample_prompts.json").read_text())

    lines = [
        f"# Dataset audit: {cfg.project}",
        "",
        f"- Trigger: `{prompts['trigger']}`  (class word: {prompts['class_word']})",
        f"- Inputs: {len(manifest)} | kept after prepare: {sum(e.status == 'kept' for e in manifest)} | "
        f"duplicates: {sum(e.status == 'duplicate' for e in manifest)} | rejected: {sum(e.status == 'rejected' for e in manifest)}",
        f"- Excluded by captioner: {len(excluded)} | **training images: {n}**",
        "",
    ]
    if profile:
        lines += ["## Character profile", "", profile.get("identity_summary", ""), "",
                  "Identity traits (absorbed by the trigger): " + "; ".join(profile.get("identity_traits", [])), ""]
    if labels:
        lines += [
            "## Balance",
            "",
            f"- Shots: {_dist(shots, len(labels))}",
            f"- Views: {_dist(views, len(labels))}",
            f"- Media: {_dist(media, len(labels))}",
            f"- Distinct settings: {len(settings)} | distinct outfits: {len(outfits)}",
            f"- Issues flagged: {_dist(issues, len(labels)) if issues else 'none'}",
            "",
        ]
    lines += ["## Warnings", ""] + ([f"- {w}" for w in warnings] or ["- none"]) + [""]
    if linted:
        lines += ["## Caption review", "",
                  "Automatic checks flagged these captions. Edit the .txt files in the dataset folder if you agree, "
                  "then continue (`k2lora run`).", ""]
        lines += [f"- `{r['image']}`: {'; '.join(r['lint'])}" for r in linted] + [""]
    lines += ["## Captions", ""] + [f"- `{p.name}`: {p.with_suffix('.txt').read_text(encoding='utf-8').strip()}" for p in train]
    report = "\n".join(lines) + "\n"
    (cfg.run_dir / "audit.md").write_text(report, encoding="utf-8")
    return report, warnings


def audit_path(cfg: PipelineConfig) -> Path:
    return cfg.run_dir / "audit.md"
