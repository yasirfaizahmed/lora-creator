"""Stage 2: auto-label the dataset.

Writes, inside the run directory:
  character_profile.json  - what the character is (pass 1)
  dataset/<image>.txt     - one training caption per image (what ai-toolkit reads)
  captions.jsonl          - per-image structured labels (shot, view, outfit, issues, lint, ...)
  sample_prompts.json     - test prompts used for training samples and Turbo evaluation
  excluded/               - images the captioner flagged as unusable (when drop_flagged)
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from ..config import PipelineConfig, derive_trigger
from ..prepare import read_manifest
from .backends import VisionBackend, make_backend
from .lint import fix_caption, lint_caption
from .prompts import PROFILE_SYSTEM, caption_system, caption_user_text, profile_user_text
from .schema import TRIGGER_PLACEHOLDER, CharacterProfile, ImageCaption

log = logging.getLogger(__name__)

_PLACEHOLDER_RE = re.compile(r"\[\s*trigger\s*\]|\{\s*trigger\s*\}|<\s*trigger\s*>", re.I)

DEFAULT_TEST_PROMPTS = [
    "[trigger], a {cls}, walking down a rain-soaked neon-lit street at night, reflections on the pavement, cinematic photograph",
    "[trigger], a {cls}, close-up portrait, soft studio lighting, plain light grey background",
    "[trigger], a {cls}, sitting in a cosy cafe reading a paperback book, warm afternoon light through the window",
    "[trigger], a {cls}, standing in a field of wildflowers, loose watercolor illustration",
    "[trigger], a {cls}, wearing a heavy winter coat and scarf, snow falling in a quiet mountain village",
    "[trigger], a {cls}, full body, mid-jump on a sunny beach, low angle, vivid colors",
]


@dataclass
class CaptionSummary:
    trigger: str
    class_word: str
    total: int
    captioned: int
    cached: int
    failed: int
    excluded: int
    lint_flagged: int = 0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finalize_caption(text: str, trigger: str, class_word: str) -> str:
    """Substitute the placeholder and guarantee the caption starts with the trigger exactly once."""
    text = " ".join(text.replace("\n", " ").split())
    text = _PLACEHOLDER_RE.sub(trigger, text)
    if trigger not in text:
        text = f"{trigger}, a {class_word}, {text[0].lower() + text[1:] if text else ''}".rstrip(", ")
    elif not text.startswith(trigger):
        # Move the subject to the front: "A photo of mira_k2 ..." -> "mira_k2, a woman. A photo of the woman ..."
        text = f"{trigger}, a {class_word}. " + text.replace(trigger, f"the {class_word}", 1)
    first = text.index(trigger) + len(trigger)
    text = text[:first] + text[first:].replace(trigger, f"the {class_word}")
    return text.strip()


def resolve_trigger(cfg: PipelineConfig, profile: CharacterProfile | None) -> str:
    if cfg.character.trigger:
        return cfg.character.trigger
    if cfg.character.name:
        return derive_trigger(cfg.character.name, cfg.project)
    if profile and re.match(r"^[a-z0-9][a-z0-9_]{2,15}$", profile.suggested_trigger.strip().lower()):
        return profile.suggested_trigger.strip().lower()
    return derive_trigger("", cfg.project)


def _evenly_spaced(items: list, k: int) -> list:
    if len(items) <= k:
        return list(items)
    step = len(items) / k
    return [items[int(i * step)] for i in range(k)]


def _restore_excluded(cfg: PipelineConfig) -> None:
    excl = cfg.run_dir / "excluded"
    if not excl.is_dir():
        return
    for f in excl.iterdir():
        if f.is_file() and f.suffix != ".txt":
            shutil.move(str(f), cfg.dataset_dir / f.name)
    shutil.rmtree(excl)


def _load_cache(path: Path) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("cache_key") and rec.get("label"):
                    cache[rec["cache_key"]] = rec
    return cache


def build_test_prompts(cfg: PipelineConfig, profile: CharacterProfile | None, trigger: str, class_word: str) -> list[str]:
    prompts = list(profile.test_prompts) if profile else []
    prompts = [p for p in prompts if _PLACEHOLDER_RE.search(p)]
    for p in DEFAULT_TEST_PROMPTS:
        if len(prompts) >= cfg.caption.num_test_prompts:
            break
        prompts.append(p.format(cls=class_word))
    prompts = prompts[: cfg.caption.num_test_prompts] + list(cfg.eval.extra_prompts)
    return [finalize_caption(p, trigger, class_word) for p in prompts]


def run_captioning(cfg: PipelineConfig, backend: VisionBackend | None = None) -> CaptionSummary:
    cc = cfg.caption
    _restore_excluded(cfg)

    manifest = {e.output: e for e in read_manifest(cfg) if e.status == "kept" and e.output}
    images = [cfg.dataset_dir / name for name in sorted(manifest)]
    images = [p for p in images if p.exists()]
    if not images:
        raise RuntimeError("no prepared images; run the prepare stage first")

    # ---------------------------------------------------------------- existing captions
    if cc.backend == "existing":
        trigger = resolve_trigger(cfg, None)
        class_word = cfg.character.class_word or "person"
        records = []
        for img in images:
            src = manifest[img.name].source_caption or ""
            final = finalize_caption(fix_caption(src) or f"{TRIGGER_PLACEHOLDER}, a {class_word}", trigger, class_word)
            img.with_suffix(".txt").write_text(final + "\n", encoding="utf-8")
            lint = lint_caption(final, trigger=trigger, omit_identity=False, max_words=cc.max_caption_words)
            records.append({"image": img.name, "caption": final, "label": None, "error": None, "lint": lint})
        _write_outputs(cfg, records, None, trigger, class_word)
        return CaptionSummary(trigger, class_word, len(images), len(images), 0, 0, 0,
                              sum(bool(r["lint"]) for r in records))

    own_backend = backend is None
    backend = backend or make_backend(cfg)
    try:
        return _caption_with(cfg, backend, images, manifest)
    finally:
        if own_backend and hasattr(backend, "close"):
            backend.close()  # frees the GPU before training starts


def _caption_with(cfg: PipelineConfig, backend: VisionBackend, images: list[Path], manifest: dict) -> CaptionSummary:
    cc = cfg.caption
    run_dir = cfg.run_dir
    profile_path = run_dir / "character_profile.json"
    profile: CharacterProfile | None = None

    # ---------------------------------------------------------------- pass 1: profile
    sample = _evenly_spaced(images, cc.profile_sample_size)
    sample_key = hashlib.sha1(
        json.dumps([_sha256(p) for p in sample] + [cfg.character.model_dump(), cc.backend, cc.model, cc.qwen_model]).encode()
    ).hexdigest()
    if profile_path.exists():
        saved = json.loads(profile_path.read_text())
        if saved.get("sample_key") == sample_key:
            profile = CharacterProfile.model_validate(saved["profile"])
            log.info("caption: reusing cached character profile")
    if profile is None:
        log.info("caption: building character profile from %d images (%s)", len(sample), backend.name)
        profile = backend.structured(
            PROFILE_SYSTEM, profile_user_text(cfg.character, len(sample)), sample, CharacterProfile, image_side=1024
        )
        profile_path.write_text(
            json.dumps({"sample_key": sample_key, "profile": profile.model_dump()}, indent=2, ensure_ascii=False)
        )

    trigger = resolve_trigger(cfg, profile)
    class_word = (cfg.character.class_word or profile.class_word or "person").strip()
    profile = profile.model_copy(update={"class_word": class_word})
    system = caption_system(profile, cc.omit_identity_traits, cc.max_caption_words)
    sys_hash = hashlib.sha1(system.encode()).hexdigest()[:12]

    # ---------------------------------------------------------------- pass 2: per-image captions
    cache_path = run_dir / "captions.jsonl"
    cache = _load_cache(cache_path)
    keys = {img.name: f"{_sha256(img)}:{sys_hash}:{cc.backend}:{cc.model if cc.backend == 'claude' else cc.qwen_model}" for img in images}
    todo = [img for img in images if keys[img.name] not in cache]
    log.info("caption: %d images, %d cached, %d to caption", len(images), len(images) - len(todo), len(todo))

    fresh: dict[str, ImageCaption | Exception] = {}
    if todo:
        items = [(caption_user_text(cfg.character, manifest[p.name].source_caption), [p]) for p in todo]
        for p, res in zip(todo, backend.structured_many(system, items, ImageCaption)):
            fresh[p.name] = res

    records, failed, excluded = [], 0, 0
    excl_dir = run_dir / "excluded"
    for img in images:
        key = keys[img.name]
        if img.name in fresh:
            res = fresh[img.name]
            if isinstance(res, Exception):
                failed += 1
                label, error = None, f"{type(res).__name__}: {res}"
            else:
                label, error = res.model_dump(), None
        else:
            label, error = cache[key]["label"], None

        if label:
            final = finalize_caption(fix_caption(label["caption"]), trigger, class_word)
        else:
            final = finalize_caption(fix_caption(manifest[img.name].source_caption or "") or f"{TRIGGER_PLACEHOLDER}, a {class_word}",
                                     trigger, class_word)
        lint = lint_caption(final, trigger=trigger, identity_traits=profile.identity_traits,
                            omit_identity=cc.omit_identity_traits, max_words=cc.max_caption_words)

        drop = bool(label) and cc.drop_flagged and (not label["keep"] or not label["character_present"])
        if drop:
            excl_dir.mkdir(exist_ok=True)
            shutil.move(str(img), excl_dir / img.name)
            (excl_dir / img.with_suffix(".txt").name).write_text(final + "\n", encoding="utf-8")
            excluded += 1
        else:
            img.with_suffix(".txt").write_text(final + "\n", encoding="utf-8")
        records.append({"image": img.name, "cache_key": key if label else None, "caption": final, "label": label,
                        "error": error, "excluded": drop, "lint": lint})

    _write_outputs(cfg, records, profile, trigger, class_word)
    kept = len(images) - excluded
    if kept < 5:
        log.warning("only %d training images remain; 15-40 varied images is a good target", kept)
    flagged = sum(bool(r["lint"]) for r in records if not r["excluded"])
    return CaptionSummary(trigger, class_word, len(images), len(todo) - failed, len(images) - len(todo), failed, excluded, flagged)


def _write_outputs(cfg: PipelineConfig, records: list[dict], profile: CharacterProfile | None, trigger: str, class_word: str) -> None:
    run_dir = cfg.run_dir
    with open(run_dir / "captions.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    prompts = build_test_prompts(cfg, profile, trigger, class_word)
    (run_dir / "sample_prompts.json").write_text(
        json.dumps({"trigger": trigger, "class_word": class_word, "prompts": prompts}, indent=2, ensure_ascii=False)
    )


def load_sample_prompts(cfg: PipelineConfig) -> dict:
    path = cfg.run_dir / "sample_prompts.json"
    if not path.exists():
        raise RuntimeError("sample_prompts.json missing; run the caption stage first")
    return json.loads(path.read_text())


def training_images(cfg: PipelineConfig) -> list[Path]:
    """Images that will actually be trained on (captioned and not excluded)."""
    return sorted(p for p in cfg.dataset_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.with_suffix(".txt").exists())
