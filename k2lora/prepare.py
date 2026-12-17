"""Stage 1: ingest a folder of character images into a clean training set.

- fixes EXIF rotation, flattens transparency, converts to RGB
- rejects unreadable / too-small / extreme-aspect images
- removes near-duplicates with a perceptual hash (keeps the larger copy)
- upscales images whose short side is below `min_side` (but at least `upscale_min_side`)
- downsizes to `max_side` and writes numbered files
- writes manifest.jsonl describing every input and what happened to it
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import statistics
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from PIL import Image, ImageOps

from .config import PipelineConfig

log = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class ManifestEntry:
    source: str
    status: str                      # kept | rejected | duplicate
    reason: str = ""
    output: str = ""                 # file name inside dataset/
    sha256: str = ""
    phash: str = ""
    width: int = 0
    height: int = 0
    out_width: int = 0
    out_height: int = 0
    duplicate_of: str = ""
    source_caption: Optional[str] = None  # .txt sitting next to the source, if any
    extra: dict = field(default_factory=dict)


def _hex_color(s: str) -> tuple[int, int, int]:
    s = s.lstrip("#")
    return tuple(int(s[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()[:40] or "img"


def _load_rgb(path: Path, bg: tuple[int, int, int]) -> Image.Image:
    with Image.open(path) as im:
        im.load()
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            canvas = Image.new("RGB", im.size, bg)
            canvas.paste(im, mask=im.split()[-1])
            return canvas
        return im.convert("RGB")


def list_images(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")
    )


# Files that sit next to images on purpose and are not worth mentioning.
_SIDECAR_EXTS = {".txt", ".json", ".jsonl", ".yaml", ".yml", ".md", ".ini", ".db", ".xmp"}


def ignored_files(folder: Path) -> Counter:
    """Extensions of files that prepare skips (e.g. .heic, .gif), counted."""
    return Counter(
        p.suffix.lower() or "(no extension)"
        for p in folder.rglob("*")
        if p.is_file() and not p.name.startswith(".")
        and p.suffix.lower() not in IMAGE_EXTS and p.suffix.lower() not in _SIDECAR_EXTS
    )


def reject_summary(entries: list[ManifestEntry], pc) -> list[str]:
    """One line per reject reason with numbers and what to do about it."""
    rejected = [e for e in entries if e.status == "rejected"]
    lines: list[str] = []
    small = [e for e in rejected if e.reason.startswith("too small")]
    if small:
        sides = sorted(min(e.width, e.height) for e in small)
        need, knob = (pc.upscale_min_side, "upscale_min_side") if pc.upscale_small else (pc.min_side, "min_side")
        lines.append(
            f"{len(small)} too small: short side {sides[0]}-{sides[-1]} px (median {int(statistics.median(sides))}), "
            f"need >= {need}. Use larger originals, or lower prepare.{knob} in k2lora.yaml "
            f"(upscaling beyond ~4x mostly adds blur). Example: {small[0].source}"
        )
    aspect = [e for e in rejected if e.reason.startswith("aspect")]
    if aspect:
        lines.append(
            f"{len(aspect)} too long/narrow (ratio > {pc.max_aspect}). Crop them, or raise prepare.max_aspect. "
            f"Example: {aspect[0].source}"
        )
    bad = [e for e in rejected if e.reason.startswith("unreadable")]
    if bad:
        kinds = Counter(e.reason.split(":")[1].strip() for e in bad)
        lines.append(
            f"{len(bad)} unreadable ({', '.join(f'{n}x {k}' for k, n in kinds.most_common())}). Often a HEIC/AVIF "
            f"file saved with a .jpg name, or a half-downloaded file; open and re-save as JPG/PNG. "
            f"Example: {bad[0].source} -> {bad[0].reason}"
        )
    return lines


def prepare_dataset(cfg: PipelineConfig) -> list[ManifestEntry]:
    import imagehash  # local import keeps `k2lora --help` fast

    pc = cfg.prepare
    src_dir = cfg.input_path
    if not src_dir.is_dir():
        raise FileNotFoundError(f"input_dir does not exist: {src_dir}")

    out_dir = cfg.dataset_dir
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    bg = _hex_color(pc.alpha_background)
    sources = list_images(src_dir)
    if not sources:
        raise ValueError(f"no images found in {src_dir} (supported: {sorted(IMAGE_EXTS)})")

    entries: list[ManifestEntry] = []
    candidates: list[tuple[ManifestEntry, Image.Image, "imagehash.ImageHash"]] = []
    seen_sha: dict[str, str] = {}

    for path in sources:
        rel = str(path.relative_to(src_dir))
        entry = ManifestEntry(source=rel, status="rejected")
        txt = path.with_suffix(".txt")
        if txt.exists():
            entry.source_caption = txt.read_text(encoding="utf-8", errors="replace").strip()
        try:
            raw = path.read_bytes()
            entry.sha256 = hashlib.sha256(raw).hexdigest()
            img = _load_rgb(path, bg)
        except Exception as e:  # corrupt or unsupported file
            entry.reason = f"unreadable: {type(e).__name__}: {e}"
            entries.append(entry)
            continue

        w, h = img.size
        entry.width, entry.height = w, h
        if entry.sha256 in seen_sha:
            entry.status, entry.reason, entry.duplicate_of = "duplicate", "identical file", seen_sha[entry.sha256]
            entries.append(entry)
            continue
        seen_sha[entry.sha256] = rel
        floor = min(pc.min_side, pc.upscale_min_side) if pc.upscale_small else pc.min_side
        if min(w, h) < floor:
            knob = "upscale_min_side" if pc.upscale_small else "min_side"
            entry.reason = f"too small ({w}x{h} < {knob} {floor})"
            entries.append(entry)
            continue
        if max(w, h) / min(w, h) > pc.max_aspect:
            entry.reason = f"aspect ratio {max(w, h) / min(w, h):.2f} > {pc.max_aspect}"
            entries.append(entry)
            continue

        ph = imagehash.phash(img)
        entry.phash = str(ph)
        candidates.append((entry, img, ph))
        entries.append(entry)

    # Near-duplicate removal: biggest images first so the best copy survives.
    kept: list[tuple[ManifestEntry, Image.Image, "imagehash.ImageHash"]] = []
    for entry, img, ph in sorted(candidates, key=lambda c: -(c[1].size[0] * c[1].size[1])):
        dup = None
        if pc.dedupe_threshold > 0:
            dup = next((k for k in kept if (ph - k[2]) <= pc.dedupe_threshold), None)
        if dup is not None:
            entry.status, entry.reason, entry.duplicate_of = "duplicate", f"near-duplicate (phash Δ={ph - dup[2]})", dup[0].source
            continue
        kept.append((entry, img, ph))

    # Write in original order so numbering is stable and human-friendly.
    kept.sort(key=lambda c: c[0].source)
    upscaled: list[float] = []
    for idx, (entry, img, _) in enumerate(kept, start=1):
        w, h = img.size
        scale = pc.min_side / min(w, h) if min(w, h) < pc.min_side else 1.0  # upscale small ones to min_side
        scale = min(scale, pc.max_side / max(w, h))                          # never past max_side
        if scale != 1.0:
            img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
        if scale > 1.0:
            entry.extra["upscaled"] = round(scale, 3)
            upscaled.append(scale)
        name = f"{idx:04d}_{_slug(Path(entry.source).stem)}.{pc.format}"
        dst = out_dir / name
        if pc.format == "jpg":
            img.save(dst, "JPEG", quality=pc.jpeg_quality, subsampling=0)
        else:
            img.save(dst, "PNG", optimize=True)
        entry.status, entry.output = "kept", name
        entry.out_width, entry.out_height = img.size

    manifest = cfg.run_dir / "manifest.jsonl"
    with open(manifest, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(asdict(e)) + "\n")

    n_kept = sum(e.status == "kept" for e in entries)
    log.info(
        "prepare: %d inputs -> %d kept, %d duplicates, %d rejected",
        len(entries), n_kept,
        sum(e.status == "duplicate" for e in entries),
        sum(e.status == "rejected" for e in entries),
    )
    if upscaled:
        heavy = sum(f > 2.0 for f in upscaled)
        log.info(
            "prepare: upscaled %d image(s) to a %d px short side (x%.2f-x%.2f)%s",
            len(upscaled), pc.min_side, min(upscaled), max(upscaled),
            f"; {heavy} by more than 2x will look soft, so prefer larger originals for those" if heavy else "",
        )
    problems = reject_summary(entries, pc)
    for line in problems:
        log.warning("prepare: %s", line)
    skipped = ignored_files(src_dir)
    if skipped:
        log.warning(
            "prepare: skipped %d file(s) with unsupported types (%s); convert them to JPG/PNG to use them",
            sum(skipped.values()), ", ".join(f"{n}x {ext}" for ext, n in skipped.most_common()),
        )
    if problems:
        log.info("prepare: per-image reasons are in %s", manifest)
    if n_kept < max(1, pc.min_images):
        raise ValueError(
            f"only {n_kept} usable image(s) out of {len(entries)}; need at least {max(1, pc.min_images)} "
            f"(15-40 is ideal). Fix what the lines above point at, then run `k2lora prepare --force`."
        )
    return entries


def read_manifest(cfg: PipelineConfig) -> list[ManifestEntry]:
    path = cfg.run_dir / "manifest.jsonl"
    if not path.exists():
        return []
    return [ManifestEntry(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def kept_images(cfg: PipelineConfig) -> list[Path]:
    return [cfg.dataset_dir / e.output for e in read_manifest(cfg) if e.status == "kept" and e.output]
