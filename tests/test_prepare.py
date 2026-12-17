import shutil

import pytest

from PIL import Image

from k2lora.prepare import kept_images, prepare_dataset, read_manifest

from .conftest import make_image


def test_prepare_filters_dedupes_and_resizes(cfg, image_dir):
    cfg.prepare.max_side = 1000
    shutil.copy(image_dir / "shot_1.jpg", image_dir / "exact_copy.jpg")              # identical bytes
    Image.open(image_dir / "shot_2.jpg").resize((850, 1039)).save(image_dir / "near.jpg", quality=70)  # near-dup
    make_image(image_dir / "tiny.png", size=(100, 100), seed=99)                       # too small to upscale
    make_image(image_dir / "strip.png", size=(2400, 600), seed=98)                     # aspect 4:1
    make_image(image_dir / "alpha.png", size=(800, 800), seed=97, mode="RGBA")         # transparency
    (image_dir / "broken.jpg").write_bytes(b"not an image")

    entries = prepare_dataset(cfg)
    by_src = {e.source: e for e in entries}
    pair = {by_src["exact_copy.jpg"].status, by_src["shot_1.jpg"].status}
    assert pair == {"kept", "duplicate"}  # exactly one copy of identical files survives
    assert by_src["near.jpg"].status == "duplicate"
    assert by_src["tiny.png"].status == "rejected" and "too small" in by_src["tiny.png"].reason
    assert by_src["strip.png"].status == "rejected" and "aspect" in by_src["strip.png"].reason
    assert by_src["broken.jpg"].status == "rejected" and "unreadable" in by_src["broken.jpg"].reason
    assert by_src["alpha.png"].status == "kept"
    assert by_src["shot_0.jpg"].source_caption == "she is holding a red umbrella"

    kept = kept_images(cfg)
    assert len(kept) == 7  # 6 originals + alpha
    for p in kept:
        with Image.open(p) as im:
            assert im.mode == "RGB" and max(im.size) <= 1000
    assert [e.output for e in read_manifest(cfg) if e.status == "kept"][0].startswith("0001_")


def test_prepare_is_repeatable(cfg):
    a = [e.output for e in prepare_dataset(cfg)]
    b = [e.output for e in prepare_dataset(cfg)]
    assert a == b


def test_prepare_upscales_small_images_to_min_side(cfg, image_dir, caplog):
    make_image(image_dir / "small.jpg", size=(300, 450), seed=40)   # x1.71 -> 512x768
    make_image(image_dir / "thumb.jpg", size=(200, 200), seed=41)   # x2.56 -> 512x512
    with caplog.at_level("INFO", logger="k2lora"):
        by_src = {e.source: e for e in prepare_dataset(cfg)}
    for src, size in [("small.jpg", (512, 768)), ("thumb.jpg", (512, 512))]:
        e = by_src[src]
        assert e.status == "kept" and (e.out_width, e.out_height) == size and e.extra["upscaled"] > 1
        with Image.open(cfg.dataset_dir / e.output) as im:
            assert im.size == size
    assert all(min(e.out_width, e.out_height) >= 512 for e in by_src.values() if e.status == "kept")
    assert "upscaled 2 image(s) to a 512 px short side" in caplog.text and "1 by more than 2x" in caplog.text

    cfg.prepare.upscale_small = False
    by_src = {e.source: e for e in prepare_dataset(cfg)}
    assert by_src["small.jpg"].status == "rejected" and "min_side 512" in by_src["small.jpg"].reason


def test_prepare_explains_rejects_and_stops_when_too_few_survive(cfg, image_dir, caplog):
    cfg.prepare.upscale_small = False
    for p in image_dir.glob("shot_*.jpg"):
        p.unlink()
    for i in range(8):
        make_image(image_dir / f"thumb_{i}.jpg", size=(300 + 10 * i, 450), seed=i)
    make_image(image_dir / "good.jpg", size=(900, 1200), seed=50)
    (image_dir / "broken.jpg").write_bytes(b"not an image")
    (image_dir / "phone.heic").write_bytes(b"heic bytes")

    with caplog.at_level("INFO", logger="k2lora"), pytest.raises(ValueError, match="only 1 usable image"):
        prepare_dataset(cfg)
    text = caplog.text
    assert "8 too small: short side 300-370 px" in text and "prepare.min_side" in text
    assert "1 unreadable (1x UnidentifiedImageError)" in text
    assert "skipped 1 file(s) with unsupported types (1x .heic)" in text
    assert "manifest.jsonl" in text
    assert sum(e.status == "rejected" for e in read_manifest(cfg)) == 9  # manifest still written

    cfg.prepare.min_side = 256
    assert sum(e.status == "kept" for e in prepare_dataset(cfg)) == 9
