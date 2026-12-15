import shutil

from PIL import Image

from k2lora.prepare import kept_images, prepare_dataset, read_manifest

from .conftest import make_image


def test_prepare_filters_dedupes_and_resizes(cfg, image_dir):
    cfg.prepare.max_side = 1000
    shutil.copy(image_dir / "shot_1.jpg", image_dir / "exact_copy.jpg")              # identical bytes
    Image.open(image_dir / "shot_2.jpg").resize((850, 1039)).save(image_dir / "near.jpg", quality=70)  # near-dup
    make_image(image_dir / "tiny.png", size=(200, 200), seed=99)                       # too small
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
