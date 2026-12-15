from __future__ import annotations

import random
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from k2lora.caption.schema import CharacterProfile, ImageCaption
from k2lora.config import PipelineConfig


def make_image(path: Path, size=(900, 1100), seed=0, mode="RGB") -> Path:
    """A distinct synthetic 'character' picture: random shapes so perceptual hashes differ per seed."""
    rng = random.Random(seed)
    img = Image.new("RGB", size, tuple(rng.randrange(256) for _ in range(3)))
    d = ImageDraw.Draw(img)
    for _ in range(25):
        x0, y0 = rng.randrange(size[0]), rng.randrange(size[1])
        x1, y1 = x0 + rng.randrange(40, 400), y0 + rng.randrange(40, 400)
        d.rectangle([x0, y0, x1, y1], fill=tuple(rng.randrange(256) for _ in range(3)))
        cx, cy = rng.randrange(size[0]), rng.randrange(size[1])
        d.ellipse([cx, cy, cx + rng.randrange(20, 300), cy + rng.randrange(20, 300)], fill=tuple(rng.randrange(256) for _ in range(3)))
    if mode == "RGBA":
        img = img.convert("RGBA")
        img.putalpha(Image.new("L", size, 128))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


@pytest.fixture
def image_dir(tmp_path: Path) -> Path:
    d = tmp_path / "images"
    for i in range(6):
        make_image(d / f"shot_{i}.jpg", seed=i)
    (d / "shot_0.txt").write_text("she is holding a red umbrella")
    return d


@pytest.fixture
def cfg(tmp_path: Path, image_dir: Path) -> PipelineConfig:
    c = PipelineConfig(project="mira", input_dir=str(image_dir), work_dir=str(tmp_path / "runs"),
                       character={"name": "Mira"})
    c.base_dir = tmp_path
    return c


class FakeBackend:
    """Deterministic stand-in for Claude / Qwen: records calls, can fail or flag specific images."""

    name = "fake"

    def __init__(self, flag: set[str] = frozenset(), fail: set[str] = frozenset()):
        self.flag, self.fail = flag, fail
        self.profile_calls = 0
        self.caption_calls = 0

    def structured(self, system, text, images, out_cls, *, image_side=1568):
        assert out_cls is CharacterProfile
        self.profile_calls += 1
        return CharacterProfile(
            class_word="woman", identity_summary="A young woman with silver hair and amber eyes.",
            identity_traits=["short silver bob", "amber eyes", "freckles"], variable_traits=["outfits", "settings"],
            signature_outfit="", art_style="photograph", style_is_consistent=True, suggested_trigger="silverfox",
            test_prompts=["[trigger], a woman, riding a bicycle through Amsterdam, photograph",
                          "[trigger] as a 1990s anime cel illustration, waving"],
            dataset_warnings=[],
        )

    def structured_many(self, system, items, out_cls, *, image_side=1568):
        assert out_cls is ImageCaption
        assert "[trigger]" in system and "amber eyes" in system
        out = []
        for text, imgs in items:
            self.caption_calls += 1
            name = imgs[0].name
            if name in self.fail:
                out.append(RuntimeError("boom"))
                continue
            out.append(ImageCaption(
                caption=f"[trigger], a woman, stands in a park wearing a denim jacket, soft daylight, photograph ({name})",
                shot="medium", view="front", expression="smiling", outfit="denim jacket", pose="standing",
                setting=f"park {name}", lighting="daylight", medium="photograph", character_present=True,
                issues=["watermark"] if name in self.flag else [], keep=name not in self.flag,
            ))
        return out
