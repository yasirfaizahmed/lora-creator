import json

import pytest

from k2lora.audit import run_audit
from k2lora.caption import finalize_caption, run_captioning, training_images
from k2lora.caption.backends import CaptionError, parse_json_model
from k2lora.caption.schema import ImageCaption
from k2lora.prepare import prepare_dataset

from .conftest import FakeBackend


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("[trigger], a woman, sits on a bench", "mira_k2, a woman, sits on a bench"),
        ("[TRIGGER] waves.\nSoft light", "mira_k2 waves. Soft light"),
        ("A photo of [trigger] reading", "mira_k2, a woman. A photo of the woman reading"),
        ("A woman reading", "mira_k2, a woman, a woman reading"),
        ("[trigger] hugs [trigger]", "mira_k2 hugs the woman"),
        ("", "mira_k2, a woman"),
    ],
)
def test_finalize_caption(raw, expected):
    assert finalize_caption(raw, "mira_k2", "woman") == expected


def test_captioning_end_to_end_with_cache(cfg):
    prepare_dataset(cfg)
    names = sorted(p.name for p in cfg.dataset_dir.iterdir())
    flagged, failing = names[1], names[2]
    backend = FakeBackend(flag={flagged}, fail={failing})

    s = run_captioning(cfg, backend=backend)
    assert s.trigger == "mira_k2"            # derived from character.name
    assert s.class_word == "woman"
    assert (s.total, s.failed, s.excluded) == (6, 1, 1)

    train = training_images(cfg)
    assert len(train) == 5 and flagged not in {p.name for p in train}
    assert (cfg.run_dir / "excluded" / flagged).exists()
    for p in train:
        cap = p.with_suffix(".txt").read_text().strip()
        assert cap.startswith("mira_k2, a woman") and cap.count("mira_k2") == 1
    # the failed image falls back to a minimal caption but stays in the set
    assert (cfg.dataset_dir / failing).with_suffix(".txt").read_text().strip() == "mira_k2, a woman"

    prompts = json.loads((cfg.run_dir / "sample_prompts.json").read_text())
    assert prompts["trigger"] == "mira_k2" and len(prompts["prompts"]) == cfg.caption.num_test_prompts
    assert all(p.startswith("mira_k2") for p in prompts["prompts"])

    # Re-run: profile and successful captions come from cache; only the failed image is retried.
    backend2 = FakeBackend(flag={flagged})
    s2 = run_captioning(cfg, backend=backend2)
    assert backend2.profile_calls == 0 and backend2.caption_calls == 1
    assert s2.cached == 5 and s2.failed == 0 and s2.excluded == 1

    report, warnings = run_audit(cfg)
    assert "training images: 5" in report
    assert any("front views" in w for w in warnings) or any("medium" in w for w in warnings)


def test_existing_backend_uses_sidecar_txt(cfg):
    cfg.caption.backend = "existing"
    cfg.character.class_word = "woman"
    prepare_dataset(cfg)
    run_captioning(cfg)
    first = sorted(cfg.dataset_dir.glob("*.txt"))[0].read_text().strip()
    assert first == "mira_k2, a woman, she is holding a red umbrella"


def test_parse_json_model_is_lenient_but_validates():
    good = {"caption": "[trigger], a woman", "shot": "medium", "view": "front", "expression": "calm", "outfit": "coat",
            "pose": "standing", "setting": "street", "lighting": "overcast", "medium": "photograph",
            "character_present": True, "issues": [], "keep": True}
    text = "Sure! ```json\n" + json.dumps(good) + "\n```"
    assert parse_json_model(text, ImageCaption).outfit == "coat"
    with pytest.raises(CaptionError):
        parse_json_model(json.dumps({**good, "shot": "sideways"}), ImageCaption)
    with pytest.raises(CaptionError):
        parse_json_model("no json here", ImageCaption)
