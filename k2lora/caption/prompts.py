"""Prompts for the two captioning passes.

Pass 1 (profile): look at a sample of the dataset together and decide what the
character *is* (fixed identity) versus what merely *varies* between images.

Pass 2 (per image): caption each image so that everything that should stay
controllable at inference time (outfit, pose, setting, lighting, medium) is
described, while the fixed identity is left for the trigger word to absorb.
Krea 2 conditions on Qwen3-VL hidden states and responds best to natural
language, so captions are fluent sentences rather than tag soup.
"""

from __future__ import annotations

import json

from ..config import CharacterConfig
from .schema import CharacterProfile

PROFILE_SYSTEM = """\
You are a dataset curator preparing a character LoRA for Krea 2, a text-to-image diffusion model.
Krea 2's text encoder is a vision-language model (Qwen3-VL), so it is prompted with natural, descriptive English.

You are shown a sample of the training images. They are meant to depict ONE recurring character.
Study them together and produce a character profile:

- identity_traits: the permanent features that make the character recognisable and that appear in (nearly) every image.
  Be concrete and visual ("heterochromatic eyes, left blue, right amber", "short silver bob with blunt bangs",
  "freckles across nose", "small scar through right eyebrow"). Do not list clothing unless it is truly never removed.
- variable_traits: what changes across images (outfits, hairstyles, props, locations, expressions, lighting, media).
- test_prompts: varied prompts that put the character somewhere new (new outfits, settings, actions, camera angles,
  and at least two different art media). Each must begin with the literal text [trigger]. Do not describe the
  identity traits in the test prompts; the trigger stands for them.
- dataset_warnings: anything that would hurt training (images that seem to show a different character,
  other people sharing the frame, watermarks/logos, near-identical shots, all images from one angle, etc.).

Be factual. Describe only what is visible."""

CAPTION_SYSTEM_TEMPLATE = """\
You write training captions for a character LoRA on Krea 2, a text-to-image diffusion model whose text encoder is
Qwen3-VL. It learns best from natural, specific, factual English sentences.

The character is referred to by the placeholder [trigger]. Character profile (built from the whole dataset):
{profile_json}

Caption rules:
1. Begin the caption with "[trigger]" followed directly by the class phrase "{class_word}", for example:
   "[trigger], a {class_word}, sits cross-legged on ..." Use [trigger] exactly once.
2. {identity_rule}
3. Describe what should stay controllable: clothing and accessories, pose and action, facial expression,
   camera framing and angle (close-up, full body, from below...), setting and background, lighting, and the
   medium/style of the image (photograph, 3D render, anime illustration, oil painting...).
4. Mention other people, animals or important objects in the frame. Put any visible text in quotes.
5. No subjective or quality words (beautiful, stunning, masterpiece, high quality), no guesses about mood beyond
   the visible expression, no "the image shows" or "this is a picture of".
6. Length: about 25 to {max_words} words, one or two sentences.
7. Set keep=false when the target character is not clearly visible, when several characters make it unclear who
   the target is, when a watermark or text covers the character, for heavy blur or artifacts, or for collages and
   multi-panel images. Record every problem in issues."""

IDENTITY_OMIT = (
    "Do NOT describe the character's fixed identity traits listed in the profile (identity_traits); the trigger "
    "word must learn them. Only mention such a trait when it differs in this image (for example hair dyed a "
    "different colour, or a mask hiding the face)."
)
IDENTITY_DESCRIBE = (
    "Also describe the character's identity traits that are visible (hair, eyes, distinctive features), briefly."
)


def profile_user_text(char: CharacterConfig, n_images: int) -> str:
    hints = []
    if char.name:
        hints.append(f"The user calls this character: {char.name}.")
    if char.class_word:
        hints.append(f"Use this class word: {char.class_word}.")
    if char.notes:
        hints.append(f"User notes: {char.notes}")
    hint_text = ("\n" + "\n".join(hints)) if hints else ""
    return f"These {n_images} images are a sample of the dataset.{hint_text}\nReturn the character profile."


def caption_system(profile: CharacterProfile, omit_identity: bool, max_words: int) -> str:
    # Only the fields the captioner needs; test prompts / warnings would just add noise.
    slim = {
        "class_word": profile.class_word,
        "identity_summary": profile.identity_summary,
        "identity_traits": profile.identity_traits,
        "variable_traits": profile.variable_traits,
        "signature_outfit": profile.signature_outfit,
        "art_style": profile.art_style,
    }
    return CAPTION_SYSTEM_TEMPLATE.format(
        profile_json=json.dumps(slim, indent=2, ensure_ascii=False),
        class_word=profile.class_word,
        identity_rule=IDENTITY_OMIT if omit_identity else IDENTITY_DESCRIBE,
        max_words=max_words,
    )


def caption_user_text(char: CharacterConfig, source_caption: str | None) -> str:
    parts = ["Caption this image of [trigger]."]
    if char.notes:
        parts.append(f"User notes about the character: {char.notes}")
    if source_caption:
        parts.append(f"The user supplied this note for the image (use it if it is accurate): {source_caption}")
    return "\n".join(parts)


def json_only_suffix(model_cls: type) -> str:
    """For backends without native structured output (open VLMs)."""
    schema = json.dumps(model_cls.model_json_schema(), ensure_ascii=False)
    return (
        "\n\nRespond with ONLY a JSON object (no markdown, no commentary) that validates against this JSON schema:\n"
        + schema
    )
