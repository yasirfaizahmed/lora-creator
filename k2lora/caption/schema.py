"""Structured outputs the captioner must return (shared by every backend)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TRIGGER_PLACEHOLDER = "[trigger]"

Shot = Literal["extreme close-up", "close-up", "medium", "cowboy", "full body", "wide"]
View = Literal["front", "three-quarter", "profile", "back", "from above", "from below", "other"]


class CharacterProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    class_word: str = Field(description="Short class noun phrase for the character, e.g. 'woman', 'anime girl', 'robot', 'fox'.")
    identity_summary: str = Field(description="One paragraph describing who the character is and what makes them recognisable.")
    identity_traits: list[str] = Field(
        description="Permanent, recognisable traits that appear in (nearly) every image: face shape, eye colour, hair colour/style if constant, skin tone, markings, species features, body type, signature accessories that never come off."
    )
    variable_traits: list[str] = Field(description="Things that change between images: outfits, hairstyles, props, settings, expressions.")
    signature_outfit: str = Field(description="The outfit worn in most images, or an empty string if outfits vary.")
    art_style: str = Field(description="Dominant medium/style of the dataset, e.g. 'photograph', '3D render', 'anime cel-shaded illustration'.")
    style_is_consistent: bool = Field(description="True if (almost) all images share the same medium/style.")
    suggested_trigger: str = Field(description="A short, rare, lowercase token (3-16 chars, [a-z0-9_]) to name this character.")
    test_prompts: list[str] = Field(
        description="Diverse prompts to test the trained LoRA. Each starts with '[trigger]' and puts the character in new outfits, settings, poses and media not seen in the dataset."
    )
    dataset_warnings: list[str] = Field(description="Problems that would hurt training: inconsistent identity, other characters, watermarks, low variety, etc. Empty if none.")


class ImageCaption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    caption: str = Field(description="The training caption, natural language, starting with '[trigger]'.")
    shot: Shot
    view: View
    expression: str = Field(description="Visible facial expression in a few words, or 'not visible'.")
    outfit: str = Field(description="Clothing and accessories in a few words.")
    pose: str = Field(description="Pose / action in a few words.")
    setting: str = Field(description="Background / location in a few words.")
    lighting: str = Field(description="Lighting in a few words.")
    medium: str = Field(description="Medium / style of this image, e.g. 'photograph', 'anime illustration'.")
    character_present: bool = Field(description="True if the target character is clearly visible in this image.")
    issues: list[str] = Field(description="Problems with this image for training (other people, watermark, text, blur, heavy crop, collage). Empty if none.")
    keep: bool = Field(description="False if this image should be excluded from training.")
