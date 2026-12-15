"""Deterministic caption checks that run after any captioner (Claude, local Qwen3-VL, or your own .txt).

fix_caption() makes only safe edits: it drops "The image shows ..." at the start of a sentence and stand-alone
quality tags such as "masterpiece" or "8k". lint_caption() reports the rest for review in
audit.md, without changing the text:
  - subjective words (beautiful, stunning, ...), which teach the LoRA a style rather than a character
  - fixed identity traits written into the caption while omit_identity_traits is on (the trigger should learn them)
  - tag lists instead of sentences (Krea 2's Qwen3-VL text encoder reads prose)
  - captions that are very short, or much longer than caption.max_caption_words
"""

from __future__ import annotations

import re

_META = re.compile(
    r"\b(?:the|this)\s+(?:image|photo|photograph|picture|illustration|render|artwork|drawing)\s+"
    r"(?:shows|depicts|features|captures|presents|is of|contains)\s+",
    re.I,
)
_QUALITY_TAGS = {
    "masterpiece", "best quality", "high quality", "highest quality", "ultra detailed", "highly detailed",
    "extremely detailed", "4k", "8k", "uhd", "hdr", "hd", "award winning", "award-winning", "trending on artstation",
}
_SUBJECTIVE = ("beautiful", "stunning", "gorgeous", "breathtaking", "amazing", "perfect", "masterpiece",
               "high quality", "best quality", "highly detailed", "award-winning", "aesthetic")
_STOP = {
    "a", "an", "the", "with", "and", "or", "of", "in", "on", "at", "to", "her", "his", "their", "its", "is",
    "has", "have", "very", "slightly", "always", "usually", "often", "some", "that", "which", "from", "by",
}


def fix_caption(caption: str) -> str:
    segments = [seg.strip() for seg in caption.split(",")]
    kept = [seg for i, seg in enumerate(segments) if i == 0 or seg.lower().strip(" .") not in _QUALITY_TAGS]
    text = ", ".join(kept)

    def drop_meta(m: re.Match) -> str:
        # only at the start of a sentence, where dropping it keeps the grammar; lint_caption reports the rest
        start = m.start()
        at_sentence_start = start == 0 or text[:start].rstrip().endswith((".", "!", "?"))
        return "\0CAP" if at_sentence_start else m.group(0)

    text = _META.sub(drop_meta, text)
    text = re.sub(r"\0CAP(\w)", lambda m: m.group(1).upper(), text).replace("\0CAP", "")
    return " ".join(text.split())


def _trait_phrases(trait: str) -> list[str]:
    words = [w for w in re.findall(r"[a-z]+", trait.lower()) if w not in _STOP]
    if len(words) == 1 and len(words[0]) >= 5:
        return words
    return [f"{a} {b}" for a, b in zip(words, words[1:])]


def lint_caption(caption: str, *, trigger: str, identity_traits: list[str] = (), omit_identity: bool = True,
                 max_words: int = 90) -> list[str]:
    issues: list[str] = []
    low = caption.lower()
    plain = " ".join(re.findall(r"[a-z0-9]+", low))
    words = len(caption.split())
    if words < 8:
        issues.append(f"very short ({words} words)")
    elif words > max_words * 1.5:
        issues.append(f"long ({words} words; target <= {max_words})")
    if _META.search(caption):
        issues.append("describes the image instead of the scene ('the image shows ...')")
    found = [w for w in _SUBJECTIVE if re.search(rf"\b{re.escape(w)}\b", low)]
    if found:
        issues.append("subjective words: " + ", ".join(found))
    body = caption.split(trigger, 1)[-1]
    segs = [s.strip() for s in body.split(",") if s.strip()]
    if len(segs) >= 8 and sum(len(s.split()) <= 2 for s in segs) / len(segs) > 0.6:
        issues.append("reads like a tag list; Krea 2 learns best from sentences")
    if omit_identity:
        leaks = sorted({ph for t in identity_traits for ph in _trait_phrases(t) if re.search(rf"\b{ph}\b", plain)})
        if leaks:
            issues.append("mentions fixed identity traits (the trigger should learn these): " + ", ".join(leaks))
    if low.count(trigger.lower()) != 1:
        issues.append(f"trigger appears {low.count(trigger.lower())} times")
    return issues
