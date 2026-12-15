"""Vision-language backends that turn (system, text, images) into validated pydantic objects.

Neither backend touches a local GPU:
- ClaudeBackend calls the Anthropic API with structured outputs.
- QwenModalBackend runs Qwen3-VL inside a Modal GPU container (see remote/modal_app.py).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import re
from pathlib import Path
from typing import Protocol, Sequence, TypeVar

from PIL import Image
from pydantic import BaseModel, ValidationError

from .prompts import json_only_suffix

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class CaptionError(RuntimeError):
    pass


def encode_image(path: Path, max_side: int = 1568, quality: int = 90) -> bytes:
    """JPEG bytes, downscaled so the long side is <= max_side (Claude's sweet spot is ~1568px)."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = min(1.0, max_side / max(w, h))
        if scale < 1.0:
            im = im.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality)
        return buf.getvalue()


class VisionBackend(Protocol):
    name: str

    def structured(self, system: str, text: str, images: Sequence[Path], out_cls: type[T], *, image_side: int = 1568) -> T: ...

    def structured_many(
        self, system: str, items: Sequence[tuple[str, Sequence[Path]]], out_cls: type[T], *, image_side: int = 1568
    ) -> list[T | Exception]: ...


# --------------------------------------------------------------------------------------
# Claude (Anthropic API)
# --------------------------------------------------------------------------------------
class ClaudeBackend:
    name = "claude"

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", concurrency: int = 4, client=None):
        if client is None:
            import anthropic

            # Credentials: ANTHROPIC_API_KEY, or a profile from `ant auth login`.
            client = anthropic.Anthropic(max_retries=4)
        self.client = client
        self.model = model
        self.effort = effort
        self.concurrency = max(1, concurrency)

    def structured(self, system: str, text: str, images: Sequence[Path], out_cls: type[T], *, image_side: int = 1568) -> T:
        content: list[dict] = []
        for p in images:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": base64.standard_b64encode(encode_image(p, image_side)).decode("ascii"),
                    },
                }
            )
        content.append({"type": "text", "text": text})

        resp = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=16000,
            # The system prompt (rules + character profile) is identical for every image: cache it.
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": content}],
            output_format=out_cls,
            output_config={"effort": self.effort},
            thinking={"type": "adaptive"},
            # If a safety classifier declines a request, retry it server-side on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            cat = getattr(resp.stop_details, "category", None) if resp.stop_details else None
            raise CaptionError(f"model declined (category={cat})")
        if resp.stop_reason == "max_tokens":
            raise CaptionError("response hit max_tokens")
        if resp.parsed_output is None:
            raise CaptionError(f"no parsed output (stop_reason={resp.stop_reason})")
        return resp.parsed_output

    def structured_many(self, system, items, out_cls, *, image_side: int = 1568):
        from concurrent.futures import ThreadPoolExecutor

        def one(item):
            text, imgs = item
            try:
                return self.structured(system, text, imgs, out_cls, image_side=image_side)
            except Exception as e:  # keep going; the pipeline records failures per image
                log.warning("caption request failed: %s", e)
                return e

        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return list(pool.map(one, items))


# --------------------------------------------------------------------------------------
# Qwen3-VL on a Modal GPU
# --------------------------------------------------------------------------------------
_JSON_BLOCK = re.compile(r"\{.*\}", re.S)


def parse_json_model(text: str, out_cls: type[T]) -> T:
    """Lenient JSON extraction for open models (strips code fences / chatter, then validates)."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?|```$", "", text).strip()
    m = _JSON_BLOCK.search(text)
    if not m:
        raise CaptionError(f"no JSON object in model output: {text[:200]!r}")
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        raise CaptionError(f"invalid JSON from model: {e}") from e
    try:
        return out_cls.model_validate(data)
    except ValidationError as e:
        raise CaptionError(f"JSON did not match schema: {e.errors()[:3]}") from e


class QwenModalBackend:
    name = "qwen_modal"

    def __init__(self, app_name: str, model_id: str, gpu: str, environment: str | None = None, batch_size: int = 16):
        import modal

        cls = modal.Cls.from_name(app_name, "QwenCaptioner", environment_name=environment)
        self.remote = cls.with_options(gpu=gpu)(model_id=model_id)
        self.batch_size = batch_size

    def _requests(self, system: str, items, out_cls, image_side: int) -> list[dict]:
        suffix = json_only_suffix(out_cls)
        return [
            {"system": system, "text": text + suffix, "images": [encode_image(p, image_side) for p in imgs]}
            for text, imgs in items
        ]

    def structured(self, system, text, images, out_cls, *, image_side: int = 1024):
        out = self.structured_many(system, [(text, images)], out_cls, image_side=image_side)[0]
        if isinstance(out, Exception):
            raise out
        return out

    def structured_many(self, system, items, out_cls, *, image_side: int = 1024):
        items = list(items)
        results: list = [None] * len(items)
        pending = list(range(len(items)))
        for attempt in range(2):  # one retry for malformed JSON
            if not pending:
                break
            reqs = self._requests(system, [items[i] for i in pending], out_cls, image_side)
            texts: list[str] = []
            for start in range(0, len(reqs), self.batch_size):
                texts.extend(self.remote.generate.remote(reqs[start : start + self.batch_size]))
            still = []
            for i, txt in zip(pending, texts):
                try:
                    results[i] = parse_json_model(txt, out_cls)
                except CaptionError as e:
                    results[i] = e
                    still.append(i)
            pending = still
            if pending and attempt == 0:
                log.info("retrying %d malformed caption(s)", len(pending))
        return results


def make_backend(cfg) -> VisionBackend:
    cc = cfg.caption
    if cc.backend == "claude":
        return ClaudeBackend(model=cc.model, effort=cc.effort, concurrency=cc.concurrency)
    if cc.backend == "qwen_modal":
        return QwenModalBackend(cfg.modal.app_name, cc.qwen_model, cc.qwen_gpu, cfg.modal.environment)
    raise ValueError(f"backend {cc.backend!r} does not use a vision model")
