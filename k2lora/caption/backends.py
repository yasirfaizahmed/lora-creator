"""Vision-language backends that turn (system, text, images) into validated pydantic objects.

- ClaudeBackend calls the Anthropic API with structured outputs (no GPU anywhere).
- LocalVLMBackend runs Qwen3-VL on your GPU in a worker process inside the ai-toolkit environment.
- QwenModalBackend runs Qwen3-VL inside a Modal GPU container (see remote/modal_app.py).

Open models have no server-side schema enforcement, so their output goes through the same
pydantic validation, and an invalid answer is retried once with the validation error attached.
"""

from __future__ import annotations

import atexit
import base64
import io
import json
import logging
import re
import subprocess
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


# --------------------------------------------------------------------------------------
# Qwen3-VL on your own GPU
# --------------------------------------------------------------------------------------
def repair_text(text: str, error: Exception) -> str:
    return (f"{text}\n\nYour previous answer was rejected: {str(error)[:300]}\n"
            "Answer again with ONLY the JSON object, matching the schema exactly.")


class LocalVLMBackend:
    """A long-lived `python -m k2lora.gpu.vlm --serve` worker: the model loads once per captioning run."""

    name = "local"
    PROFILE_SIDE = 768     # the profile pass sends a dozen images in one request

    def __init__(self, cfg, worker_cmd: list[str] | None = None):
        self.cfg = cfg
        self.max_side = cfg.caption.local_max_side
        self._cmd = worker_cmd
        self.proc: subprocess.Popen | None = None
        self._id = 0

    # ---------------------------------------------------------------- worker process
    def _start(self) -> None:
        from ..gpu.vlm import MARKER  # noqa: F401  (stdlib-only module)

        cc = self.cfg.caption
        if self._cmd is not None:
            cmd, env, cwd = self._cmd, None, None
        else:
            import os

            from ..local_env import LocalEnv, gpu_for, vlm_quantization

            env_ = LocalEnv(self.cfg)
            gpu = gpu_for(self.cfg)
            quant = vlm_quantization(cc.local_quantize, gpu)
            log.info("caption: loading %s on %s (%s, %s runner); the first run downloads the weights",
                     cc.qwen_model, gpu or f"GPU {self.cfg.local.gpu_index}", "bf16" if quant == "none" else quant,
                     self.cfg.local.runner)
            cmd, env, cwd = env_.command(["k2lora.gpu.vlm", "--serve", "--model", cc.qwen_model, "--quantize", quant],
                                         interactive=True, name=f"k2lora-vlm-{os.getpid()}")
        # stderr is inherited so download / loading progress shows in your terminal
        self.proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, encoding="utf-8", bufsize=1)
        atexit.register(self.close)
        ready = self._read()
        if not ready or not ready.get("ready"):
            code = self.proc.poll()
            self.proc = None
            raise CaptionError(f"the local VLM worker did not start (exit code {code}); see the output above. "
                               "`k2lora doctor --local` checks the environment.")
        log.info("caption: VLM ready (%s)", ", ".join(f"{k}={v}" for k, v in ready.items() if k != "ready"))

    def _read(self) -> dict | None:
        from ..gpu.vlm import MARKER

        assert self.proc and self.proc.stdout
        for line in self.proc.stdout:
            if line.startswith(MARKER):
                return json.loads(line[len(MARKER):])
            if line.strip():
                log.debug("vlm: %s", line.rstrip())
        return None  # EOF: the worker exited

    def _generate(self, requests: list[dict]) -> list[str]:
        if self.proc is None:
            self._start()
        assert self.proc and self.proc.stdin
        self._id += 1
        try:
            self.proc.stdin.write(json.dumps({"id": self._id, "requests": requests}) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise CaptionError(f"the local VLM worker is gone: {e}") from e
        msg = self._read()
        if msg is None:
            raise CaptionError(f"the local VLM worker exited (code {self.proc.poll()})")
        if msg.get("error"):
            raise CaptionError(msg["error"])
        return msg["outputs"]

    def close(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                proc.stdin.flush()
                proc.stdin.close()
            proc.wait(timeout=60)
        except Exception:
            proc.kill()

    # ---------------------------------------------------------------- VisionBackend
    def _one(self, system: str, text: str, images, out_cls, side: int, max_new_tokens: int):
        suffix = json_only_suffix(out_cls)
        imgs = [base64.standard_b64encode(encode_image(p, side)).decode("ascii") for p in images]
        prompt = text + suffix
        last: Exception | None = None
        for attempt in range(2):
            out = self._generate([{"system": system, "text": prompt, "images": imgs, "max_new_tokens": max_new_tokens}])[0]
            try:
                return parse_json_model(out, out_cls)
            except CaptionError as e:
                last = e
                prompt = repair_text(text, e) + suffix
                if attempt == 0:
                    log.info("caption: invalid JSON from the VLM, retrying once (%s)", str(e)[:120])
        raise last  # type: ignore[misc]

    def structured(self, system, text, images, out_cls, *, image_side: int = 1024):
        side = min(image_side, self.max_side, self.PROFILE_SIDE if len(images) > 1 else 10_000)
        return self._one(system, text, images, out_cls, side, max_new_tokens=2048)

    def structured_many(self, system, items, out_cls, *, image_side: int = 1024):
        items = list(items)
        results: list = []
        side = min(image_side, self.max_side)
        for i, (text, imgs) in enumerate(items, 1):
            try:
                results.append(self._one(system, text, imgs, out_cls, side, max_new_tokens=1024))
            except CaptionError as e:
                if self.proc is None or self.proc.poll() is not None:
                    raise  # the worker died: stop rather than fail every remaining image
                log.warning("caption request failed: %s", e)
                results.append(e)
            if i % 5 == 0 or i == len(items):
                log.info("caption: %d/%d", i, len(items))
        return results


def make_backend(cfg) -> VisionBackend:
    cc = cfg.caption
    if cc.backend == "claude":
        return ClaudeBackend(model=cc.model, effort=cc.effort, concurrency=cc.concurrency)
    if cc.backend == "local":
        return LocalVLMBackend(cfg)
    if cc.backend == "qwen_modal":
        return QwenModalBackend(cfg.modal.app_name, cc.qwen_model, cc.qwen_gpu, cfg.modal.environment)
    raise ValueError(f"backend {cc.backend!r} does not use a vision model")
