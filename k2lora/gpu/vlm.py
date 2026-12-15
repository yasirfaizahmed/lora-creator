"""Open-weights vision-language captioner (Qwen3-VL by default) used by Modal and by local captioning.

Krea 2 conditions on Qwen3-VL hidden states, so captions written by Qwen3-VL use the same
vocabulary as the model being trained.

Local use is a long-lived worker that speaks JSON lines, so the model loads once per dataset:

  python -m k2lora.gpu.vlm --serve --model Qwen/Qwen3-VL-8B-Instruct --quantize 4bit

  stdin : {"id": 1, "requests": [{"system": str, "text": str, "images": [base64 jpeg], "max_new_tokens": int}]}
          {"op": "shutdown"}
  stdout: @@K2LORA@@ {"ready": true, ...}                once the model is loaded
          @@K2LORA@@ {"id": 1, "outputs": [str, ...]}    or {"id": 1, "error": "..."}

Only lines that start with the marker belong to the protocol; library output goes to stderr.
Standard library only at module level (see k2lora/gpu/__init__.py).
"""

import argparse
import base64
import io
import json
import sys

MARKER = "@@K2LORA@@ "
QUANT_CHOICES = ("none", "8bit", "4bit")


def _decode_image(data):
    from PIL import Image

    raw = data if isinstance(data, (bytes, bytearray)) else base64.b64decode(data)
    return Image.open(io.BytesIO(raw)).convert("RGB")


class VLMRunner:
    """transformers image-text-to-text model in bf16, or bitsandbytes 8-bit / NF4 4-bit for smaller GPUs."""

    def __init__(self, model_id: str, quantize: str = "none", device_map="cuda"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if quantize not in QUANT_CHOICES:
            raise ValueError(f"quantize must be one of {QUANT_CHOICES}")
        kwargs = {"dtype": torch.bfloat16, "device_map": device_map}
        if quantize != "none":
            from transformers import BitsAndBytesConfig

            # The vision tower and output head stay in bf16: they are small and quantizing them costs accuracy.
            keep = ["visual", "lm_head"]
            if quantize == "4bit":
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=keep,
                )
            else:
                kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=keep)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model_id = model_id
        self.quantize = quantize

    def describe(self) -> dict:
        info = {"model": self.model_id, "quantize": self.quantize}
        try:
            import torch

            if torch.cuda.is_available():
                info["gpu"] = torch.cuda.get_device_name(0)
                info["vram_used_gib"] = round(torch.cuda.memory_allocated(0) / 2**30, 1)
        except Exception:
            pass
        return info

    def generate(self, requests: list) -> list:
        import torch

        outs = []
        for req in requests:
            images = [_decode_image(b) for b in req["images"]]
            messages = []
            if req.get("system"):
                messages.append({"role": "system", "content": [{"type": "text", "text": req["system"]}]})
            messages.append({"role": "user", "content": [*({"type": "image", "image": im} for im in images),
                                                         {"type": "text", "text": req["text"]}]})
            inputs = self.processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            ).to(self.model.device)
            try:
                with torch.inference_mode():
                    gen = self.model.generate(**inputs, max_new_tokens=int(req.get("max_new_tokens", 2048)), do_sample=False)
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                raise RuntimeError("CUDA out of memory; use caption.local_quantize: 4bit or a smaller caption.local_max_side") from e
            trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen)]
            text = self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            outs.append(text.split("</think>")[-1].strip())
            del inputs, gen
        return outs


def serve(runner, inp=None, out=None) -> int:
    """JSON-lines loop around anything with .generate(requests) -> list[str]."""
    inp = inp or sys.stdin
    out = out or sys.stdout

    def send(obj: dict) -> None:
        out.write(MARKER + json.dumps(obj) + "\n")
        out.flush()

    ready = {"ready": True}
    if hasattr(runner, "describe"):
        ready.update(runner.describe())
    send(ready)
    for line in inp:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError as e:
            send({"id": None, "error": f"bad request: {e}"})
            continue
        if msg.get("op") == "shutdown":
            send({"id": msg.get("id"), "bye": True})
            break
        try:
            send({"id": msg.get("id"), "outputs": runner.generate(msg["requests"])})
        except Exception as e:  # report and keep serving; the client decides what to retry
            send({"id": msg.get("id"), "error": f"{type(e).__name__}: {e}"[:2000]})
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m k2lora.gpu.vlm")
    ap.add_argument("--serve", action="store_true", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--quantize", choices=QUANT_CHOICES, default="none")
    args = ap.parse_args(argv)
    proto = sys.stdout
    sys.stdout = sys.stderr  # anything a library prints must not corrupt the protocol stream
    runner = VLMRunner(args.model, args.quantize)
    return serve(runner, sys.stdin, proto)


if __name__ == "__main__":
    sys.exit(main())
