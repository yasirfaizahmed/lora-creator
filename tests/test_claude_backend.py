"""Exercise the real Anthropic SDK request/parse path against a mock HTTP transport (no network, no key)."""

import json

import anthropic
import httpx2

from k2lora.caption.backends import ClaudeBackend
from k2lora.caption.schema import ImageCaption

from .conftest import make_image


def _fake_response(payload: dict, stop_reason="end_turn") -> dict:
    return {
        "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [{"type": "text", "text": json.dumps(payload)}],
        "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 1200, "output_tokens": 90},
    }


def test_claude_backend_request_shape_and_parsing(tmp_path):
    img = make_image(tmp_path / "a.png", size=(2400, 1200))
    seen = {}
    label = {"caption": "[trigger], a woman, reads in a cafe", "shot": "medium", "view": "three-quarter",
             "expression": "focused", "outfit": "green sweater", "pose": "sitting", "setting": "cafe",
             "lighting": "warm window light", "medium": "photograph", "character_present": True, "issues": [], "keep": True}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen["url"] = str(request.url)
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        return httpx2.Response(200, json=_fake_response(label))

    client = anthropic.Anthropic(api_key="test-key", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    out = ClaudeBackend(client=client).structured("SYSTEM RULES", "Caption this.", [img], ImageCaption)

    assert isinstance(out, ImageCaption) and out.outfit == "green sweater"
    body = seen["body"]
    assert seen["url"].endswith("/v1/messages?beta=true") or seen["url"].endswith("/v1/messages")
    assert body["model"] == "claude-opus-5-5"
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"]["effort"] == "medium"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in seen["headers"].get("anthropic-beta", "")
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    blocks = body["messages"][0]["content"]
    assert blocks[0]["type"] == "image" and blocks[0]["source"]["media_type"] == "image/jpeg"
    assert blocks[-1] == {"type": "text", "text": "Caption this."}


def test_claude_backend_reports_refusal(tmp_path):
    img = make_image(tmp_path / "a.png")

    def handler(request):
        resp = _fake_response({}, stop_reason="refusal")
        resp["content"] = []
        resp["stop_details"] = {"type": "refusal", "category": None, "explanation": None}
        return httpx2.Response(200, json=resp)

    client = anthropic.Anthropic(api_key="k", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    results = ClaudeBackend(client=client).structured_many("S", [("t", [img])], ImageCaption)
    assert isinstance(results[0], Exception) and "declined" in str(results[0])
