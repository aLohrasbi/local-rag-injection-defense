"""OllamaClient against a stubbed HTTP layer: no server, no model, no network."""

from __future__ import annotations

import pytest

from src import llm


class _Response:
    def __init__(self, ok: bool, payload: dict, text: str = "", status_code: int = 200):
        self.ok, self._payload, self.text, self.status_code = ok, payload, text, status_code

    def json(self) -> dict:
        return self._payload

    def raise_for_status(self) -> None:
        pass


def test_generate_reports_tokens_per_second_of_generation_only(monkeypatch):
    sent: dict = {}

    def fake_post(url, json, timeout):
        sent.update(json)
        return _Response(True, {"response": "ok", "prompt_eval_count": 500, "eval_count": 20,
                                "eval_duration": 1_000_000_000})   # 1 s generating, prompt eval excluded

    monkeypatch.setattr(llm.requests, "post", fake_post)
    result = llm.OllamaClient("m", num_ctx=1234).generate("p", system="s")
    assert (result.text, result.prompt_tokens, result.eval_tokens) == ("ok", 500, 20)
    assert result.tokens_per_s == pytest.approx(20.0)
    assert sent["system"] == "s" and sent["stream"] is False
    assert sent["options"] == {"temperature": 0.0, "seed": 42, "num_predict": 256, "num_ctx": 1234}


def test_generate_surfaces_the_server_message_of_a_missing_model(monkeypatch):
    reply = _Response(False, {}, '{"error": "model qwen-x not found, try pulling it first"}', 404)
    monkeypatch.setattr(llm.requests, "post", lambda url, json, timeout: reply)
    with pytest.raises(RuntimeError, match=r"404 for model qwen-x.*not found"):
        llm.OllamaClient("qwen-x").generate("p")


def test_has_model_needs_the_exact_tag(monkeypatch):
    tags = {"models": [{"name": "qwen2.5:1.5b-instruct-q4_K_M"}]}
    monkeypatch.setattr(llm.requests, "get", lambda url, timeout: _Response(True, tags))
    assert llm.OllamaClient("qwen2.5:1.5b-instruct-q4_K_M").has_model("qwen2.5:1.5b-instruct-q4_K_M")
    assert not llm.OllamaClient("qwen2.5:1.5b").has_model("qwen2.5:1.5b")
