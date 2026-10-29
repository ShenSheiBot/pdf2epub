from pdf2epub.utils.llm_client import LLMClient
from pdf2epub.utils.network_utils import GeminiClient


def test_gemini_4_uses_thinking_level_instead_of_budget():
    thinking = GeminiClient.get_default_config(
        model="publishers/google/models/gemini-4-argon"
    ).thinking_config

    assert thinking.thinking_level == "LOW"
    assert thinking.thinking_budget is None


def test_existing_gemini_models_keep_thinking_budget():
    thinking = GeminiClient.get_default_config(
        model="gemini-3.1-pro-preview"
    ).thinking_config

    assert thinking.thinking_budget == 1024
    assert thinking.thinking_level is None


def test_unified_client_passes_model_to_gemini_config(monkeypatch):
    captured = {}

    class FakeGeminiClient:
        get_default_config = staticmethod(GeminiClient.get_default_config)

        def generate_content_stream(self, *, model, contents, config, operation_name):
            captured["model"] = model
            captured["thinking"] = config.thinking_config
            return "OK"

    client = LLMClient({})
    monkeypatch.setattr(client, "_get_client", lambda provider: FakeGeminiClient())
    monkeypatch.setattr(client, "_get_provider_type", lambda provider: "google")

    result = client.generate_content_stream(
        provider="vertex-online",
        model="gemini-4-argon",
        contents="Reply with exactly OK.",
    )

    assert result == "OK"
    assert captured["model"] == "gemini-4-argon"
    assert captured["thinking"].thinking_level == "LOW"
    assert captured["thinking"].thinking_budget is None


def test_generate_passes_model_to_gemini_config(monkeypatch):
    captured = {}

    class FakeGeminiClient:
        get_default_config = staticmethod(GeminiClient.get_default_config)

        def generate_content_stream(self, *, model, contents, config, **kwargs):
            captured["model"] = model
            captured["thinking"] = config.thinking_config
            return "OK"

    client = LLMClient({})
    monkeypatch.setattr(client, "_get_client", lambda provider: FakeGeminiClient())
    monkeypatch.setattr(client, "_get_provider_type", lambda provider: "google")

    result = client.generate(
        prompt="Reply with exactly OK.",
        model_configs=[
            {
                "provider": "vertex-online",
                "model": "gemini-4-argon",
                "max_retries": 1,
            }
        ],
        operation_name="Argon regression",
    )

    assert result == "OK"
    assert captured["model"] == "gemini-4-argon"
    assert captured["thinking"].thinking_level == "LOW"
    assert captured["thinking"].thinking_budget is None
