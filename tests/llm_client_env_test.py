from pdf2epub.utils import llm_client as llm_client_module


def test_openai_compatible_provider_can_read_api_key_from_named_environment(
    monkeypatch,
):
    captured = {}

    class FakeOpenAIClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setenv("TEST_POE_API_KEY", "secret-from-environment")
    monkeypatch.setattr(llm_client_module, "OpenAIClient", FakeOpenAIClient)

    client = llm_client_module.LLMClient({})._create_client_from_provider(
        "poe",
        {
            "type": "openai",
            "api_key_env": "TEST_POE_API_KEY",
            "base_url": "https://api.poe.com/v1",
        },
    )

    assert isinstance(client, FakeOpenAIClient)
    assert captured["api_key"] == "secret-from-environment"
    assert captured["base_url"] == "https://api.poe.com/v1"
