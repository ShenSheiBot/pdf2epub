from types import SimpleNamespace

from pdf2epub.utils import llm_client as llm_client_module
from pdf2epub.utils.network_utils import (
    AnthropicClient,
    OpenAIClient,
    is_transient_openai_error,
)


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


def test_anthropic_adapter_owns_novel_cache_and_soft_stream_cutoff():
    captured = {}

    class FakeStream(list):
        closed = False

        def close(self):
            self.closed = True

    stream = FakeStream([
        SimpleNamespace(
            type="content_block_delta",
            delta=SimpleNamespace(text="第一行\n第二行\n"),
        ),
    ])

    def create(**kwargs):
        captured.update(kwargs)
        return stream

    client = object.__new__(AnthropicClient)
    client.client = SimpleNamespace(
        messages=SimpleNamespace(create=create),
    )
    client.tokenizer = SimpleNamespace(encode=lambda text: list(text))
    client.num_retries = 1
    client.max_backoff_seconds = 0

    result = client.generate_content(
        prompt=[
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "源文" * 60},
            {"role": "assistant", "content": "既有译文"},
            {"role": "user", "content": "继续"},
        ],
        model="test-model",
        max_tokens=100,
        enable_cache=True,
        cache_last_assistant=True,
        soft_output_token_limit=2,
        return_partial_on_hallucination=True,
    )

    assert result == "第一行\n第二行"
    assert stream.closed is True
    assert captured["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert captured["messages"][0]["content"][0]["cache_control"] == {
        "type": "ephemeral"
    }
    assert captured["messages"][1]["content"][0]["cache_control"] == {
        "type": "ephemeral"
    }


def test_openai_compatible_adapter_honors_novel_soft_stream_cutoff():
    class FakeStream(list):
        closed = False

        def close(self):
            self.closed = True

    stream = FakeStream([
        SimpleNamespace(
            choices=[SimpleNamespace(
                delta=SimpleNamespace(content="第一行\n第二行\n"),
                finish_reason=None,
            )],
        ),
    ])
    client = object.__new__(OpenAIClient)
    client.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: stream),
        ),
    )
    client.tokenizer = SimpleNamespace(encode=lambda text: list(text))
    client.num_retries = 1
    client.max_backoff_seconds = 0

    result = client.generate_content(
        prompt=[{"role": "user", "content": "translate"}],
        model="test-model",
        soft_output_token_limit=2,
        return_partial_on_hallucination=True,
    )

    assert result == "第一行\n第二行"
    assert stream.closed is True
    assert client._last_finish_reason == "SOFT_OUTPUT_LIMIT"


def test_openai_compatible_empty_stream_is_retryable():
    assert is_transient_openai_error(
        ValueError("Empty response from OpenAI for verifier")
    ) is True
    assert is_transient_openai_error(
        RuntimeError("Internal server error")
    ) is True


def test_gemini_embedding_task_setting_reaches_sdk_without_affecting_default():
    from pdf2epub.utils.network_utils import GeminiClient

    calls = []

    def embed_content(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])

    transport = object.__new__(GeminiClient)
    transport.client = SimpleNamespace(models=SimpleNamespace(embed_content=embed_content))
    for task in (None, "SEMANTIC_SIMILARITY"):
        provider = {"type": "google"}
        if task:
            provider["embedding_task_type"] = task
        client = llm_client_module.LLMClient({
            "credentials": {"providers": {"embedding": provider}},
        })
        client._clients["embedding"] = transport
        assert client.embed_texts(["text"], provider="embedding") == [[1.0, 0.0]]
    assert "config" not in calls[0]
    assert calls[1]["config"].task_type == "SEMANTIC_SIMILARITY"
