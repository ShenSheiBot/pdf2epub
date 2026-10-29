import json
from types import SimpleNamespace

import pytest

from pdf2epub.html_translation.novel_translator import (
    NovelState,
    NovelTranslator,
    TranslationOutcome,
    _NovelProviderQuotaExhausted,
    repair_images,
)
from pdf2epub.html_translation.novel_verifier import (
    VerificationUnavailableError,
    verify_translation,
)
from pdf2epub.html_translation.embedding_utils import (
    check_alignment_embedding,
)


@pytest.fixture
def semantic_tail_verdict(monkeypatch):
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier._check_preamble',
                        lambda *args, **kwargs: 'translation')


@pytest.mark.usefixtures("semantic_tail_verdict")
def test_truncated_novel_translation_continues_same_conversation(monkeypatch):
    translator = object.__new__(NovelTranslator)
    translator._embedding_provider = None
    translator._embedding_model = "unused"
    translator._hallucination_threshold = 0.75
    translator._strip_model_configs = None
    translator._get_model_configs = lambda: [
        {"provider": "anthropic", "model": "test-model"}
    ]
    translator._get_llm_client = lambda: object()

    model_outputs = iter(["译文一\n译文二", "译文三\n译文四"])
    requests = []

    def fake_stream(*, messages, system_text, operation_name, model_config):
        requests.append(messages.copy())
        return next(model_outputs)

    translator._generate_with_model_config = fake_stream

    verifier_inputs = []

    def fake_verify_translation(*, translated_text, **kwargs):
        verifier_inputs.append(translated_text)
        if len(verifier_inputs) == 1:
            return translated_text, "continue"
        return translated_text, "complete"

    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.verify_translation",
        fake_verify_translation,
    )

    outcome = translator._run_translation(
        SimpleNamespace(file_name="chapter.txt"),
        "原文一\n原文二\n原文三\n原文四",
        "",
    )

    assert outcome.text == "译文一\n译文二\n译文三\n译文四"
    assert outcome.failed is False
    assert verifier_inputs == [
        "译文一\n译文二",
        "译文一\n译文二\n译文三\n译文四",
    ]
    assert [message["role"] for message in requests[1]] == [
        "user",
        "assistant",
        "user",
    ]
    assert requests[1][0]["content"] == (
        "请翻译：\n原文一\n原文二\n原文三\n原文四"
    )
    assert requests[1][1]["content"] == "译文一\n译文二"


def test_novel_translator_rejects_languages_its_prompt_cannot_execute(tmp_path):
    with pytest.raises(ValueError, match="Japanese source only"):
        NovelTranslator(
            config={},
            book_title="test",
            source_language="English",
            target_language="Chinese",
            output_dir=tmp_path,
        )


@pytest.mark.usefixtures("semantic_tail_verdict")
def test_verifier_removed_suffix_is_not_kept_in_continuation_history(monkeypatch):
    translator = object.__new__(NovelTranslator)
    translator._embedding_provider = None
    translator._embedding_model = "unused"
    translator._hallucination_threshold = 0.75
    translator._strip_model_configs = None
    translator._get_model_configs = lambda: [
        {"provider": "anthropic", "model": "test-model"}
    ]
    translator._get_llm_client = lambda: object()

    requests = []
    outputs = iter(["有效译文\n我无法翻译该内容", "第二行译文"])

    def fake_stream(**kwargs):
        requests.append([message.copy() for message in kwargs["messages"]])
        return next(outputs)

    translator._generate_with_model_config = fake_stream
    verdicts = iter([
        ("有效译文", "continue"),
        ("有效译文\n第二行译文", "complete"),
    ])
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.verify_translation",
        lambda **kwargs: next(verdicts),
    )

    outcome = translator._run_translation(
        SimpleNamespace(file_name="chapter.txt"),
        "第一行原文\n第二行原文",
        "",
    )

    assert outcome.failed is False
    assert outcome.text == "有效译文\n第二行译文"
    assert [message["role"] for message in requests[1]] == [
        "user",
        "assistant",
        "user",
    ]
    assert requests[1][1]["content"] == "有效译文"
    assert "无法翻译" not in str(requests[1])


def test_single_line_unrelated_output_is_retried_instead_of_continued(
    monkeypatch,
):
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.remove_preamble",
        lambda source, translated, client, models: translated,
    )
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier._check_alignment",
        lambda *args, **kwargs: "D",
    )

    fixed, action = verify_translation(
        source_text="原文一\n原文二",
        translated_text="我无法翻译该内容",
        llm_client=object(),
        model_configs=[],
        embedding_provider="local",
    )

    assert fixed is None
    assert action == "retry"


def test_short_fully_unrelated_output_keeps_no_false_first_line(monkeypatch):
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.remove_preamble",
        lambda source, translated, client, models: translated,
    )
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier._check_alignment",
        lambda *args, **kwargs: "D",
    )

    fixed, action = verify_translation(
        source_text="原文一\n原文二\n原文三\n原文四",
        translated_text="拒绝说明一\n拒绝说明二",
        llm_client=object(),
        model_configs=[],
        embedding_provider="local",
    )

    assert fixed is None
    assert action == "retry"


def test_verifier_unavailable_never_fabricates_alignment_success():
    class FailingClient:
        def generate(self, **kwargs):
            raise RuntimeError("provider unavailable")

    with pytest.raises(VerificationUnavailableError):
        verify_translation(
            source_text="原文",
            translated_text="无法处理该请求",
            llm_client=FailingClient(),
            model_configs=[],
        )


def test_stage_rejects_unverified_output_without_aborting_recovery(monkeypatch):
    translator = object.__new__(NovelTranslator)
    translator._embedding_provider = "local"
    translator._embedding_model = "embedding"
    translator._hallucination_threshold = 0.6
    translator._strip_model_configs = None
    translator._get_model_configs = lambda: [
        {"provider": "poe", "model": "deepseek-v4-pro"}
    ]
    translator._get_llm_client = lambda: object()
    translator._generate_with_model_config = lambda **kwargs: "未认证译文"
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.verify_translation",
        lambda **kwargs: (_ for _ in ()).throw(
            VerificationUnavailableError("empty verifier response")
        ),
    )

    outcome = translator._run_translation(
        SimpleNamespace(file_name="chapter.txt"),
        "原文",
        "",
    )

    assert outcome.status == "rejected"
    assert outcome.text == ""


def test_alignment_c_is_retried_instead_of_accepted():
    class MisalignmentClient:
        def generate(self, **kwargs):
            if kwargs["operation_name"] == "Verifier preamble check":
                return "translation"
            return "C"

    fixed, action = verify_translation(
        source_text="原文一\n原文二",
        translated_text="错位译文一\n错位译文二",
        llm_client=MisalignmentClient(),
        model_configs=[],
    )

    assert fixed is None
    assert action == "retry"


def test_malformed_preamble_verdict_does_not_fail_open():
    class MalformedClient:
        def generate(self, **kwargs):
            return "uncertain"

    with pytest.raises(VerificationUnavailableError):
        verify_translation(
            source_text="原文一\n原文二",
            translated_text="译文一\n译文二",
            llm_client=MalformedClient(),
            model_configs=[],
        )


def test_embedding_window_requires_translation_coverage_not_one_matching_pair():
    vectors = {
        "原文一": [1.0, 0.0],
        "原文二": [0.0, 1.0],
        "译文一": [1.0, 0.0],
        "拒绝二": [0.0, -1.0],
    }

    class FakeEmbeddingClient:
        def embed_texts(self, texts, **kwargs):
            return [vectors[text] for text in texts]

    assert check_alignment_embedding(
        ["原文一", "原文二"],
        ["译文一", "拒绝二"],
        FakeEmbeddingClient(),
        embedding_provider="local",
        hallucination_threshold=0.6,
    ) == "D"


def test_equal_line_completion_only_embeds_tail_window(monkeypatch):
    calls = []

    class FakeClient:
        def embed_texts(self, texts, **kwargs):
            calls.append(list(texts))
            return [[1.0, 0.0] for _ in texts]

        def generate(self, **kwargs):
            raise AssertionError("equal-line completion must not use an LLM verifier")

    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.remove_preamble",
        lambda source_lines, translated_lines, client, models: translated_lines,
    )

    fixed, action = verify_translation(
        source_text="\n".join(f"原文{i}" for i in range(6)),
        translated_text="\n".join(f"译文{i}" for i in range(6)),
        llm_client=FakeClient(),
        model_configs=[],
        embedding_provider="local",
        embedding_model="test",
        hallucination_threshold=0.6,
    )

    assert action == "complete"
    assert fixed == "\n".join(f"译文{i}" for i in range(6))
    assert [len(texts) for texts in calls] == [6, 5]


def test_partial_image_repair_does_not_insert_future_placeholder():
    source = "\n".join([
        "原文一",
        "原文二",
        "原文三",
        "原文四",
        "[Image: future.jpg]",
        "原文五",
    ])

    repaired = repair_images(
        source,
        "译文一\n译文二",
        complete=False,
    )

    assert repaired == "译文一\n译文二"


@pytest.mark.usefixtures("semantic_tail_verdict")
def test_resume_rejects_invalid_short_prefix_before_model_request(monkeypatch):
    translator = object.__new__(NovelTranslator)
    translator._embedding_provider = None
    translator._embedding_model = "unused"
    translator._hallucination_threshold = 0.75
    translator._strip_model_configs = None
    translator._get_model_configs = lambda: [
        {"provider": "anthropic", "model": "test-model"}
    ]
    translator._get_llm_client = lambda: object()

    requests = []

    def fake_stream(**kwargs):
        requests.append([message.copy() for message in kwargs["messages"]])
        return "清洁译文一\n清洁译文二"

    translator._generate_with_model_config = fake_stream
    verdicts = iter([
        (None, "retry"),
        ("清洁译文一\n清洁译文二", "complete"),
    ])
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.verify_translation",
        lambda **kwargs: next(verdicts),
    )

    outcome = translator._run_translation(
        SimpleNamespace(file_name="chapter.txt"),
        "原文一\n原文二",
        "",
        existing_translation="我已多次明确答复",
    )

    assert outcome.failed is False
    assert outcome.text == "清洁译文一\n清洁译文二"
    assert len(requests) == 1
    assert [message["role"] for message in requests[0]] == ["user"]
    assert "我已多次明确答复" not in str(requests[0])


@pytest.mark.usefixtures("semantic_tail_verdict")
def test_greedy_retry_uses_validated_translation_as_conversation_example(monkeypatch):
    translator = object.__new__(NovelTranslator)
    translator._embedding_provider = None
    translator._embedding_model = "unused"
    translator._hallucination_threshold = 0.75
    translator._strip_model_configs = None
    translator._get_model_configs = lambda: [
        {"provider": "anthropic", "model": "test-model"}
    ]
    translator._get_llm_client = lambda: object()

    requests = []

    def fake_stream(*, messages, system_text, operation_name, model_config):
        requests.append([message.copy() for message in messages])
        return "目标译文一\n目标译文二"

    translator._generate_with_model_config = fake_stream
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.verify_translation",
        lambda **kwargs: (kwargs["translated_text"], "complete"),
    )

    outcome = translator._run_translation(
        SimpleNamespace(file_name="target.txt"),
        "目标原文一\n目标原文二",
        "",
        exemplar=("示例原文一\n示例原文二", "示例译文一\n示例译文二"),
    )

    assert outcome.text == "目标译文一\n目标译文二"
    assert outcome.failed is False
    assert [message["role"] for message in requests[0]] == [
        "user",
        "assistant",
        "user",
    ]
    assert requests[0][0]["content"] == "请翻译：\n示例原文一\n示例原文二"
    assert requests[0][1]["content"] == "示例译文一\n示例译文二"
    assert requests[0][2]["content"] == "请翻译：\n目标原文一\n目标原文二"


@pytest.mark.usefixtures("semantic_tail_verdict")
def test_greedy_retry_can_stack_two_validated_translation_examples(monkeypatch):
    translator = object.__new__(NovelTranslator)
    translator._embedding_provider = None
    translator._embedding_model = "unused"
    translator._hallucination_threshold = 0.75
    translator._strip_model_configs = None
    translator._get_model_configs = lambda: [
        {"provider": "anthropic", "model": "test-model"}
    ]
    translator._get_llm_client = lambda: object()

    requests = []
    translator._generate_with_model_config = lambda **kwargs: (
        requests.append([message.copy() for message in kwargs["messages"]])
        or "目标译文"
    )
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.verify_translation",
        lambda **kwargs: (kwargs["translated_text"], "complete"),
    )

    outcome = translator._run_translation(
        SimpleNamespace(file_name="target.txt"),
        "目标原文",
        "",
        exemplar=[
            ("示例甲原文", "示例甲译文"),
            ("示例乙原文", "示例乙译文"),
        ],
    )

    assert outcome.text == "目标译文"
    assert outcome.failed is False
    assert [message["role"] for message in requests[0]] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert requests[0][0]["content"] == "请翻译：\n示例甲原文"
    assert requests[0][1]["content"] == "示例甲译文"
    assert requests[0][2]["content"] == "请翻译：\n示例乙原文"
    assert requests[0][3]["content"] == "示例乙译文"
    assert requests[0][4]["content"] == "请翻译：\n目标原文"


@pytest.mark.usefixtures("semantic_tail_verdict")
def test_explicit_body_fallback_uses_only_selected_model_with_two_examples(
    monkeypatch,
):
    translator = object.__new__(NovelTranslator)
    translator._embedding_provider = None
    translator._embedding_model = "unused"
    translator._hallucination_threshold = 0.75
    translator._strip_model_configs = None
    translator._get_model_configs = lambda: [
        {"provider": "anthropic", "model": "k3-256k"},
        {"provider": "poe", "model": "deepseek-v4-pro"},
    ]

    calls = []

    class FakeClient:
        def generate_content_stream(self, **kwargs):
            calls.append(kwargs)
            return "目标译文一\n目标译文二"

    translator._get_llm_client = lambda: FakeClient()
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.verify_translation",
        lambda **kwargs: (kwargs["translated_text"], "complete"),
    )

    outcome = translator._run_translation(
        SimpleNamespace(file_name="target.txt"),
        "目标原文一\n目标原文二",
        "",
        exemplar=[
            ("示例甲原文", "示例甲译文"),
            ("示例乙原文", "示例乙译文"),
        ],
        model_config={"provider": "poe", "model": "deepseek-v4-pro"},
    )

    assert outcome.text == "目标译文一\n目标译文二"
    assert outcome.failed is False
    assert len(calls) == 1
    assert calls[0]["provider"] == "poe"
    assert calls[0]["model"] == "deepseek-v4-pro"
    assert [message["role"] for message in calls[0]["contents"]] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]


@pytest.mark.usefixtures("semantic_tail_verdict")
def test_verifier_chain_never_moves_backward_from_selected_body_model(
    monkeypatch,
):
    translator = object.__new__(NovelTranslator)
    translator._embedding_provider = None
    translator._embedding_model = "unused"
    translator._hallucination_threshold = 0.75
    translator._strip_model_configs = None
    models = [
        {"provider": "anthropic", "model": "k3-256k"},
        {"provider": "poe", "model": "deepseek-v4-pro"},
    ]
    translator._get_model_configs = lambda: models
    translator._get_llm_client = lambda: object()
    translator._generate_with_model_config = lambda **kwargs: "目标译文"
    observed = []

    def fake_verify(**kwargs):
        observed.append([
            (item["provider"], item["model"])
            for item in kwargs["model_configs"]
        ])
        return kwargs["translated_text"], "complete"

    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.verify_translation",
        fake_verify,
    )

    translator._run_translation(
        SimpleNamespace(file_name="primary.txt"),
        "目标原文",
        "",
        model_config=models[0],
    )
    translator._run_translation(
        SimpleNamespace(file_name="fallback.txt"),
        "目标原文",
        "",
        model_config=models[1],
    )

    assert observed == [
        [("anthropic", "k3-256k"), ("poe", "deepseek-v4-pro")],
        [("poe", "deepseek-v4-pro")],
    ]


@pytest.mark.usefixtures("semantic_tail_verdict")
def test_empty_continuation_is_retried_without_poisoning_conversation(monkeypatch):
    translator = object.__new__(NovelTranslator)
    translator._embedding_provider = None
    translator._embedding_model = "unused"
    translator._hallucination_threshold = 0.75
    translator._strip_model_configs = None
    translator._get_model_configs = lambda: [
        {"provider": "anthropic", "model": "test-model"}
    ]
    translator._get_llm_client = lambda: object()

    model_outputs = iter(["译文一\n译文二", "", "译文三\n译文四"])
    requests = []

    def fake_stream(*, messages, system_text, operation_name, model_config):
        requests.append([message.copy() for message in messages])
        return next(model_outputs)

    translator._generate_with_model_config = fake_stream

    verifier_calls = 0

    def fake_verify_translation(*, translated_text, **kwargs):
        nonlocal verifier_calls
        verifier_calls += 1
        if verifier_calls == 1:
            return translated_text, "continue"
        return translated_text, "complete"

    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.verify_translation",
        fake_verify_translation,
    )

    outcome = translator._run_translation(
        SimpleNamespace(file_name="chapter.txt"),
        "原文一\n原文二\n原文三\n原文四",
        "",
    )

    assert outcome.text == "译文一\n译文二\n译文三\n译文四"
    assert outcome.failed is False
    assert len(requests) == 3
    assert requests[2] == requests[1]
    assert all(
        message.get("content")
        for request in requests
        for message in request
        if message.get("role") == "assistant"
    )


class _HTTP400Error(Exception):
    status_code = 400


@pytest.mark.usefixtures("semantic_tail_verdict")
def test_http_400_continuation_is_retried_as_translation_failure(monkeypatch):
    translator = object.__new__(NovelTranslator)
    translator._embedding_provider = None
    translator._embedding_model = "unused"
    translator._hallucination_threshold = 0.75
    translator._strip_model_configs = None
    translator._get_model_configs = lambda: [
        {"provider": "anthropic", "model": "test-model"}
    ]
    translator._get_llm_client = lambda: object()

    calls = 0
    requests = []

    def fake_stream(*, messages, system_text, operation_name, model_config):
        nonlocal calls
        calls += 1
        requests.append([message.copy() for message in messages])
        if calls == 1:
            return "译文一\n译文二"
        if calls == 2:
            raise _HTTP400Error("request rejected")
        return "译文三\n译文四"

    translator._generate_with_model_config = fake_stream

    verifier_calls = 0

    def fake_verify_translation(*, translated_text, **kwargs):
        nonlocal verifier_calls
        verifier_calls += 1
        if verifier_calls == 1:
            return translated_text, "continue"
        return translated_text, "complete"

    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.verify_translation",
        fake_verify_translation,
    )

    outcome = translator._run_translation(
        SimpleNamespace(file_name="chapter.txt"),
        "原文一\n原文二\n原文三\n原文四",
        "",
    )

    assert outcome.text == "译文一\n译文二\n译文三\n译文四"
    assert outcome.failed is False
    assert requests[2] == requests[1]


def test_exhausted_http_400_preserves_prefix_and_marks_chapter_failed(monkeypatch):
    translator = object.__new__(NovelTranslator)
    translator._embedding_provider = None
    translator._embedding_model = "unused"
    translator._hallucination_threshold = 0.75
    translator._strip_model_configs = None
    translator._get_model_configs = lambda: [
        {"provider": "anthropic", "model": "test-model"}
    ]
    translator._get_llm_client = lambda: object()

    calls = 0

    def fake_stream(*, messages, system_text, operation_name, model_config):
        nonlocal calls
        calls += 1
        if calls == 1:
            return "译文一\n译文二"
        raise _HTTP400Error("request rejected")

    translator._generate_with_model_config = fake_stream
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.verify_translation",
        lambda **kwargs: (kwargs["translated_text"], "continue"),
    )

    outcome = translator._run_translation(
        SimpleNamespace(file_name="chapter.txt"),
        "原文一\n原文二\n原文三\n原文四",
        "",
    )

    assert outcome.text == "译文一\n译文二"
    assert outcome.failed is True
    assert calls == 3


def test_default_translation_does_not_restart_after_validated_failure(monkeypatch):
    translator = object.__new__(NovelTranslator)
    translator._embedding_provider = None
    translator._embedding_model = "unused"
    translator._hallucination_threshold = 0.75
    translator._strip_model_configs = None
    translator._get_model_configs = lambda: [
        {"provider": "anthropic", "model": "test-model"}
    ]
    translator._get_llm_client = lambda: object()

    requests = []
    translator._generate_with_model_config = lambda **kwargs: (
        requests.append(kwargs["messages"])
        or "不完整译文"
    )
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.verify_translation",
        lambda **kwargs: (kwargs["translated_text"], "retry"),
    )

    outcome = translator._run_translation(
        SimpleNamespace(file_name="chapter.txt"),
        "原文一\n原文二",
        "",
    )

    assert outcome.text == ""
    assert outcome.failed is True
    assert len(requests) == 1


def test_rejected_fresh_translation_is_not_saved_or_added_to_glossary(tmp_path):
    translator = object.__new__(NovelTranslator)
    translator.translated_dir = tmp_path / "translated_novel"
    translator.translated_dir.mkdir()
    translator._count_tokens = lambda text: 1

    source_path = tmp_path / "chapter.txt"
    source_path.write_text("原文一\n原文二", encoding="utf-8")
    unit = SimpleNamespace(text_path=source_path, file_name="chapter")

    extracted = []
    translator.glossary_manager = SimpleNamespace(
        recall=lambda source: "",
        extract_and_update=lambda *args, **kwargs: extracted.append((args, kwargs)),
    )
    translator._run_translation = lambda *args, **kwargs: TranslationOutcome(
        "拒绝输出",
        "rejected",
    )

    failed = translator._translate_chapter(unit)

    assert failed is True
    assert not (translator.translated_dir / source_path.name).exists()
    assert extracted == []


def test_retranslation_preserves_existing_body_if_image_repair_breaks_lines(
    tmp_path,
):
    translator = _make_recovery_translator(tmp_path)
    translator.state_path = tmp_path / "novel_state.json"
    translator._count_tokens = lambda text: 1
    translator.glossary_manager = None
    unit = _recovery_unit(tmp_path, 3, "chapter")
    unit.text_path.write_text(
        "原文一 [Image: cover.jpg]\n原文二",
        encoding="utf-8",
    )
    destination = translator.translated_dir / unit.text_path.name
    destination.write_text("既有译文一\n既有译文二", encoding="utf-8")
    translator._run_translation = lambda *args, **kwargs: TranslationOutcome(
        "新译文一\n新译文二",
        "complete",
    )

    outcome = translator.retranslate_unit(unit)

    assert outcome.status == "rejected"
    assert destination.read_text(encoding="utf-8") == "既有译文一\n既有译文二"


def test_verifier_does_not_accept_a_translation_missing_one_line(monkeypatch):
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier._check_preamble",
        lambda *args, **kwargs: "translation",
    )
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier._check_alignment",
        lambda *args, **kwargs: "A",
    )

    fixed, action = verify_translation(
        source_text="原文一\n原文二\n原文三\n原文四\n原文五\n原文六",
        translated_text="译文一\n译文二\n译文三\n译文四\n译文五",
        llm_client=object(),
        model_configs=[],
    )

    assert fixed == "译文一\n译文二\n译文三\n译文四\n译文五"
    assert action == "continue"


def test_verifier_retries_small_excess_line_count_without_rewriting(monkeypatch):
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier._check_preamble",
        lambda *args, **kwargs: "translation",
    )
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier._check_alignment",
        lambda *args, **kwargs: "A",
    )
    fixed, action = verify_translation(
        source_text="原文一\n原文二",
        translated_text="拆分译文一\n拆分译文二\n译文二",
        llm_client=object(),
        model_configs=[],
        embedding_provider="local",
    )

    assert fixed == "拆分译文一\n拆分译文二\n译文二"
    assert action == "retry"


@pytest.mark.usefixtures("semantic_tail_verdict")
def test_existing_incomplete_translation_continues_as_assistant_prefix(monkeypatch):
    translator = object.__new__(NovelTranslator)
    translator._embedding_provider = None
    translator._embedding_model = "unused"
    translator._hallucination_threshold = 0.75
    translator._strip_model_configs = None
    translator._get_model_configs = lambda: [
        {"provider": "anthropic", "model": "test-model"}
    ]
    translator._get_llm_client = lambda: object()

    requests = []

    def fake_stream(*, messages, system_text, operation_name, model_config):
        requests.append(messages.copy())
        return "译文四"

    translator._generate_with_model_config = fake_stream
    verdicts = iter(["continue", "complete"])
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.verify_translation",
        lambda **kwargs: (kwargs["translated_text"], next(verdicts)),
    )

    outcome = translator._run_translation(
        SimpleNamespace(file_name="chapter.txt"),
        "原文一\n原文二\n原文三\n原文四",
        "",
        existing_translation="译文一\n译文二\n译文三",
    )

    assert outcome.text == "译文一\n译文二\n译文三\n译文四"
    assert outcome.failed is False
    assert [message["role"] for message in requests[0]] == [
        "user",
        "assistant",
        "user",
    ]
    assert requests[0][0]["content"] == "请翻译：\n原文一\n原文二\n原文三\n原文四"
    assert requests[0][1]["content"] == "译文一\n译文二\n译文三"


def _recovery_unit(tmp_path, index, name, lines=2):
    source = tmp_path / f"{index:03d}_{name}.txt"
    source.write_text(
        "\n".join(f"{name}原文{line}" for line in range(lines)),
        encoding="utf-8",
    )
    return SimpleNamespace(
        spine_index=index,
        file_name=name,
        text_path=source,
        has_content=True,
    )


def _write_complete_pair(translator, unit):
    source_lines = [
        line for line in unit.text_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    (translator.translated_dir / unit.text_path.name).write_text(
        "\n".join(f"{unit.file_name}译文{index}" for index, _ in enumerate(source_lines)),
        encoding="utf-8",
    )


def _make_recovery_translator(tmp_path, models=None):
    translator = object.__new__(NovelTranslator)
    translator.translated_dir = tmp_path / "translated_novel"
    translator.translated_dir.mkdir()
    translator.glossary_manager = None
    translator._get_model_configs = lambda: models or [
        {"provider": "kimi", "model": "k3-256k"},
        {"provider": "poe", "model": "deepseek-v4-pro"},
    ]
    return translator


def test_recovery_advances_models_and_example_counts_without_replacement(tmp_path):
    models = [
        {"provider": "kimi", "model": "k3-256k"},
        {"provider": "poe", "model": "deepseek-v4-pro"},
        {"provider": "third", "model": "frontier"},
    ]
    translator = _make_recovery_translator(tmp_path, models)
    seed_a = _recovery_unit(tmp_path, 0, "seed-a", lines=4)
    seed_b = _recovery_unit(tmp_path, 1, "seed-b", lines=3)
    target = _recovery_unit(tmp_path, 2, "target")
    _write_complete_pair(translator, seed_a)
    _write_complete_pair(translator, seed_b)

    calls = []

    def fake_translate(unit, *, exemplar=None, model_config=None, **kwargs):
        example_count = len(exemplar or [])
        identity = (model_config["provider"], model_config["model"])
        calls.append((identity, example_count, tuple(exemplar or [])))
        if identity == ("third", "frontier") and example_count == 1:
            _write_complete_pair(translator, unit)
            return False
        return True

    translator._translate_chapter = fake_translate
    stages = {}
    origins = {}
    validated = {0, 1}
    persisted = []

    result = translator._recover_failed_with_model_stages(
        [target],
        [seed_a, seed_b, target],
        validated,
        stages,
        origins,
        progress_callback=lambda refs, current, current_origins, valid: persisted.append(
            (tuple(refs), dict(current), dict(current_origins), set(valid))
        ),
    )

    assert [(identity, count) for identity, count, _ in calls] == [
        (("kimi", "k3-256k"), 0),
        (("kimi", "k3-256k"), 1),
        (("kimi", "k3-256k"), 2),
        (("poe", "deepseek-v4-pro"), 0),
        (("poe", "deepseek-v4-pro"), 1),
        (("poe", "deepseek-v4-pro"), 2),
        (("third", "frontier"), 0),
        (("third", "frontier"), 1),
    ]
    assert all(snapshot[0] == (0, 1) for snapshot in persisted)
    first_example = calls[1][2][0]
    assert all(
        not examples or examples[0] == first_example
        for _, _, examples in calls
    )
    assert origins[2] == ("third", "frontier", 1)
    assert result["remaining"] == []
    assert result["recovered_by_model"] == {"third/frontier": 1}


def test_recovery_resumes_after_persisted_primary_two_example_failure(tmp_path):
    translator = _make_recovery_translator(tmp_path)
    seed_a = _recovery_unit(tmp_path, 0, "seed-a")
    seed_b = _recovery_unit(tmp_path, 1, "seed-b")
    target = _recovery_unit(tmp_path, 2, "target")
    for seed in (seed_a, seed_b):
        _write_complete_pair(translator, seed)

    calls = []

    def fake_translate(unit, *, exemplar=None, model_config=None, **kwargs):
        calls.append((model_config["provider"], len(exemplar or [])))
        _write_complete_pair(translator, unit)
        return False

    translator._translate_chapter = fake_translate
    stages = {(2, "kimi", "k3-256k"): 2}

    result = translator._recover_failed_with_model_stages(
        [target],
        [seed_a, seed_b, target],
        {0, 1},
        stages,
        {},
        references=[
            (seed_a, translator._translation_pair(seed_a)),
            (seed_b, translator._translation_pair(seed_b)),
        ],
    )

    assert calls == [("poe", 0)]
    assert result["remaining"] == []


def test_fallback_recovery_becomes_fixed_example_within_same_cli(tmp_path):
    translator = _make_recovery_translator(tmp_path)
    first = _recovery_unit(tmp_path, 0, "first")
    second = _recovery_unit(tmp_path, 1, "second")
    calls = []

    def fake_translate(unit, *, exemplar=None, model_config=None, **kwargs):
        identity = (model_config["provider"], model_config["model"])
        example_count = len(exemplar or [])
        calls.append((unit.spine_index, identity, example_count))
        succeeds = (
            unit.spine_index == 0
            and identity == ("poe", "deepseek-v4-pro")
            and example_count == 0
        ) or (
            unit.spine_index == 1
            and identity == ("kimi", "k3-256k")
            and example_count == 1
        )
        if succeeds:
            _write_complete_pair(translator, unit)
            return False
        return True

    translator._translate_chapter = fake_translate
    stages = {
        (0, "kimi", "k3-256k"): 0,
        (1, "kimi", "k3-256k"): 0,
    }
    persisted_references = []

    result = translator._recover_failed_with_model_stages(
        [first, second],
        [first, second],
        set(),
        stages,
        {},
        progress_callback=lambda refs, *_: persisted_references.append(tuple(refs)),
    )

    assert (0, ("poe", "deepseek-v4-pro"), 0) in calls
    assert (1, ("kimi", "k3-256k"), 1) in calls
    assert result["remaining"] == []
    assert result["reference_spine_indices"] == [0, 1]
    assert persisted_references[-1] == (0, 1)


def test_provider_exception_does_not_advance_recovery_stage(tmp_path):
    translator = _make_recovery_translator(tmp_path)
    seed = _recovery_unit(tmp_path, 0, "seed")
    target = _recovery_unit(tmp_path, 1, "target")
    _write_complete_pair(translator, seed)
    translator._translate_chapter = lambda *args, **kwargs: (_ for _ in ()).throw(
        RuntimeError("provider unavailable")
    )
    stages = {}
    persisted = []

    with pytest.raises(RuntimeError, match="provider unavailable"):
        translator._recover_failed_with_model_stages(
            [target],
            [seed, target],
            {0},
            stages,
            {},
            progress_callback=lambda refs, current, origins, valid: persisted.append(
                dict(current)
            ),
        )

    assert stages == {}
    assert persisted == [{}]


def test_quota_exhaustion_stops_recovery_without_advancing_stage(tmp_path):
    translator = _make_recovery_translator(tmp_path)
    seed = _recovery_unit(tmp_path, 0, "seed")
    target = _recovery_unit(tmp_path, 1, "target")
    _write_complete_pair(translator, seed)
    calls = []

    def fake_translate(unit, *, model_config=None, exemplar=None, **kwargs):
        identity = (model_config["provider"], model_config["model"])
        calls.append((identity, len(exemplar or [])))
        if identity == ("kimi", "k3-256k"):
            raise _NovelProviderQuotaExhausted("quota exhausted")
        _write_complete_pair(translator, unit)
        return False

    translator._translate_chapter = fake_translate
    stages = {}
    with pytest.raises(_NovelProviderQuotaExhausted, match="quota exhausted"):
        translator._recover_failed_with_model_stages(
            [target],
            [seed, target],
            {0},
            stages,
            {},
        )

    assert calls == [(("kimi", "k3-256k"), 0)]
    assert (1, "kimi", "k3-256k") not in stages
    assert (1, "poe", "deepseek-v4-pro") not in stages


def test_initial_quota_exhaustion_stops_cli_without_fallback(tmp_path):
    translator = _make_recovery_translator(tmp_path)
    translator.resume = False
    translator.state_path = tmp_path / "novel_state.json"
    target = _recovery_unit(tmp_path, 0, "target")
    calls = []

    def fake_translate(unit, *, model_config=None, **kwargs):
        calls.append((model_config["provider"], model_config["model"]))
        raise _NovelProviderQuotaExhausted("quota exhausted")

    translator._translate_chapter = fake_translate

    with pytest.raises(_NovelProviderQuotaExhausted, match="quota exhausted"):
        translator.translate_all([target])

    assert calls == [("kimi", "k3-256k")]
    persisted = NovelState.load(translator.state_path)
    assert persisted.current_unit_index == 0
    assert persisted.model_recovery_stages == {}


def test_body_success_is_persisted_before_best_effort_glossary(tmp_path):
    translator = _make_recovery_translator(tmp_path)
    translator.glossary_manager = SimpleNamespace(
        rollback_chapter=lambda chapter: None,
    )
    seed = _recovery_unit(tmp_path, 0, "seed")
    target = _recovery_unit(tmp_path, 1, "target")
    _write_complete_pair(translator, seed)

    def fake_translate(unit, **kwargs):
        _write_complete_pair(translator, unit)
        return False

    translator._translate_chapter = fake_translate
    translator._refresh_translation_glossary = lambda *args, **kwargs: (
        _ for _ in ()
    ).throw(RuntimeError("glossary unavailable"))
    persisted = []

    result = translator._recover_failed_with_model_stages(
        [target],
        [seed, target],
        {0},
        {},
        {},
        progress_callback=lambda refs, stages, origins, valid: persisted.append(
            (dict(origins), set(valid))
        ),
    )

    assert result["remaining"] == []
    assert persisted[-1] == ({1: ("kimi", "k3-256k", 0)}, {0, 1})


def test_recovery_example_selection_prefers_fallback_then_primary_recovery(
    tmp_path,
):
    translator = _make_recovery_translator(tmp_path)
    ordinary = _recovery_unit(tmp_path, 0, "ordinary", lines=20)
    primary_recovered = _recovery_unit(tmp_path, 1, "primary", lines=3)
    fallback_recovered = _recovery_unit(tmp_path, 2, "fallback", lines=2)
    for unit in (ordinary, primary_recovered, fallback_recovered):
        _write_complete_pair(translator, unit)

    selected = translator._select_recovery_exemplars(
        [ordinary, primary_recovered, fallback_recovered],
        {0, 1, 2},
        set(),
        success_origins={
            0: ("kimi", "k3-256k", 0),
            1: ("kimi", "k3-256k", 2),
            2: ("poe", "deepseek-v4-pro", 2),
        },
    )

    assert [unit.spine_index for unit, _ in selected] == [2, 1]


def test_recovery_persists_longer_verified_partial_for_next_stage(tmp_path):
    translator = _make_recovery_translator(tmp_path)
    translator._count_tokens = lambda text: 1
    target = _recovery_unit(tmp_path, 1, "target", lines=3)
    destination = translator.translated_dir / target.text_path.name
    destination.write_text("已验证前缀一", encoding="utf-8")
    translator._run_translation = lambda *args, **kwargs: TranslationOutcome(
        "已验证前缀一\n已验证前缀二",
        "verified_partial",
    )

    assert translator._translate_chapter(
        target,
        existing_translation="已验证前缀一",
    ) is True
    assert destination.read_text(encoding="utf-8") == (
        "已验证前缀一\n已验证前缀二"
    )


def test_recovery_does_not_replace_partial_with_shorter_failure(tmp_path):
    translator = _make_recovery_translator(tmp_path)
    translator._count_tokens = lambda text: 1
    target = _recovery_unit(tmp_path, 1, "target", lines=3)
    destination = translator.translated_dir / target.text_path.name
    destination.write_text("前缀一\n前缀二", encoding="utf-8")
    translator._run_translation = lambda *args, **kwargs: TranslationOutcome(
        "退化输出",
        "rejected",
    )

    assert translator._translate_chapter(
        target,
        existing_translation="前缀一\n前缀二",
    ) is True
    assert destination.read_text(encoding="utf-8") == "前缀一\n前缀二"


def test_verified_partial_replaces_longer_rejected_disk_output(tmp_path):
    translator = _make_recovery_translator(tmp_path)
    translator._count_tokens = lambda text: 1
    target = _recovery_unit(tmp_path, 1, "target", lines=5)
    destination = translator.translated_dir / target.text_path.name
    destination.write_text(
        "拒绝一\n拒绝二\n拒绝三\n拒绝四\n拒绝五",
        encoding="utf-8",
    )
    translator._run_translation = lambda *args, **kwargs: TranslationOutcome(
        "已验证前缀一\n已验证前缀二",
        "verified_partial",
    )

    assert translator._translate_chapter(
        target,
        existing_translation=destination.read_text(encoding="utf-8"),
    ) is True
    assert destination.read_text(encoding="utf-8") == (
        "已验证前缀一\n已验证前缀二"
    )


def test_recovery_reads_each_stage_from_latest_persisted_partial(tmp_path):
    translator = _make_recovery_translator(tmp_path)
    seed = _recovery_unit(tmp_path, 0, "seed")
    target = _recovery_unit(tmp_path, 1, "target")
    _write_complete_pair(translator, seed)
    destination = translator.translated_dir / target.text_path.name
    destination.write_text("前缀一", encoding="utf-8")
    seen = []

    def fake_translate(unit, *, existing_translation=None, **kwargs):
        seen.append(existing_translation)
        if len(seen) == 1:
            destination.write_text("前缀一\n前缀二", encoding="utf-8")
        return True

    translator._translate_chapter = fake_translate
    translator._recover_failed_with_model_stages(
        [target], [seed, target], {0}, {}, {}
    )

    assert seen[:2] == ["前缀一", "前缀一\n前缀二"]


def test_resume_skips_validated_output_even_before_completed_cursor(tmp_path):
    translator = _make_recovery_translator(tmp_path)
    translator.resume = True
    translator.state_path = tmp_path / "novel_state.json"
    translator._embedding_provider = None
    translator._embedding_model = "unused"
    translator._hallucination_threshold = 0.75
    translator._strip_model_configs = None

    recovered = _recovery_unit(tmp_path, 0, "chapter")
    _write_complete_pair(translator, recovered)
    trailing = SimpleNamespace(
        spine_index=1,
        file_name="trailing",
        text_path=None,
        has_content=False,
    )
    state = NovelState()
    translator._record_validation(
        state,
        recovered,
        ("kimi", "k3-256k", 0),
    )
    state.save(translator.state_path)
    translator._validate_existing_translation = lambda unit: (_ for _ in ()).throw(
        AssertionError("persisted validation must bypass revalidation")
    )
    translator._translate_chapter = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("persisted validation must bypass translation")
    )

    summary = translator.translate_all([recovered, trailing])

    assert summary["translated"] == 0
    assert summary["skipped"] == 2
    assert NovelState.load(translator.state_path).current_unit_index == 2


def test_resume_revalidates_when_equal_line_source_content_changes(tmp_path):
    translator = _make_recovery_translator(tmp_path)
    translator.resume = True
    translator.state_path = tmp_path / "novel_state.json"
    translator._embedding_provider = None
    translator._embedding_model = "unused"
    translator._hallucination_threshold = 0.75
    translator._strip_model_configs = None

    unit = _recovery_unit(tmp_path, 0, "chapter")
    _write_complete_pair(translator, unit)
    state = NovelState(current_unit_index=1)
    translator._record_validation(state, unit, ("kimi", "k3-256k", 0))
    state.save(translator.state_path)

    unit.text_path.write_text("全新原文一\n全新原文二", encoding="utf-8")
    translator._validate_existing_translation = lambda candidate: False
    observed = []

    def fake_recovery(failed, *_args, **_kwargs):
        observed.extend(item.spine_index for item in failed)
        return {
            "attempts": 0,
            "recovered": 0,
            "remaining": [0],
            "reference_spine_indices": [],
            "recovered_by_model": {},
        }

    translator._recover_failed_with_model_stages = fake_recovery

    summary = translator.translate_all([unit])

    assert observed == [0]
    assert summary["unresolved"] == 1
    assert NovelState.load(translator.state_path).validated_spine_indices == []


def test_resume_routes_invalid_completed_output_to_unified_recovery(tmp_path):
    translator = _make_recovery_translator(tmp_path)
    translator.resume = True
    translator.state_path = tmp_path / "novel_state.json"

    seed = _recovery_unit(tmp_path, 0, "seed")
    target = _recovery_unit(tmp_path, 1, "target")
    _write_complete_pair(translator, seed)
    (translator.translated_dir / target.text_path.name).write_text(
        "错误输出一\n错误输出二", encoding="utf-8"
    )
    state = NovelState(
        current_unit_index=2,
        recovery_exemplar_spine_indices=[0],
    )
    translator._record_validation(state, seed, ("kimi", "k3-256k", 0))
    state.save(translator.state_path)
    translator._validate_existing_translation = lambda unit: False
    observed = []

    def fake_recovery(
        failed, all_units, validated, stages, origins, **kwargs
    ):
        observed.append(([unit.spine_index for unit in failed], dict(stages)))
        return {
            "attempts": 0,
            "recovered": 0,
            "remaining": [1],
            "reference_spine_indices": [0],
            "recovered_by_model": {},
        }

    translator._recover_failed_with_model_stages = fake_recovery
    summary = translator.translate_all([seed, target])

    assert observed == [([1], {(1, "kimi", "k3-256k"): 0})]
    assert summary["unresolved"] == 1


def test_changed_persisted_exemplar_invalidates_dependent_stages(tmp_path):
    translator = _make_recovery_translator(tmp_path)
    translator.resume = True
    translator.state_path = tmp_path / "novel_state.json"
    seed = _recovery_unit(tmp_path, 0, "seed")
    target = _recovery_unit(tmp_path, 1, "target")
    ordinary = _recovery_unit(tmp_path, 2, "ordinary")
    _write_complete_pair(translator, seed)
    _write_complete_pair(translator, ordinary)

    state = NovelState(
        current_unit_index=3,
        recovery_exemplar_spine_indices=[0],
        model_recovery_stages={(1, "kimi", "k3-256k"): 2},
    )
    translator._record_validation(state, seed, ("kimi", "k3-256k", 1))
    translator._record_validation(state, ordinary, ("kimi", "k3-256k", 0))
    state.save(translator.state_path)

    seed_output = translator.translated_dir / seed.text_path.name
    seed_output.write_text("变质译文一\n变质译文二", encoding="utf-8")
    translator._validate_existing_translation = (
        lambda unit: unit.spine_index == seed.spine_index
    )
    observed = []

    def fake_recovery(failed, _all, _validated, stages, _origins, **kwargs):
        observed.append(
            ([unit.spine_index for unit in failed], dict(stages), kwargs.get("references"))
        )
        return {
            "attempts": 0,
            "recovered": 0,
            "remaining": [1],
            "reference_spine_indices": [],
            "recovered_by_model": {},
        }

    translator._recover_failed_with_model_stages = fake_recovery
    translator.translate_all([seed, target, ordinary])

    assert observed == [
        ([1], {(1, "kimi", "k3-256k"): 0}, None)
    ]


def test_resume_repairs_existing_excess_lines_before_recovery(
    tmp_path,
    monkeypatch,
):
    translator = _make_recovery_translator(tmp_path)
    translator._embedding_provider = "local"
    translator._embedding_model = "test"
    translator._hallucination_threshold = 0.6
    translator._strip_model_configs = None
    translator._get_llm_client = lambda: object()

    unit = _recovery_unit(tmp_path, 0, "chapter")
    destination = translator.translated_dir / unit.text_path.name
    destination.write_text("译文一上\n译文一下", encoding="utf-8")
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.verify_translation",
        lambda **kwargs: ("译文一上译文一下\n译文二", "complete"),
    )

    assert translator._validate_existing_translation(unit) is True
    assert destination.read_text(encoding="utf-8") == "译文一上译文一下\n译文二"
    assert translator._translation_pair(unit) is not None


def test_exact_line_output_is_not_an_exemplar_without_validation(tmp_path):
    translator = _make_recovery_translator(tmp_path)
    unit = _recovery_unit(tmp_path, 7, "chapter")
    _write_complete_pair(translator, unit)

    assert translator._translation_pair(unit) is not None
    assert translator._select_recovery_exemplars(
        [unit], set(), set(), limit=1
    ) == []


def test_novel_state_persists_unified_stages_provenance_and_examples(tmp_path):
    state_path = tmp_path / "novel_state.json"
    NovelState(
        current_unit_index=8,
        validated_spine_indices=[0, 1],
        recovery_exemplar_spine_indices=[4, 7],
        model_recovery_stages={
            (9, "kimi", "k3-256k"): 2,
            (9, "poe", "deepseek-v4-pro"): 1,
        },
        success_origins={1: ("poe", "deepseek-v4-pro", 2)},
    ).save(state_path)

    restored = NovelState.load(state_path)
    persisted = json.loads(state_path.read_text(encoding="utf-8"))

    assert restored.validated_spine_indices == [0, 1]
    assert restored.recovery_exemplar_spine_indices == [4, 7]
    assert restored.model_recovery_stages == {
        (9, "kimi", "k3-256k"): 2,
        (9, "poe", "deepseek-v4-pro"): 1,
    }
    assert restored.success_origins == {
        1: ("poe", "deepseek-v4-pro", 2),
    }
    assert persisted["recovery_state_version"] == 4
    assert "validation_records" in persisted
    assert "validated_spine_indices" not in persisted
    assert "success_origins" not in persisted


def test_novel_state_migrates_old_attempts_without_old_example_selection(tmp_path):
    state_path = tmp_path / "novel_state.json"
    state_path.write_text(
        json.dumps({
            "current_unit_index": 10,
            "validated_spine_indices": [0],
            "recovery_exemplar_spine_indices": [8, 9],
            "recovery_attempted_states": [
                [4, [0]],
                [4, [0, 1]],
                [4, [0, 2]],
            ],
            "fallback_attempted_states": [
                [4, "poe", "deepseek-v4-pro"],
            ],
            "recovery_state_version": 2,
        }),
        encoding="utf-8",
    )

    restored = NovelState.load(state_path)

    assert restored.recovery_exemplar_spine_indices == []
    assert restored.legacy_primary_recovery_stages == {4: 2}
    assert restored.model_recovery_stages == {
        (4, "poe", "deepseek-v4-pro"): 2,
    }


def test_translate_all_persists_migrated_stage_without_self_clearing(tmp_path):
    translator = _make_recovery_translator(tmp_path)
    translator.resume = True
    translator.state_path = tmp_path / "novel_state.json"
    seed = _recovery_unit(tmp_path, 0, "seed")
    target = _recovery_unit(tmp_path, 1, "target")
    _write_complete_pair(translator, seed)
    (translator.translated_dir / target.text_path.name).write_text(
        "拒绝一\n拒绝二", encoding="utf-8"
    )
    translator.state_path.write_text(
        json.dumps({
            "current_unit_index": 2,
            "validated_spine_indices": [0],
            "recovery_attempted_states": [[1, [0, 2]]],
            "recovery_state_version": 2,
        }),
        encoding="utf-8",
    )
    translator._validate_existing_translation = lambda unit: unit.spine_index == 0

    def fake_recovery(
        failed, all_units, validated, stages, origins,
        references=None, progress_callback=None, **kwargs,
    ):
        assert stages == {(1, "kimi", "k3-256k"): 2}
        stages[(1, "poe", "deepseek-v4-pro")] = 0
        origins[1] = ("poe", "deepseek-v4-pro", 0)
        validated.add(1)
        progress_callback([0], stages, origins, validated)
        return {
            "attempts": 1,
            "recovered": 1,
            "remaining": [],
            "reference_spine_indices": [0],
            "recovered_by_model": {"poe/deepseek-v4-pro": 1},
        }

    translator._recover_failed_with_model_stages = fake_recovery
    summary = translator.translate_all([seed, target])
    restored = NovelState.load(translator.state_path)

    assert summary["unresolved"] == 0
    assert restored.validated_spine_indices == [0, 1]
    assert restored.model_recovery_stages == {
        (1, "kimi", "k3-256k"): 2,
        (1, "poe", "deepseek-v4-pro"): 0,
    }
    assert restored.success_origins[1] == ("poe", "deepseek-v4-pro", 0)


def test_v3_examples_are_bound_to_hashes_without_replaying_kimi(tmp_path):
    translator = _make_recovery_translator(tmp_path)
    translator.resume = True
    translator.state_path = tmp_path / "novel_state.json"
    seed_a = _recovery_unit(tmp_path, 0, "seed-a")
    seed_b = _recovery_unit(tmp_path, 1, "seed-b")
    target = _recovery_unit(tmp_path, 2, "target")
    for seed in (seed_a, seed_b):
        _write_complete_pair(translator, seed)
    (translator.translated_dir / target.text_path.name).write_text(
        "拒绝一\n拒绝二",
        encoding="utf-8",
    )
    translator.state_path.write_text(
        json.dumps({
            "current_unit_index": 3,
            "validated_spine_indices": [0, 1],
            "success_origins": [
                [0, "poe", "deepseek-v4-pro", 2],
                [1, "kimi", "k3-256k", 1],
            ],
            "recovery_exemplar_spine_indices": [0, 1],
            "model_recovery_stages": [
                [2, "kimi", "k3-256k", 2],
            ],
            "recovery_state_version": 3,
        }),
        encoding="utf-8",
    )
    translator._validate_existing_translation = (
        lambda unit: unit.spine_index in {0, 1}
    )
    calls = []

    def fake_translate(unit, *, model_config=None, exemplar=None, **kwargs):
        calls.append((model_config["provider"], len(exemplar or [])))
        _write_complete_pair(translator, unit)
        return False

    translator._translate_chapter = fake_translate

    summary = translator.translate_all([seed_a, seed_b, target])
    restored = NovelState.load(translator.state_path)

    assert calls == [("poe", 0)]
    assert summary["unresolved"] == 0
    assert restored.recovery_exemplar_spine_indices == [0, 1]
    assert restored.model_recovery_stages[(2, "kimi", "k3-256k")] == 2
    assert all(
        record["source_sha256"] and record["translation_sha256"]
        for record in restored.validation_records.values()
    )


def test_retranslation_invalidates_unified_recovery_state(tmp_path):
    translator = object.__new__(NovelTranslator)
    translator.state_path = tmp_path / "novel_state.json"
    translator.translated_dir = tmp_path / "translated_novel"
    translator.translated_dir.mkdir()
    NovelState(
        validated_spine_indices=[3, 4],
        recovery_exemplar_spine_indices=[3, 4],
        model_recovery_stages={
            (3, "kimi", "k3-256k"): 2,
            (3, "poe", "deepseek-v4-pro"): 1,
            (5, "kimi", "k3-256k"): 2,
        },
        success_origins={
            3: ("poe", "deepseek-v4-pro", 1),
            4: ("kimi", "k3-256k", 0),
        },
    ).save(translator.state_path)

    translator.invalidate_translation_validation(3)
    invalidated = NovelState.load(translator.state_path)
    assert invalidated.validated_spine_indices == [4]
    assert invalidated.recovery_exemplar_spine_indices == [4]
    assert invalidated.model_recovery_stages == {}
    assert invalidated.success_origins == {
        4: ("kimi", "k3-256k", 0),
    }

    unit = _recovery_unit(tmp_path, 3, "replacement")
    _write_complete_pair(translator, unit)
    translator._get_body_model_configs = lambda: [
        {"provider": "kimi", "model": "k3-256k"}
    ]
    translator.mark_translation_validated(unit)
    assert NovelState.load(translator.state_path).validated_spine_indices == [3, 4]
