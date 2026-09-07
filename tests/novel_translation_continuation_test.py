from types import SimpleNamespace

import pytest

from pdf2epub.html_translation.novel_translator import NovelState, NovelTranslator
from pdf2epub.html_translation.novel_verifier import verify_translation
from pdf2epub.html_translation.embedding_utils import repair_split_lines_embedding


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

    def fake_stream(*, messages, system_text, max_output_tokens, operation_name):
        requests.append(messages.copy())
        return next(model_outputs)

    translator._stream_with_token_cutoff = fake_stream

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

    def reject_chunked_fallback(**kwargs):
        raise AssertionError("a progressing continuation must not enter chunked fallback")

    monkeypatch.setattr(
        "pdf2epub.html_translation.chunked_translator.translate_remaining",
        reject_chunked_fallback,
    )

    translated, exhausted = translator._run_translation(
        SimpleNamespace(file_name="chapter.txt"),
        "原文一\n原文二\n原文三\n原文四",
        "",
    )

    assert translated == "译文一\n译文二\n译文三\n译文四"
    assert exhausted is False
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

    def fake_stream(*, messages, system_text, max_output_tokens, operation_name):
        requests.append([message.copy() for message in messages])
        return "目标译文一\n目标译文二"

    translator._stream_with_token_cutoff = fake_stream
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.verify_translation",
        lambda **kwargs: (kwargs["translated_text"], "complete"),
    )

    translated, exhausted = translator._run_translation(
        SimpleNamespace(file_name="target.txt"),
        "目标原文一\n目标原文二",
        "",
        exemplar=("示例原文一\n示例原文二", "示例译文一\n示例译文二"),
        max_attempts=1,
    )

    assert translated == "目标译文一\n目标译文二"
    assert exhausted is False
    assert [message["role"] for message in requests[0]] == [
        "user",
        "assistant",
        "user",
    ]
    assert requests[0][0]["content"] == "请翻译：\n示例原文一\n示例原文二"
    assert requests[0][1]["content"] == "示例译文一\n示例译文二"
    assert requests[0][2]["content"] == "请翻译：\n目标原文一\n目标原文二"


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
    translator._stream_with_token_cutoff = lambda **kwargs: (
        requests.append([message.copy() for message in kwargs["messages"]])
        or "目标译文"
    )
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.verify_translation",
        lambda **kwargs: (kwargs["translated_text"], "complete"),
    )

    translated, exhausted = translator._run_translation(
        SimpleNamespace(file_name="target.txt"),
        "目标原文",
        "",
        exemplar=[
            ("示例甲原文", "示例甲译文"),
            ("示例乙原文", "示例乙译文"),
        ],
        max_attempts=1,
    )

    assert translated == "目标译文"
    assert exhausted is False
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

    def fake_stream(*, messages, system_text, max_output_tokens, operation_name):
        requests.append([message.copy() for message in messages])
        return next(model_outputs)

    translator._stream_with_token_cutoff = fake_stream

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

    translated, exhausted = translator._run_translation(
        SimpleNamespace(file_name="chapter.txt"),
        "原文一\n原文二\n原文三\n原文四",
        "",
    )

    assert translated == "译文一\n译文二\n译文三\n译文四"
    assert exhausted is False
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

    def fake_stream(*, messages, system_text, max_output_tokens, operation_name):
        nonlocal calls
        calls += 1
        requests.append([message.copy() for message in messages])
        if calls == 1:
            return "译文一\n译文二"
        if calls == 2:
            raise _HTTP400Error("request rejected")
        return "译文三\n译文四"

    translator._stream_with_token_cutoff = fake_stream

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

    translated, exhausted = translator._run_translation(
        SimpleNamespace(file_name="chapter.txt"),
        "原文一\n原文二\n原文三\n原文四",
        "",
    )

    assert translated == "译文一\n译文二\n译文三\n译文四"
    assert exhausted is False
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

    def fake_stream(*, messages, system_text, max_output_tokens, operation_name):
        nonlocal calls
        calls += 1
        if calls == 1:
            return "译文一\n译文二"
        raise _HTTP400Error("request rejected")

    translator._stream_with_token_cutoff = fake_stream
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.verify_translation",
        lambda **kwargs: (kwargs["translated_text"], "continue"),
    )

    translated, exhausted = translator._run_translation(
        SimpleNamespace(file_name="chapter.txt"),
        "原文一\n原文二\n原文三\n原文四",
        "",
    )

    assert translated == "译文一\n译文二"
    assert exhausted is True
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
    translator._stream_with_token_cutoff = lambda **kwargs: (
        requests.append(kwargs["messages"])
        or "不完整译文"
    )
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.verify_translation",
        lambda **kwargs: (kwargs["translated_text"], "retry"),
    )

    translated, exhausted = translator._run_translation(
        SimpleNamespace(file_name="chapter.txt"),
        "原文一\n原文二",
        "",
    )

    assert translated == "不完整译文"
    assert exhausted is True
    assert len(requests) == 1


def test_failed_fresh_translation_is_saved_without_extracting_glossary(tmp_path):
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
    translator._run_translation = lambda *args, **kwargs: ("译文一", True)

    failed = translator._translate_chapter(unit)

    assert failed is True
    assert (translator.translated_dir / source_path.name).read_text(
        encoding="utf-8"
    ) == "译文一"
    assert extracted == []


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


def test_embedding_repair_merges_target_side_line_split_without_deleting_text():
    vectors = {
        "原文一": [1.0, 0.0],
        "原文二": [0.0, 1.0],
        "译文一上": [0.8, 0.2],
        "译文一下": [0.8, 0.2],
        "译文一上 译文一下": [1.0, 0.0],
        "译文二": [0.0, 1.0],
        "译文一下 译文二": [0.2, 0.8],
        "译文一上 译文一下 译文二": [0.7, 0.7],
    }

    class FakeEmbeddingClient:
        def embed_texts(self, texts, **kwargs):
            return [vectors[text] for text in texts]

    repaired = repair_split_lines_embedding(
        ["原文一", "原文二"],
        ["译文一上", "译文一下", "译文二"],
        FakeEmbeddingClient(),
        embedding_provider="local",
        embedding_model="test",
        confidence_threshold=0.6,
    )

    assert repaired == ["译文一上译文一下", "译文二"]
    assert "".join(repaired) == "译文一上译文一下译文二"


def test_embedding_repair_falls_back_when_provider_is_unavailable():
    class FailingEmbeddingClient:
        def embed_texts(self, texts, **kwargs):
            raise RuntimeError("embedding provider unavailable")

    repaired = repair_split_lines_embedding(
        ["原文一", "原文二"],
        ["译文一上", "译文一下", "译文二"],
        FailingEmbeddingClient(),
        embedding_provider="local",
        embedding_model="test",
        confidence_threshold=0.6,
    )

    assert repaired is None


def test_verifier_repairs_small_excess_line_count_before_retry(monkeypatch):
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier._check_preamble",
        lambda *args, **kwargs: "translation",
    )
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier._check_alignment",
        lambda *args, **kwargs: "A",
    )
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.repair_split_lines_embedding",
        lambda *args, **kwargs: ["合并译文一", "译文二"],
    )

    fixed, action = verify_translation(
        source_text="原文一\n原文二",
        translated_text="拆分译文一\n拆分译文二\n译文二",
        llm_client=object(),
        model_configs=[],
        embedding_provider="local",
    )

    assert fixed == "合并译文一\n译文二"
    assert action == "complete"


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

    def fake_stream(*, messages, system_text, max_output_tokens, operation_name):
        requests.append(messages.copy())
        return "译文四"

    translator._stream_with_token_cutoff = fake_stream
    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.verify_translation",
        lambda **kwargs: (kwargs["translated_text"], "complete"),
    )

    translated, exhausted = translator._run_translation(
        SimpleNamespace(file_name="chapter.txt"),
        "原文一\n原文二\n原文三\n原文四",
        "",
        existing_translation="译文一\n译文二\n译文三",
    )

    assert translated == "译文一\n译文二\n译文三\n译文四"
    assert exhausted is False
    assert [message["role"] for message in requests[0]] == [
        "user",
        "assistant",
        "user",
    ]
    assert requests[0][0]["content"] == "请翻译：\n原文一\n原文二\n原文三\n原文四"
    assert requests[0][1]["content"] == "译文一\n译文二\n译文三"


def test_resume_reopens_completed_unit_when_translation_is_short(tmp_path):
    translator = object.__new__(NovelTranslator)
    translator.resume = True
    translator.state_path = tmp_path / "novel_state.json"
    translator.translated_dir = tmp_path / "translated_novel"
    translator.translated_dir.mkdir()
    translator.glossary_manager = None

    source_path = tmp_path / "034_chapter.txt"
    source_path.write_text("原文一\n原文二", encoding="utf-8")
    destination = translator.translated_dir / source_path.name
    destination.write_text("译文一", encoding="utf-8")
    NovelState(current_unit_index=1, completed_units=[0]).save(translator.state_path)
    unit = SimpleNamespace(
        spine_index=0,
        has_content=True,
        text_path=source_path,
        file_name="chapter",
    )
    pending_unit = SimpleNamespace(
        spine_index=1,
        has_content=False,
        text_path=None,
        file_name="pending",
    )

    calls = []

    def fake_translate_chapter(target, existing_translation=None):
        calls.append(existing_translation)
        destination.write_text("译文一\n译文二", encoding="utf-8")
        return False

    translator._translate_chapter = fake_translate_chapter
    translator._validate_existing_translation = lambda target: False

    summary = translator.translate_all([unit, pending_unit])

    assert calls == ["译文一"]
    assert destination.read_text(encoding="utf-8") == "译文一\n译文二"
    assert summary["translated"] == 1


def test_greedy_retry_changes_exemplars_only_after_failure(tmp_path):
    translator = object.__new__(NovelTranslator)
    translator.translated_dir = tmp_path / "translated_novel"
    translator.translated_dir.mkdir()
    translator.glossary_manager = None

    def unit(index, name, source_suffix="一\n二"):
        source = tmp_path / f"{index:03d}_{name}.txt"
        source.write_text(
            "\n".join(f"{name}原文{part}" for part in source_suffix.splitlines()),
            encoding="utf-8",
        )
        return SimpleNamespace(
            spine_index=index,
            file_name=name,
            text_path=source,
            has_content=True,
        )

    seed = unit(0, "seed", "一\n二\n三")
    backup = unit(1, "backup")
    early_failure = unit(2, "early")
    bridge = unit(3, "bridge")
    later_failure = unit(4, "later")
    (translator.translated_dir / seed.text_path.name).write_text(
        "seed译文一\nseed译文二\nseed译文三",
        encoding="utf-8",
    )
    (translator.translated_dir / backup.text_path.name).write_text(
        "backup译文一\nbackup译文二",
        encoding="utf-8",
    )

    calls = []

    def fake_translate_chapter(
        target,
        existing_translation=None,
        exemplar=None,
        max_attempts=1,
        extract_glossary=True,
    ):
        reference_names = tuple(
            reference_source.split("原文", 1)[0]
            for reference_source, _ in exemplar
        )
        calls.append((target.file_name, reference_names, max_attempts))
        assert extract_glossary is False

        succeeds = {
            ("early", ("seed", "backup")),
            ("bridge", ("seed", "backup")),
            ("later", ("seed", "bridge")),
        }
        if (target.file_name, reference_names) not in succeeds:
            return True

        (translator.translated_dir / target.text_path.name).write_text(
            f"{target.file_name}译文一\n{target.file_name}译文二",
            encoding="utf-8",
        )
        return False

    translator._translate_chapter = fake_translate_chapter

    persisted = []
    result = translator._retry_failed_greedily(
        [early_failure, bridge, later_failure],
        [seed, backup, early_failure, bridge, later_failure],
        {seed.spine_index, backup.spine_index},
        progress_callback=lambda references, attempted, validated: persisted.append(
            (tuple(references), set(attempted), set(validated))
        ),
    )

    assert calls == [
        ("early", ("seed",), 1),
        ("early", ("seed", "backup"), 1),
        ("bridge", ("seed", "backup"), 1),
        ("later", ("seed", "backup"), 1),
        ("later", ("seed", "bridge"), 1),
    ]
    assert result["attempts"] == 5
    assert result["recovered"] == 3
    assert result["remaining"] == []
    assert result["reference_spine_indices"] == [0, 3]
    assert persisted[-1][0] == (0, 3)
    assert (4, (0, 3)) in persisted[-1][1]
    assert persisted[-1][2] == {0, 1, 2, 3, 4}


def test_greedy_retry_does_not_mark_provider_error_as_exemplar_failure(tmp_path):
    translator = object.__new__(NovelTranslator)
    translator.translated_dir = tmp_path / "translated_novel"
    translator.translated_dir.mkdir()
    translator.glossary_manager = None

    seed_source = tmp_path / "000_seed.txt"
    seed_source.write_text("原文一\n原文二", encoding="utf-8")
    seed = SimpleNamespace(
        spine_index=0,
        file_name="seed",
        text_path=seed_source,
        has_content=True,
    )
    (translator.translated_dir / seed_source.name).write_text(
        "译文一\n译文二", encoding="utf-8"
    )

    target_source = tmp_path / "001_target.txt"
    target_source.write_text("目标一\n目标二", encoding="utf-8")
    target = SimpleNamespace(
        spine_index=1,
        file_name="target",
        text_path=target_source,
        has_content=True,
    )
    translator._translate_chapter = lambda *args, **kwargs: (_ for _ in ()).throw(
        RuntimeError("provider unavailable")
    )
    persisted = []

    with pytest.raises(RuntimeError, match="provider unavailable"):
        translator._retry_failed_greedily(
            [target],
            [seed, target],
            {seed.spine_index},
            progress_callback=lambda references, attempted, validated: persisted.append(
                (tuple(references), set(attempted), set(validated))
            ),
        )

    assert persisted == [((0,), set(), {0})]


def test_greedy_retry_does_not_persist_validation_before_glossary(tmp_path):
    translator = object.__new__(NovelTranslator)
    translator.translated_dir = tmp_path / "translated_novel"
    translator.translated_dir.mkdir()
    translator.glossary_manager = None

    seed_source = tmp_path / "000_seed.txt"
    seed_source.write_text("原文一\n原文二", encoding="utf-8")
    seed = SimpleNamespace(
        spine_index=0,
        file_name="seed",
        text_path=seed_source,
        has_content=True,
    )
    (translator.translated_dir / seed_source.name).write_text(
        "译文一\n译文二", encoding="utf-8"
    )

    target_source = tmp_path / "001_target.txt"
    target_source.write_text("目标一\n目标二", encoding="utf-8")
    target = SimpleNamespace(
        spine_index=1,
        file_name="target",
        text_path=target_source,
        has_content=True,
    )

    def translate_target(*args, **kwargs):
        (translator.translated_dir / target_source.name).write_text(
            "目标译文一\n目标译文二", encoding="utf-8"
        )
        return False

    translator._translate_chapter = translate_target
    translator._refresh_translation_glossary = lambda unit: (_ for _ in ()).throw(
        RuntimeError("glossary unavailable")
    )
    state_path = tmp_path / "novel_state.json"

    def persist(references, attempted, validated):
        NovelState(validated_spine_indices=sorted(validated)).save(state_path)

    with pytest.raises(RuntimeError, match="glossary unavailable"):
        translator._retry_failed_greedily(
            [target],
            [seed, target],
            {seed.spine_index},
            progress_callback=persist,
        )

    assert NovelState.load(state_path).validated_spine_indices == [0]


def test_translate_all_keeps_new_chapters_zero_shot_and_recovers_failures(tmp_path):
    translator = object.__new__(NovelTranslator)
    translator.resume = False
    translator.state_path = tmp_path / "novel_state.json"
    translator.translated_dir = tmp_path / "translated_novel"
    translator.translated_dir.mkdir()
    translator.glossary_manager = None

    units = []
    for index in range(6):
        source = tmp_path / f"{index:03d}_chapter.txt"
        source.write_text(f"原文{index}一\n原文{index}二", encoding="utf-8")
        units.append(SimpleNamespace(
            spine_index=index,
            file_name=f"chapter-{index}",
            text_path=source,
            has_content=True,
        ))

    calls = []

    def fake_translate_chapter(
        target,
        existing_translation=None,
        exemplar=None,
        max_attempts=1,
        extract_glossary=True,
    ):
        reference_source = exemplar[-1][0] if exemplar else None
        calls.append((target.spine_index, reference_source, max_attempts))
        destination = translator.translated_dir / target.text_path.name
        if target.spine_index < 3 and exemplar is None:
            destination.write_text("未完成", encoding="utf-8")
            return True

        destination.write_text(
            f"译文{target.spine_index}一\n译文{target.spine_index}二",
            encoding="utf-8",
        )
        return False

    translator._translate_chapter = fake_translate_chapter
    greedy_calls = []

    def fake_greedy_retry(
        failed,
        all_units,
        validated_spines,
        seed=None,
        attempted_pairs=None,
        progress_callback=None,
    ):
        greedy_calls.append((
            [unit.spine_index for unit in failed],
            [unit.spine_index for unit, _ in seed] if seed else [],
        ))
        for target in failed:
            (translator.translated_dir / target.text_path.name).write_text(
                f"译文{target.spine_index}一\n译文{target.spine_index}二",
                encoding="utf-8",
            )
            validated_spines.add(target.spine_index)
        return {
            "attempts": len(failed),
            "recovered": len(failed),
            "remaining": [],
            "reference_spine_indices": [0],
        }

    translator._retry_failed_greedily = fake_greedy_retry

    summary = translator.translate_all(units)

    assert greedy_calls == [
        ([0], []),
        ([1], [0]),
        ([2], [0]),
    ]
    assert calls == [
        (0, None, 1),
        (1, None, 1),
        (2, None, 1),
        (3, None, 1),
        (4, None, 1),
        (5, None, 1),
    ]
    assert summary["hallucinated"] == 3
    assert summary["greedy_attempts"] == 3
    assert summary["greedy_recovered"] == 3
    assert summary["unresolved"] == 0


def test_resume_after_completed_first_pass_returns_directly_to_greedy(tmp_path):
    translator = object.__new__(NovelTranslator)
    translator.resume = True
    translator.state_path = tmp_path / "novel_state.json"
    translator.translated_dir = tmp_path / "translated_novel"
    translator.translated_dir.mkdir()
    translator.glossary_manager = None

    units = []
    for index in range(3):
        source = tmp_path / f"{index:03d}_chapter.txt"
        source.write_text(f"原文{index}一\n原文{index}二", encoding="utf-8")
        units.append(SimpleNamespace(
            spine_index=index,
            file_name=f"chapter-{index}",
            text_path=source,
            has_content=True,
        ))

    (translator.translated_dir / units[0].text_path.name).write_text(
        "译文零一\n译文零二",
        encoding="utf-8",
    )
    (translator.translated_dir / units[1].text_path.name).write_text(
        "未完成",
        encoding="utf-8",
    )
    NovelState(
        current_unit_index=3,
        completed_units=[0, 1, 2],
        validated_spine_indices=[0],
        recovery_exemplar_spine_indices=[0],
        recovery_attempted_states=[(1, (0,))],
    ).save(translator.state_path)

    translator._translate_chapter = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("a completed first pass must not restart ordinary retries")
    )
    translator._validate_existing_translation = lambda unit: False
    greedy_calls = []

    def fake_greedy_retry(
        failed,
        all_units,
        validated_spines,
        seed=None,
        attempted_pairs=None,
        progress_callback=None,
    ):
        greedy_calls.append({
            "failed": [unit.spine_index for unit in failed],
            "seed": [unit.spine_index for unit, _ in seed],
            "attempted": set(attempted_pairs),
        })
        return {
            "attempts": 2,
            "recovered": 1,
            "remaining": [2],
            "reference_spine_indices": [0],
        }

    translator._retry_failed_greedily = fake_greedy_retry

    summary = translator.translate_all(units)

    assert greedy_calls == [{
        "failed": [1, 2],
        "seed": [0],
        "attempted": {(1, (0,))},
    }]
    assert summary["translated"] == 0
    assert summary["skipped"] == 3
    assert summary["greedy_attempts"] == 2
    assert summary["greedy_recovered"] == 1
    assert summary["unresolved"] == 1


def test_resume_skips_validated_output_even_before_completed_cursor(tmp_path):
    translator = object.__new__(NovelTranslator)
    translator.resume = True
    translator.state_path = tmp_path / "novel_state.json"
    translator.translated_dir = tmp_path / "translated_novel"
    translator.translated_dir.mkdir()
    translator.glossary_manager = None

    source = tmp_path / "000_chapter.txt"
    source.write_text("原文一\n原文二", encoding="utf-8")
    translated = translator.translated_dir / source.name
    translated.write_text("译文一\n译文二", encoding="utf-8")
    recovered = SimpleNamespace(
        spine_index=0,
        file_name="chapter",
        text_path=source,
        has_content=True,
    )
    trailing = SimpleNamespace(
        spine_index=1,
        file_name="trailing",
        text_path=None,
        has_content=False,
    )
    NovelState(validated_spine_indices=[0]).save(translator.state_path)

    translator._validate_existing_translation = lambda unit: (_ for _ in ()).throw(
        AssertionError("persisted validation must bypass revalidation")
    )
    translator._translate_chapter = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("persisted validation must bypass zero-shot translation")
    )

    summary = translator.translate_all([recovered, trailing])

    assert summary["translated"] == 0
    assert summary["skipped"] == 2
    restored = NovelState.load(translator.state_path)
    assert restored.current_unit_index == 2
    assert restored.completed_units == [0, 1]


def test_resume_repairs_existing_excess_lines_before_greedy_retry(
    tmp_path,
    monkeypatch,
):
    translator = object.__new__(NovelTranslator)
    translator.translated_dir = tmp_path / "translated_novel"
    translator.translated_dir.mkdir()
    translator._embedding_provider = "local"
    translator._embedding_model = "test"
    translator._hallucination_threshold = 0.6
    translator._strip_model_configs = None
    translator._get_model_configs = lambda: []
    translator._get_llm_client = lambda: object()

    source_path = tmp_path / "chapter.txt"
    source_path.write_text("原文一\n原文二", encoding="utf-8")
    destination = translator.translated_dir / source_path.name
    destination.write_text("译文一上\n译文一下\n译文二", encoding="utf-8")
    unit = SimpleNamespace(
        spine_index=0,
        has_content=True,
        text_path=source_path,
        file_name="chapter",
    )

    monkeypatch.setattr(
        "pdf2epub.html_translation.novel_verifier.verify_translation",
        lambda **kwargs: ("译文一上译文一下\n译文二", "complete"),
    )

    assert translator._validate_existing_translation(unit) is True
    assert destination.read_text(encoding="utf-8") == "译文一上译文一下\n译文二"
    assert translator._translation_pair(unit) is not None


def test_resume_routes_exact_line_failed_output_back_to_recovery(tmp_path):
    translator = object.__new__(NovelTranslator)
    translator.resume = True
    translator.state_path = tmp_path / "novel_state.json"
    translator.translated_dir = tmp_path / "translated_novel"
    translator.translated_dir.mkdir()
    translator.glossary_manager = None

    units = []
    for index in range(3):
        source = tmp_path / f"{index:03d}_chapter.txt"
        source.write_text(f"原文{index}一\n原文{index}二", encoding="utf-8")
        units.append(SimpleNamespace(
            spine_index=index,
            file_name=f"chapter-{index}",
            text_path=source,
            has_content=index < 2,
        ))

    for index in range(2):
        (translator.translated_dir / units[index].text_path.name).write_text(
            f"译文{index}一\n译文{index}二",
            encoding="utf-8",
        )
    NovelState(
        current_unit_index=2,
        completed_units=[0, 1],
        validated_spine_indices=[0],
    ).save(translator.state_path)

    translator._validate_existing_translation = lambda unit: False
    translator._translate_chapter = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("an invalid completed output must use recovery")
    )
    recovery_calls = []

    def fake_greedy_retry(
        failed,
        all_units,
        validated_spines,
        seed=None,
        attempted_pairs=None,
        progress_callback=None,
    ):
        recovery_calls.append((
            [unit.spine_index for unit in failed],
            set(validated_spines),
        ))
        return {
            "attempts": 1,
            "recovered": 0,
            "remaining": [1],
            "reference_spine_indices": [0],
        }

    translator._retry_failed_greedily = fake_greedy_retry

    summary = translator.translate_all(units)

    assert recovery_calls == [([1], {0})]
    assert summary["unresolved"] == 1
    restored = NovelState.load(translator.state_path)
    assert restored.validated_spine_indices == [0]


def test_exact_line_output_is_not_an_exemplar_without_validation(tmp_path):
    translator = object.__new__(NovelTranslator)
    translator.translated_dir = tmp_path / "translated_novel"
    translator.translated_dir.mkdir()

    source = tmp_path / "chapter.txt"
    source.write_text("原文一\n原文二", encoding="utf-8")
    unit = SimpleNamespace(
        spine_index=7,
        file_name="chapter",
        text_path=source,
        has_content=True,
    )
    (translator.translated_dir / source.name).write_text(
        "错误输出一\n错误输出二", encoding="utf-8"
    )

    assert translator._translation_pair(unit) is not None
    assert translator._select_longest_exemplars(
        [unit], set(), set(), limit=1
    ) == []


def test_novel_state_persists_recovery_exemplars_and_attempted_sets(tmp_path):
    state_path = tmp_path / "novel_state.json"
    NovelState(
        current_unit_index=8,
        completed_units=[0, 1],
        validated_spine_indices=[0, 1],
        recovery_exemplar_spine_indices=[4, 7],
        recovery_attempted_states=[(9, (4, 7))],
    ).save(state_path)

    restored = NovelState.load(state_path)

    assert restored.validated_spine_indices == [0, 1]
    assert restored.recovery_exemplar_spine_indices == [4, 7]
    assert restored.recovery_attempted_states == [(9, (4, 7))]
    assert restored.validation_tracking_enabled is True


def test_novel_state_recognizes_legacy_files_without_validation_tracking(tmp_path):
    state_path = tmp_path / "novel_state.json"
    state_path.write_text(
        '{"current_unit_index": 3, "completed_units": [0, 1, 2]}',
        encoding="utf-8",
    )

    restored = NovelState.load(state_path)

    assert restored.validation_tracking_enabled is False
    assert restored.validated_spine_indices == []


def test_retranslation_invalidates_and_revalidates_persisted_state(tmp_path):
    translator = object.__new__(NovelTranslator)
    translator.state_path = tmp_path / "novel_state.json"
    NovelState(
        validated_spine_indices=[3, 4],
        recovery_exemplar_spine_indices=[3, 4],
        recovery_attempted_states=[(3, (4,)), (5, (3, 4))],
    ).save(translator.state_path)

    translator.invalidate_translation_validation(3)
    invalidated = NovelState.load(translator.state_path)
    assert invalidated.validated_spine_indices == [4]
    assert invalidated.recovery_exemplar_spine_indices == [4]
    assert invalidated.recovery_attempted_states == []

    translator.mark_translation_validated(3)
    revalidated = NovelState.load(translator.state_path)
    assert revalidated.validated_spine_indices == [3, 4]


def test_retranslation_does_not_finish_legacy_state_migration_early(tmp_path):
    translator = object.__new__(NovelTranslator)
    translator.resume = True
    translator.state_path = tmp_path / "novel_state.json"
    translator.translated_dir = tmp_path / "translated_novel"
    translator.translated_dir.mkdir()
    translator.glossary_manager = None
    translator.state_path.write_text(
        '{"current_unit_index": 2, "completed_units": [0, 1]}',
        encoding="utf-8",
    )

    units = []
    for index in range(2):
        source = tmp_path / f"{index:03d}_chapter.txt"
        source.write_text(f"原文{index}一\n原文{index}二", encoding="utf-8")
        (translator.translated_dir / source.name).write_text(
            f"译文{index}一\n译文{index}二", encoding="utf-8"
        )
        units.append(SimpleNamespace(
            spine_index=index,
            file_name=f"chapter-{index}",
            text_path=source,
            has_content=True,
        ))

    translator.invalidate_translation_validation(1)
    translator.mark_translation_validated(1)
    assert NovelState.load(
        translator.state_path
    ).validation_tracking_enabled is False

    translator._validate_existing_translation = lambda unit: True
    glossary_refreshes = []
    translator._refresh_translation_glossary = (
        lambda unit: glossary_refreshes.append(unit.spine_index)
    )
    translator._translate_chapter = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("legacy completed output must not be translated again")
    )

    summary = translator.translate_all(units)

    assert glossary_refreshes == []
    assert summary["unresolved"] == 0
    migrated = NovelState.load(translator.state_path)
    assert migrated.validation_tracking_enabled is True
    assert migrated.validated_spine_indices == [0, 1]
