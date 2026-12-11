"""Regression coverage for the HTML repair workspace's lossy fallback incident.

The removed fallback flattened mixed HTML, then duplicated numbers from a source
skeleton. Actual repair remains agent-owned; extraction/continuation helpers
must retain the inline information the agent needs to repair it.
"""

import pytest

from pdf2epub.core.whole.workspace_utils import WORKSPACE_UTILS_CODE


@pytest.fixture
def utilities():
    namespace = {}
    exec(WORKSPACE_UTILS_CODE, namespace)
    return namespace


def test_workspace_retires_the_observed_lossy_reconstruction(utilities):
    # This is the exact runtime entry point that reproduced the book corruption.
    # No current caller remains after its HTML prompt is updated.
    assert "repair_tags_from_source" not in utilities


@pytest.mark.parametrize(
    "translated",
    [
        '正文25单位。引文<sup><a>25</a></sup>继续正文。',
        '先读<a>资料</a>，再读<em>重要论点</em><sup><a>2</a></sup>。',
        '<a/>图像<img/>与换行<br/>后保留<strong>加粗</strong>。',
    ],
)
def test_extraction_preserves_mixed_inline_information(tmp_path, utilities, translated):
    raw = tmp_path / "raw.txt"
    raw.write_text(f"<div>{translated}</div>\n", encoding="utf-8")
    assert utilities["extract_divs"](raw) == [translated]


def test_structural_mismatch_stays_visible_without_destroying_footnotes(utilities):
    source = 'Count 25. <em>Quotation</em><sup><a>25</a></sup> More text.'
    translated = '正文25单位。引文<sup><a>25</a></sup>继续正文。'
    mismatches = utilities["check_tags"]([source], [translated])
    assert [index for index, _, _ in mismatches] == [0]
    assert translated.count("25") == 2
    assert translated.endswith('<sup><a>25</a></sup>继续正文。')


def test_continuation_merge_keeps_reference_positions(tmp_path, utilities):
    first = '正文25单位。引文<sup><a>25</a></sup>后续正文。'
    overlap = '链接<a>资料</a>与<em>强调</em>。'
    last = '另一引文<sup><a>26</a></sup>末段。'
    (tmp_path / "raw_output.txt").write_text(f"<div>{first}</div><div>{overlap}</div>")
    (tmp_path / "continuation_001.txt").write_text(f"<div>{overlap}</div><div>{last}</div>")
    assert utilities["merge_originals"](tmp_path) == [first, overlap, last]


@pytest.mark.parametrize(
    ('limits', 'expected'),
    [({}, 64000), ({'_default': 12000}, 12000),
     ({'translation-model': 24000, '_default': 12000}, 24000)],
)
def test_html_repair_uses_pipeline_output_budget(tmp_path, monkeypatch, limits, expected):
    from pdf2epub.html_translation.translator import HTMLTranslateProcessor

    monkeypatch.chdir(tmp_path)
    config = {
        'credentials': {'providers': {'anthropic': {
            'type': 'anthropic', 'api_key': 'test-only',
        }}},
        'translation': {'models': [{'provider': 'anthropic', 'model': 'translation-model'}]},
        'html_translation': {'agent_model': 'translation-model'},
        'model_output_limits': limits,
    }
    processor = HTMLTranslateProcessor(config=config, book_title='repair-budget')
    model = processor._get_agent_model()
    assert model.settings['max_tokens'] == expected
    assert processor._get_agent_model() is model
