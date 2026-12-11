import json
from types import SimpleNamespace

import pytest

from pdf2epub.html_translation.novel_alignment import apply_alignment_repair
from pdf2epub.html_translation.novel_translator import NovelTranslator


@pytest.fixture(autouse=True)
def semantic_tail_verdict(monkeypatch):
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier._check_preamble',
                        lambda *args, **kwargs: 'translation')


def test_stalled_continuation_repairs_internal_merged_paragraphs(monkeypatch, tmp_path):
    translator = NovelTranslator(
        {'translation': {'models': [{'provider': 'anthropic', 'model': 'k3-256k'}]}},
        'alignment-test',
        output_dir=tmp_path,
    )
    translator._get_llm_client = lambda: object()
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        operation = kwargs['operation_name']
        if 'repair line alignment' in operation:
            return json.dumps({'breaks': [
                {'line': 1, 'before': '乙'}, {'line': 3, 'before': '戊'}],
                'remove_lines': [], 'source_end_line': 5})
        if operation.startswith('Novel translate'):
            return '甲乙\n丙\n丁戊\n请输入原文'
        return '丙\n丁戊'

    translator._generate_with_model_config = generate

    def verify(**kwargs):
        text = kwargs['translated_text']
        if text == '甲\n乙\n丙\n丁\n戊':
            return text, 'complete'
        return '甲乙', 'continue'

    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier.verify_translation', verify)
    result = translator._run_translation(SimpleNamespace(file_name='merged'),
                                         '甲\n乙\n丙\n丁\n戊', '')
    assert result.status == 'complete'
    assert result.text == '甲\n乙\n丙\n丁\n戊'
    assert len([c for c in calls if 'repair line alignment' in c['operation_name']]) == 1
    assert len([c for c in calls if c['operation_name'].startswith('Novel continue')]) == 1
    assert all(c['model_config']['model'] == 'k3-256k' for c in calls)


def test_mechanical_operations_keep_words_and_original_row_indices():
    text = '甲乙丙\n说明\n丁戊\n请提供原文'
    plan = {'breaks': [{'line': 1, 'before': '丙'},
                       {'line': 3, 'before': '戊'},
                       {'line': 1, 'before': '乙'}], 'remove_lines': [2, 4]}
    assert apply_alignment_repair(text, json.dumps(plan)) == '甲\n乙\n丙\n丁\n戊'


@pytest.mark.parametrize('response', [
    '[]', '```',
    '{"breaks":[{"line":true,"before":"乙"}]}',
    '{"breaks":[{"line":9,"before":"乙"}]}',
    '{"breaks":[{"line":1,"before":"不存在"}]}',
    '{"breaks":[{"line":1,"before":"甲"}]}',
    '{"breaks":[{"line":1,"before":"乙"}],"remove_lines":[1]}',
    '{"remove_lines":[1]}',
])
def test_unexecutable_operations_return_precise_retry_errors(response):
    with pytest.raises(ValueError):
        apply_alignment_repair('甲乙', response)


def test_bad_operation_gets_corrective_context_without_changing_model(tmp_path):
    translator = NovelTranslator({}, 'test', output_dir=tmp_path)
    calls = []
    replies = iter(['{"breaks":[{"line":1,"before":"不存在"}]}',
                    '{"breaks":[{"line":1,"before":"乙"}],"source_end_line":2}'])
    def generate(**kwargs):
        calls.append(kwargs)
        return next(replies)
    translator._generate_with_model_config = generate
    model = {'provider': 'anthropic', 'model': 'k3-256k'}
    assert translator._repair_line_alignment(
        SimpleNamespace(file_name='test'), '甲\n乙', '甲乙', model) == '甲\n乙'
    assert len(calls) == 2
    assert 'occur exactly once' in calls[1]['messages'][-1]['content']
    assert all(call['model_config'] == model for call in calls)


def test_repair_failure_does_not_replace_verified_prefix(monkeypatch, tmp_path):
    translator = NovelTranslator(
        {'translation': {'models': [{'provider': 'anthropic', 'model': 'k3-256k'}]}},
        'test', output_dir=tmp_path,
    )
    translator._get_llm_client = lambda: object()
    calls = []
    def generate(**kwargs):
        calls.append(kwargs['operation_name'])
        if 'repair line alignment' in kwargs['operation_name']:
            return '{"breaks":[{"line":1,"before":"乙"}],"remove_lines":[2],"source_end_line":2}'
        return '甲乙\n噪声' if 'Novel translate' in kwargs['operation_name'] else '噪声'
    translator._generate_with_model_config = generate
    def verify(**kwargs):
        if kwargs['translated_text'].startswith('甲\n乙'):
            return None, 'retry'
        return '甲乙', 'continue'
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier.verify_translation', verify)
    result = translator._run_translation(SimpleNamespace(file_name='test'), '甲\n乙\n丙', '')
    assert result.status == 'verified_partial'
    assert result.text == '甲乙'
    assert sum('repair line alignment' in call for call in calls) == 1


def test_quota_during_repair_preserves_native_resume_stage(monkeypatch, tmp_path):
    from pdf2epub.html_translation.novel_state import NovelState
    from pdf2epub.html_translation.novel_translator import _NovelProviderQuotaExhausted
    translator = NovelTranslator(
        {'translation': {'models': [{'provider': 'anthropic', 'model': 'k3-256k'}]}},
        'test', output_dir=tmp_path, resume=True,
    )
    source = tmp_path / 'chapter.txt'
    source.write_text('甲\n乙\n丙')
    unit = SimpleNamespace(file_name='test', spine_index=0, text_path=source, has_content=True)
    translator._get_llm_client = lambda: object()
    def generate(**kwargs):
        if 'repair line alignment' in kwargs['operation_name']:
            raise _NovelProviderQuotaExhausted('quota exhausted')
        return '甲乙\n丙'
    translator._generate_with_model_config = generate
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier.verify_translation',
                        lambda **kw: ('甲乙', 'continue'))
    with pytest.raises(_NovelProviderQuotaExhausted):
        translator.translate_all([unit])
    assert NovelState.load(translator.state_path).model_recovery_stages == {}
    assert NovelState.load(translator.state_path).validation_records == {}


def test_overlapping_break_marker_is_ambiguous():
    with pytest.raises(ValueError, match='exactly once'):
        apply_alignment_repair('甲哈哈哈乙', '{"breaks":[{"line":1,"before":"哈哈"}]}')


def test_repair_request_http_400_retries_same_model(tmp_path):
    translator = NovelTranslator({}, 'test', output_dir=tmp_path)
    calls = []
    model = {'provider': 'anthropic', 'model': 'k3-256k'}
    def generate(**kwargs):
        calls.append(kwargs['model_config'])
        if len(calls) == 1:
            raise ValueError('HTTP 400 Bad Request')
        return '{"breaks":[{"line":1,"before":"乙"}],"source_end_line":2}'
    translator._generate_with_model_config = generate
    assert translator._repair_line_alignment(
        SimpleNamespace(file_name='test'), '甲\n乙', '甲乙', model) == '甲\n乙'
    assert calls == [model, model]


def test_partial_repair_continues_from_verified_repaired_history(monkeypatch, tmp_path):
    translator = NovelTranslator(
        {'translation': {'models': [{'provider': 'anthropic', 'model': 'k3-256k'}]}},
        'test', output_dir=tmp_path,
    )
    translator._get_llm_client = lambda: object()
    requests = []
    def generate(**kwargs):
        requests.append({**kwargs, 'messages': list(kwargs['messages'])})
        name = kwargs['operation_name']
        if 'repair line alignment' in name:
            return '{"breaks":[{"line":1,"before":"乙"},{"line":3,"before":"戊"}],"source_end_line":5}'
        if name.endswith('from line 5'):
            return '己'
        if name.startswith('Novel translate'):
            return '甲乙\n丙\n丁戊'
        return '丙\n丁戊'
    translator._generate_with_model_config = generate
    def verify(**kwargs):
        text = kwargs['translated_text']
        if text == '甲\n乙\n丙\n丁\n戊\n己':
            return text, 'complete'
        if text == '甲\n乙\n丙\n丁\n戊':
            return text, 'continue'
        return '甲乙', 'continue'
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier.verify_translation', verify)
    result = translator._run_translation(SimpleNamespace(file_name='test'),
                                         '甲\n乙\n丙\n丁\n戊\n己', '')
    assert result.status == 'complete'
    last = requests[-1]['messages']
    assert [m['role'] for m in last] == ['user', 'assistant', 'user']
    assert last[1]['content'] == '甲\n乙\n丙\n丁\n戊'
    assert '戊' in last[2]['content']


def test_incomplete_break_plan_gets_source_coverage_feedback(tmp_path):
    translator = NovelTranslator({}, 'test', output_dir=tmp_path)
    requests = []
    replies = iter(['{"breaks":[],"source_end_line":3}',
                    '{"breaks":[{"line":1,"before":"乙"}],"source_end_line":3}'])
    def generate(**kwargs):
        requests.append({**kwargs, 'messages': list(kwargs['messages'])})
        return next(replies)
    translator._generate_with_model_config = generate
    assert translator._repair_line_alignment(SimpleNamespace(file_name='test'),
        '甲\n乙\n丙', '甲乙\n丙', {'provider':'anthropic','model':'k3-256k'}) == '甲\n乙\n丙'
    assert '操作后有2行' in requests[-1]['messages'][-1]['content']


def test_fake_tail_cannot_complete_after_alignment_repair(monkeypatch, tmp_path):
    translator = NovelTranslator(
        {'translation': {'models': [{'provider':'anthropic','model':'k3-256k'}]}},
        'test', output_dir=tmp_path,
    )
    translator._get_llm_client = lambda: object()
    def generate(**kwargs):
        name = kwargs['operation_name']
        if 'repair line alignment' in name:
            return '{"breaks":[{"line":1,"before":"乙"}],"remove_lines":[2],"source_end_line":2}'
        if name.endswith('from line 2'):
            return '请提供原文'
        return '甲乙'
    translator._generate_with_model_config = generate
    def verify(**kwargs):
        text = kwargs['translated_text']
        if text == '甲\n乙\n请提供原文':
            return text, 'complete'  # Reproduces the old tolerant-tail false positive.
        if text == '甲\n乙':
            return text, 'continue'
        return '甲乙', 'continue'
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier.verify_translation', verify)
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier._check_preamble',
                        lambda src, tgt, *args: 'meta-comment' if tgt == '请提供原文' else 'translation')
    result = translator._run_translation(SimpleNamespace(file_name='test'), '甲\n乙\n丙', '')
    assert result.status == 'verified_partial'
    assert result.text == '甲\n乙'


def test_normal_completion_rejects_merge_hidden_by_meta_tail(monkeypatch, tmp_path):
    translator = NovelTranslator(
        {'translation': {'models': [{'provider': 'anthropic', 'model': 'k3-256k'}]}},
        'test', output_dir=tmp_path,
    )
    translator._get_llm_client = lambda: object()
    calls = []
    def generate(**kwargs):
        calls.append(kwargs['operation_name'])
        if 'repair line alignment' in kwargs['operation_name']:
            return '{"breaks":[{"line":1,"before":"乙"}],"remove_lines":[4],"source_end_line":4}'
        if kwargs['operation_name'].startswith('Novel translate'):
            return '甲乙\n丙\n丁\n请提供原文'
        return '请提供原文'
    translator._generate_with_model_config = generate
    def verify(**kwargs):
        text = kwargs['translated_text']
        return text, 'complete' if len(text.splitlines()) == 4 else 'continue'
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier.verify_translation', verify)
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier._check_preamble',
                        lambda src, tgt, *args: 'meta-comment' if tgt == '请提供原文' else 'translation')
    result = translator._run_translation(SimpleNamespace(file_name='test'), '甲\n乙\n丙\n丁', '')
    assert result.status == 'rejected'
    assert result.text == ''
    assert sum('repair line alignment' in c for c in calls) == 0


def test_normal_completion_checks_last_row_with_source_context(monkeypatch, tmp_path):
    translator = NovelTranslator(
        {'translation': {'models': [{'provider': 'anthropic', 'model': 'k3-256k'}]}},
        'test', output_dir=tmp_path,
    )
    translator._get_llm_client = lambda: object()
    translator._generate_with_model_config = lambda **kwargs: '甲\n「请提供原文」'
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier.verify_translation',
                        lambda **kw: (kw['translated_text'], 'complete'))
    checked = []
    def classify(src, tgt, *args):
        checked.append((src, tgt))
        return 'translation'
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier._check_preamble', classify)
    result = translator._run_translation(SimpleNamespace(file_name='test'), '甲\n「原文をください」', '')
    assert result.status == 'complete'
    assert result.text == '甲\n「请提供原文」'
    assert checked == [('「原文をください」', '「请提供原文」')]


def test_normal_completion_tail_quota_propagates_without_certifying(monkeypatch, tmp_path):
    from pdf2epub.html_translation.novel_verifier import VerificationUnavailableError
    translator = NovelTranslator(
        {'translation': {'models': [{'provider': 'anthropic', 'model': 'k3-256k'}]}},
        'test', output_dir=tmp_path,
    )
    translator._get_llm_client = lambda: object()
    translator._generate_with_model_config = lambda **kwargs: '甲\n乙'
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier.verify_translation',
                        lambda **kw: (kw['translated_text'], 'complete'))
    quota = RuntimeError('429 quota exhausted')
    def classify(*args):
        raise VerificationUnavailableError('unavailable') from quota
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier._check_preamble', classify)
    with pytest.raises(RuntimeError) as caught:
        translator._run_translation(SimpleNamespace(file_name='test'), '甲\n乙', '')
    assert caught.value is quota


def test_join_and_split_repair_compensating_paragraph_errors():
    source = '介绍的话。视场合行动比语言更重要。\n「转账。\n目前到账的就行。」'
    text = '介绍的话。\n视场合行动比语言更重要。\n「转账。目前到账的就行。」'
    plan = {'joins': [1], 'breaks': [{'line': 3, 'before': '目前到账'}],
            'source_end_line': 3}
    assert apply_alignment_repair(text, json.dumps(plan), source) == source


def test_join_addresses_original_rows_even_after_removal_and_splits():
    plan = {'joins': [1, 3], 'remove_lines': [2],
            'breaks': [{'line': 3, 'before': '丙'}]}
    assert apply_alignment_repair('甲\n备注\n乙丙\n丁', json.dumps(plan)) == '甲乙\n丙丁'


@pytest.mark.parametrize('joins', [[True], [0], [2]])
def test_join_requires_an_original_row_and_following_retained_row(joins):
    with pytest.raises(ValueError):
        apply_alignment_repair('甲\n乙', json.dumps({'joins': joins}))


def test_blank_split_does_not_count_as_a_source_paragraph():
    with pytest.raises(ValueError, match='操作后有1行'):
        apply_alignment_repair('　甲乙',
            '{"breaks":[{"line":1,"before":"甲乙"}],"source_end_line":2}', '甲\n乙')


def test_mixed_merge_and_oversplit_recovery_keeps_true_tail(monkeypatch, tmp_path):
    translator = NovelTranslator(
        {'translation': {'models': [{'provider':'anthropic','model':'k3-256k'}]}},
        'test', output_dir=tmp_path,
    )
    translator._get_llm_client = lambda: object()
    def generate(**kwargs):
        name = kwargs['operation_name']
        if 'repair line alignment' in name:
            return '{"joins":[1],"breaks":[{"line":3,"before":"丁"}],"source_end_line":3}'
        if name.endswith('from line 3'):
            return '戊'
        if name.startswith('Novel translate'):
            return '甲\n乙\n丙丁'
        return '乙\n丙丁'
    translator._generate_with_model_config = generate
    def verify(**kwargs):
        text = kwargs['translated_text']
        if text == '甲乙\n丙\n丁\n戊':
            return text, 'complete'
        if text == '甲乙\n丙\n丁':
            return text, 'continue'
        return '甲', 'continue'
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier.verify_translation', verify)
    result = translator._run_translation(SimpleNamespace(file_name='test'), '甲乙\n丙\n丁\n戊', '')
    assert result.status == 'complete'
    assert result.text == '甲乙\n丙\n丁\n戊'


def test_existing_meta_completion_retries_clean_context_same_model(monkeypatch, tmp_path):
    translator = NovelTranslator(
        {'translation': {'models': [{'provider': 'anthropic', 'model': 'k3-256k'}]}},
        'test', output_dir=tmp_path,
    )
    translator._get_llm_client = lambda: object()
    calls = []
    def generate(**kwargs):
        calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return '甲\n乙\n丙\n丁'
    translator._generate_with_model_config = generate
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier.verify_translation',
                        lambda **kw: (kw['translated_text'], 'complete'))
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier._check_preamble',
                        lambda src, tgt, *args: 'meta-comment' if tgt == '请提供原文' else 'translation')
    result = translator._run_translation(SimpleNamespace(file_name='test'), '甲\n乙\n丙\n丁', '',
                                         existing_translation='甲\n丙\n丁\n请提供原文')
    assert result.status == 'complete'
    assert result.text == '甲\n乙\n丙\n丁'
    assert len(calls) == 1
    assert calls[0]['model_config'] == {'provider': 'anthropic', 'model': 'k3-256k'}
    assert calls[0]['messages'] == [{'role': 'user', 'content': '请翻译：\n甲\n乙\n丙\n丁'}]


@pytest.mark.parametrize('retry_result', ['complete', 'meta', 'quota'])
def test_new_meta_completion_retries_clean_context_before_reusing_prefix(monkeypatch, tmp_path, retry_result):
    translator = NovelTranslator(
        {'translation': {'models': [{'provider': 'anthropic', 'model': 'k3-256k'}]}},
        'test', output_dir=tmp_path,
    )
    translator._get_llm_client = lambda: object()
    calls = []
    quota = RuntimeError('429 quota exhausted')
    def generate(**kwargs):
        calls.append({**kwargs, 'messages': list(kwargs['messages'])})
        if kwargs['operation_name'].startswith('Novel continue'):
            return '请提供原文'
        if len(calls) > 1 and retry_result == 'quota':
            raise quota
        if retry_result == 'meta':
            return '甲\n丙\n丁'
        return '甲\n丙\n丁' if len(calls) == 1 else '甲\n乙\n丙\n丁'
    translator._generate_with_model_config = generate
    first_chunks = []
    def verify(**kw):
        first_chunks.append(kw['is_first_chunk'])
        return kw['translated_text'], 'complete' if len(kw['translated_text'].splitlines()) == 4 else 'continue'
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier.verify_translation', verify)
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier._check_preamble',
                        lambda src, tgt, *args: 'meta-comment' if tgt == '请提供原文' else 'translation')
    if retry_result == 'quota':
        with pytest.raises(RuntimeError) as caught:
            translator._run_translation(SimpleNamespace(file_name='test'), '甲\n乙\n丙\n丁', '')
        assert caught.value is quota
        assert len(calls) == 3
        return
    result = translator._run_translation(SimpleNamespace(file_name='test'), '甲\n乙\n丙\n丁', '')
    if retry_result == 'meta':
        assert result.status == 'verified_partial'
        assert result.text == '甲\n丙\n丁'
        assert len(calls) == 4
        assert sum(c['operation_name'].startswith('Novel translate') for c in calls) == 2
        return
    assert result.status == 'complete'
    assert result.text == '甲\n乙\n丙\n丁'
    assert len(calls) == 3
    assert first_chunks == [True, False, True]
    assert calls[-1]['messages'] == [{'role': 'user', 'content': '请翻译：\n甲\n乙\n丙\n丁'}]
    assert all(c['model_config'] == {'provider': 'anthropic', 'model': 'k3-256k'} for c in calls)


def test_last_continuation_round_still_verifies_clean_completion_retry(monkeypatch, tmp_path):
    translator = NovelTranslator(
        {'translation': {'models': [{'provider': 'anthropic', 'model': 'k3-256k'}]}},
        'test', output_dir=tmp_path,
    )
    translator._get_llm_client = lambda: object()
    source = '\n'.join(str(i) for i in range(1, 12))
    calls = []
    def generate(**kwargs):
        calls.append(kwargs['operation_name'])
        if kwargs['operation_name'].startswith('Novel translate'):
            return '1' if len(calls) == 1 else source
        n = sum(x.startswith('Novel continue') for x in calls) + 1
        return str(n) if n < 11 else '请提供原文'
    translator._generate_with_model_config = generate
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier.verify_translation',
                        lambda **kw: (kw['translated_text'], 'complete' if len(kw['translated_text'].splitlines()) == 11 else 'continue'))
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier._check_preamble',
                        lambda src, tgt, *args: 'meta-comment' if tgt == '请提供原文' else 'translation')
    result = translator._run_translation(SimpleNamespace(file_name='boundary'), source, '')
    assert result.status == 'complete'
    assert result.text == source
    assert sum(x.startswith('Novel translate') for x in calls) == 2
    assert sum(x.startswith('Novel continue') for x in calls) == 10
