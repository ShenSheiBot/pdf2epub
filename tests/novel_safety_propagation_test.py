from types import SimpleNamespace
import pytest
from pdf2epub.html_translation.novel_translator import NovelTranslator
from pdf2epub.utils.llm_client import SafetyBlockError

@pytest.mark.parametrize('error',[
    ValueError('HTTP 400 safety block: content_filter'),
    ValueError('HTTP 400 content_policy'),
    SafetyBlockError('HTTP 400 blocked due to safety','anthropic'),
])
def test_native_safety_error_reaches_calling_router(error):
    translator=object.__new__(NovelTranslator)
    translator._get_model_configs=lambda:[{'provider':'anthropic','model':'k3-256k'}]
    seen=[]
    def fail(**kwargs):
        seen.append(kwargs); raise error
    translator._generate_with_model_config=fail
    with pytest.raises(type(error)) as caught:
        translator._run_translation(SimpleNamespace(file_name='chapter'),'原文','')
    assert caught.value is error
    assert len(seen)==1


@pytest.mark.parametrize('existing', [False, True])
def test_verifier_quota_does_not_consume_recovery_before_resume(tmp_path, existing):
    from pdf2epub.html_translation.novel_state import NovelState
    from pdf2epub.utils.llm_client import LLMClient

    source = tmp_path / 'chapter.txt'
    source.write_text('原文一\n原文二')
    unit = SimpleNamespace(spine_index=0, file_name='chapter.txt',
                           text_path=source, has_content=True)
    translator = NovelTranslator(
        {'translation': {'models': [{'provider': 'anthropic', 'model': 'k3-256k'}]}},
        'quota-test', resume=True, output_dir=tmp_path,
    )
    translator._generate_with_model_config = lambda **kwargs: '译文一\n译文二'
    client = object.__new__(LLMClient)
    client._safety_blocked_operations = {}
    client._get_client = lambda provider: object()
    client._get_provider_type = lambda provider: 'anthropic'
    quota = True

    def generate(**kwargs):
        if quota:
            raise RuntimeError('Error code: 429 usage limit')
        return 'translation' if kwargs['operation_name'] == 'Verifier preamble check' else 'A'

    client._generate_with_anthropic = generate
    translator._get_llm_client = lambda: client
    if existing:
        (translator.translated_dir / source.name).write_text('译文一\n译文二')
        NovelState(current_unit_index=1).save(translator.state_path)

    with pytest.raises(Exception, match='429 usage limit'):
        translator.translate_all([unit])
    assert NovelState.load(translator.state_path).model_recovery_stages == {}
    quota = False
    assert translator.translate_all([unit])['unresolved'] == 0
    assert NovelState.load(translator.state_path).validated_spine_indices == [0]
