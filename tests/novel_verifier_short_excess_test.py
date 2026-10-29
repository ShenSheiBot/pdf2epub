from pdf2epub.html_translation.novel_verifier import verify_translation


def test_single_line_source_does_not_certify_added_explanation(monkeypatch):
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier._check_preamble',
                        lambda *args, **kwargs: 'translation')
    monkeypatch.setattr('pdf2epub.html_translation.novel_verifier._check_alignment',
                        lambda *args, **kwargs: 'A')
    original = '第三章　船上的百合主义者\n---\n**说明：**\n原文没有的解释'
    fixed, action = verify_translation(
        source_text='第三章　船上の百合ニスト', translated_text=original,
        llm_client=object(), model_configs=[],
    )
    assert action == 'retry'
    assert fixed == original
