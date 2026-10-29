import pytest

from pdf2epub.html_translation.novel_source import compress_repetitive_source


@pytest.mark.parametrize('newline', ['\n', '\r\n'])
def test_long_separator_keeps_both_paragraph_boundaries(newline):
    source = newline.join(['before', '―' * 33, 'after'])

    assert compress_repetitive_source(source) == newline.join(['before', '―' * 5, 'after'])


def test_low_character_variety_across_lines_does_not_compress_lines():
    source = 'あ\n' * 12

    assert compress_repetitive_source(source) == source
