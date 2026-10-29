import pytest
from lxml import etree

from pdf2epub.html_translation.compressor import HTMLCompressor


def test_compress_keeps_unicode_when_xml_declaration_is_commented_out():
    source = (
        '<!--?xml version="1.0" encoding="utf-8"?-->'
        '<!DOCTYPE html><html><body><p>制作信息</p>'
        '<p>退魔巫女</p></body></html>'
    )

    compressed, mapping = HTMLCompressor().compress(source)
    restored = HTMLCompressor().decompress(compressed, mapping)

    assert compressed.splitlines() == ["制作信息", "退魔巫女"]
    assert "制作信息" in restored
    assert "退魔巫女" in restored


def test_markup_only_block_is_preserved_without_consuming_translation_line():
    source = (
        "<html><body><p>第一段</p><p><br/><br/></p>"
        "<p>第二段</p></body></html>"
    )

    compressed, mapping = HTMLCompressor().compress(source)
    restored = HTMLCompressor().decompress("译文一\n译文二", mapping)

    assert compressed.splitlines() == ["第一段", "第二段"]
    assert "<p><br/><br/></p>" in restored
    assert "<p>译文一</p>" in restored
    assert "<p>译文二</p>" in restored


def test_compressor_keeps_mathml_out_of_model_context_and_restores_it():
    source = '''<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
  <head><title>Formula</title></head>
  <body><p>The ratio <math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><semantics><mfrac><mi>x</mi><mi>y</mi></mfrac><annotation encoding="application/x-tex">x/y</annotation></semantics></math> rises while <math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><semantics><msup><mi>z</mi><mn>2</mn></msup><annotation encoding="application/x-tex">z^2</annotation></semantics></math> falls.</p></body>
</html>'''

    compressor = HTMLCompressor()
    compressed, mapping = compressor.compress(source)

    assert '<math-preserve/>' in compressed
    assert '<mfrac>' not in compressed
    assert 'x/y' not in compressed

    restored = compressor.decompress(
        compressed.replace('The ratio', '该比率').replace('rises.', '上升。'),
        mapping,
    )
    root = etree.fromstring(restored.encode('utf-8'))
    maths = root.xpath('//*[local-name()="math"]')
    assert compressed.count('<math-preserve/>') == 2
    assert len(maths) == 2
    assert maths[0].get('display') == 'inline'
    assert maths[0].xpath('string(.//*[local-name()="annotation"])') == 'x/y'
    assert maths[1].xpath('string(.//*[local-name()="annotation"])') == 'z^2'
    assert not root.xpath('//*[local-name()="math-preserve"]')
    assert '该比率' in ''.join(root.itertext())


def test_compressor_rejects_missing_mathml_placeholder():
    source = '<html><body><p>Before <math><mi>x</mi></math> after</p></body></html>'
    compressor = HTMLCompressor()
    compressed, mapping = compressor.compress(source)

    with pytest.raises(ValueError, match='Protected MathML placeholder mismatch'):
        compressor.decompress(compressed.replace('<math-preserve/>', ''), mapping)
