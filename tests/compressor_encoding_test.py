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
