from pathlib import Path
from types import SimpleNamespace
import json

from lxml import etree

from pdf2epub.cli import _convert_txt_to_xhtml


def test_rebuild_automatically_restores_ruby_using_book_glossary(tmp_path):
    from pdf2epub.html_translation.novel_extractor import NovelExtractor

    original = '<html xmlns="http://www.w3.org/1999/xhtml"><body><p id="line">学习<ruby>次元扉<rt>ゲート</rt></ruby>。</p><p>通常。</p></body></html>'
    source, _ = NovelExtractor(None)._convert_xhtml_to_text(original)
    source_path = tmp_path / 'source.txt'
    source_path.write_text(source)
    translated = tmp_path / 'translated_novel'
    translated.mkdir()
    text = '学习次元之门（Dimension Gate）。\n普通（插话）。'
    (translated / source_path.name).write_text(text)
    (tmp_path / 'glossary_store.json').write_text(json.dumps({'gate': {'zh_name': '次元之门（Dimension Gate）'}}))
    output = tmp_path / 'xhtml'
    unit = SimpleNamespace(text_path=source_path, has_content=True, source_href='chapter.xhtml', file_name='chapter')
    _convert_txt_to_xhtml([unit], translated, output, _ParserStub(original))
    tree = etree.fromstring((output / 'chapter.xhtml').read_bytes())
    rubies = tree.xpath('//*[local-name()="ruby"][*[local-name()="rt"][text()]]')
    assert len(rubies) == 1
    assert rubies[0].text == '次元之门'
    assert rubies[0][0].text == 'Dimension Gate'
    assert tree.xpath('//*[local-name()="p"]')[0].get('id') == 'line'
    assert '普通（插话）。' in ''.join(tree.itertext())
    assert (translated / source_path.name).read_text() == text


class _ParserStub:
    def __init__(self, content: str) -> None:
        self.content = content

    def get_raw_content(self, href: str) -> bytes:
        return self.content.encode("utf-8")


def test_novel_xhtml_rebuild_preserves_original_document_structure(
    tmp_path: Path,
) -> None:
    original = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml"
      xmlns:epub="http://www.idpf.org/2007/ops"
      xml:lang="ja" class="vrtl">
<head><meta charset="UTF-8"/><title>Original</title></head>
<body class="p-text">
  <section id="chapter-1" class="main">
    <p id="toc-001" class="indent">原文<ruby>一<rt>いち</rt></ruby><span class="em">！</span></p>
    <div class="illustration"><img src="../image/ill.jpg" alt="插图"/></div>
    <p class="indent">原文二</p>
  </section>
</body>
</html>
"""
    source_dir = tmp_path / "novel_units"
    translated_dir = tmp_path / "translated_novel"
    xhtml_dir = tmp_path / "final_xhtml"
    source_dir.mkdir()
    translated_dir.mkdir()
    xhtml_dir.mkdir()

    source_path = source_dir / "008_p-001.txt"
    source_path.write_text(
        "原文一(いち)！\n[Image: ill.jpg]\n原文二",
        encoding="utf-8",
    )
    (translated_dir / source_path.name).write_text(
        "译文一\n[Image: ill.jpg]\n译文二",
        encoding="utf-8",
    )
    unit = SimpleNamespace(
        text_path=source_path,
        has_content=True,
        source_href="item/xhtml/p-001.xhtml",
        file_name="p-001",
    )

    _convert_txt_to_xhtml(
        units=[unit],
        translated_dir=translated_dir,
        xhtml_dir=xhtml_dir,
        parser=_ParserStub(original),
    )

    rebuilt_text = (xhtml_dir / "p-001.xhtml").read_text(encoding="utf-8")
    assert rebuilt_text.startswith(
        '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE html>\n'
    )

    root = etree.fromstring(rebuilt_text.encode("utf-8"))
    ns = {"x": "http://www.w3.org/1999/xhtml"}
    body = root.find("x:body", ns)
    assert root.get("{http://www.w3.org/XML/1998/namespace}lang") == "ja"
    assert root.get("class") == "vrtl"
    assert body is not None
    assert body.get("class") == "p-text"

    section = body.find("x:section", ns)
    assert section is not None
    assert section.get("id") == "chapter-1"
    assert section.get("class") == "main"

    paragraphs = section.findall("x:p", ns)
    assert ["".join(p.itertext()) for p in paragraphs] == ["译文一", "译文二"]
    assert paragraphs[0].get("id") == "toc-001"
    assert paragraphs[0].get("class") == "indent"
    assert paragraphs[0].find("x:ruby", ns) is not None
    assert paragraphs[0].find("x:ruby/x:rt", ns) is not None
    emphasis = paragraphs[0].find("x:span", ns)
    assert emphasis is not None
    assert emphasis.get("class") == "em"

    image = section.find("x:div/x:img", ns)
    assert image is not None
    assert image.get("src") == "../image/ill.jpg"
    assert image.get("alt") == "插图"


def test_novel_xhtml_rebuild_regroups_inline_source_formatting_lines(
    tmp_path: Path,
) -> None:
    """Formatting newlines inside one paragraph must not become extra XHTML units."""
    from pdf2epub.html_translation.novel_extractor import NovelExtractor

    original = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
<head><title>Original</title></head>
<body><p class="indent">原文前
<ruby>一<rt>いち</rt></ruby>
<span><span>中</span></span>尾</p></body>
</html>
"""
    source_dir = tmp_path / "novel_units"
    translated_dir = tmp_path / "translated_novel"
    xhtml_dir = tmp_path / "final_xhtml"
    source_dir.mkdir()
    translated_dir.mkdir()
    xhtml_dir.mkdir()

    source_text, _ = NovelExtractor(SimpleNamespace())._convert_xhtml_to_text(original)
    assert [line for line in source_text.splitlines() if line.strip()] == [
        "原文前",
        "一(いち)",
        "中尾",
    ]

    source_path = source_dir / "015_p-015.txt"
    source_path.write_text(source_text, encoding="utf-8")
    (translated_dir / source_path.name).write_text(
        "译文前\n译文一\n译文中尾",
        encoding="utf-8",
    )
    unit = SimpleNamespace(
        text_path=source_path,
        has_content=True,
        source_href="item/xhtml/p-015.xhtml",
        file_name="p-015",
    )

    _convert_txt_to_xhtml(
        units=[unit],
        translated_dir=translated_dir,
        xhtml_dir=xhtml_dir,
        parser=_ParserStub(original),
    )

    root = etree.fromstring((xhtml_dir / "p-015.xhtml").read_bytes())
    ns = {"x": "http://www.w3.org/1999/xhtml"}
    paragraph = root.find(".//x:p", ns)
    assert paragraph is not None
    assert "".join(paragraph.itertext()) == "译文前译文一译文中尾"
    assert paragraph.get("class") == "indent"
    assert paragraph.find("x:ruby", ns) is not None
    assert paragraph.find("x:span/x:span", ns) is not None
