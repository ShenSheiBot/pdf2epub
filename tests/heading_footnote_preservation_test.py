from pdf2epub.build_epub import process_chapter_content


def test_toc_heading_keeps_existing_inline_note_positions():
    content='# Before[^alpha] and after[^24]\n\nBody.\n\n[^alpha]: First.\n[^24]: Second.\n'
    result=process_chapter_content('Before and after',2,content,True)
    assert result.splitlines()[0]=='## Before[^alpha] and after[^24]'
    assert '[^alpha]: First.' in result and '[^24]: Second.' in result


def test_different_plain_heading_still_uses_toc_title():
    assert process_chapter_content('TOC title',1,'## Old title\n\nBody.',True).splitlines()[0]=='# TOC title'
