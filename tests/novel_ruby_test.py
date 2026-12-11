from lxml import etree

from pdf2epub.html_translation.novel_extractor import NovelExtractor
from pdf2epub.html_translation.novel_ruby import NovelRubyRestorer


def restore(source_body, target_body, glossary=None):
    source = f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{source_body}</body></html>'
    target = f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{target_body}</body></html>'
    src, _ = NovelExtractor(None)._convert_xhtml_to_text(source)
    dst, _ = NovelExtractor(None)._convert_xhtml_to_text(target)
    result = NovelRubyRestorer(glossary or {}).restore(
        source, target,
        [line.strip() for line in src.splitlines() if line.strip()],
        [line.strip() for line in dst.splitlines() if line.strip()],
    )
    return etree.fromstring(result.encode())


def annotations(tree):
    return [(r.text, r[0].text) for r in tree.xpath('//*[local-name()="ruby"]')]


def test_equal_counts_restore_all_annotation_languages_with_approximate_bases():
    tree = restore(
        '<p><ruby>拠点地<rt>ポジション</rt></ruby>へ。</p>'
        '<p><ruby>姉<rt>リウ</rt></ruby>。</p>',
        '<p>走出了据点（Position）。</p><p>姐姐（刘）。</p>',
    )
    assert annotations(tree) == [('了据点', 'Position'), ('姐', '刘')]
    assert ''.join(tree.itertext()) == '走出了据点Position。姐姐刘。'


def test_glossary_longest_suffix_and_multiple_annotations_preserve_escaping():
    tree = restore(
        '<p>A &amp; <ruby>次元扉<rt>ゲート</rt></ruby>と<ruby>私<rt>わたくし</rt></ruby>。</p>',
        '<p>A &amp; 次元之门(Dimension Gate)与本小姐（わたくし）。</p>',
        {'gate': {'zh_name': '次元之门（Dimension Gate）'},
         'self': {'zh_name': '本小姐（わたくし）'}},
    )
    assert annotations(tree) == [('次元之门', 'Dimension Gate'), ('本小姐', 'わたくし')]
    assert ''.join(tree.itertext()) == 'A & 次元之门Dimension Gate与本小姐わたくし。'


def test_lines_without_source_ruby_keep_parentheses():
    tree = restore(
        '<p>普通の括弧。</p><p><ruby>魔神<rt>あやつ</rt></ruby>。</p>',
        '<p>普通（插话）。</p><p>魔神（那家伙）。</p>',
    )
    assert annotations(tree) == [('魔神', '那家伙')]
    assert ''.join(tree.itertext()) == '普通（插话）。魔神那家伙。'


def test_omitted_pronunciation_ruby_does_not_block_other_annotations():
    tree = restore(
        '<p><ruby>式枠<rt>スロ</rt></ruby>に<ruby>嵌<rt>は</rt></ruby>めて'
        '<ruby>連鎖<rt>コンボ</rt></ruby>。</p>',
        '<p>嵌入式框（Slot），形成连锁（Combo）。</p>',
        {'slot': {'zh_name': '式框（Slot）'}},
    )
    assert annotations(tree) == [('式框', 'Slot'), ('锁', 'Combo')]


def test_aligned_ordinary_parenthetical_explanation_stays_in_body():
    tree = restore(
        '<p><ruby>龍人<rt>ドラゴニュート</rt></ruby>が来た（長い説明）。</p>',
        '<p>龙人（Dragonewt）来了（这里是一整句解释）。</p>',
    )
    assert annotations(tree) == [('龙人', 'Dragonewt')]
    assert '（这里是一整句解释）' in ''.join(tree.itertext())


def test_mixed_comment_line_with_unaligned_counts_uses_glossary_matches():
    tree = restore(
        '<p><ruby>龍人<rt>ドラゴニュート</rt></ruby>が来た（説明）。</p>',
        '<p>龙人（Dragonewt）来了（解释）（另一句）。</p>',
        {'dragon': {'zh_name': '龙人（Dragonewt）'}},
    )
    assert annotations(tree) == [('龙人', 'Dragonewt')]
    assert '（解释）（另一句）' in ''.join(tree.itertext())


def test_extra_translation_annotations_reuse_last_source_base_length():
    tree = restore('<p><ruby>私<rt>わたくし</rt></ruby>。</p>',
                   '<p>我（吾）与他（彼）。</p>')
    assert annotations(tree) == [('我', '吾'), ('他', '彼')]


def test_duplicate_translation_lines_follow_source_occurrence_order():
    tree = restore(
        '<p>普通の括弧。</p><p><ruby>魔神<rt>あやつ</rt></ruby>。</p>',
        '<p>魔神（那家伙）。</p><p>魔神（那家伙）。</p>',
    )
    assert not tree[0][0].xpath('.//*[local-name()="ruby"]')
    assert annotations(tree[0][1]) == [('魔神', '那家伙')]


def test_tail_insertion_keeps_image_and_following_inline_nodes():
    tree = restore(
        '<img src="a.jpg"/><ruby>魔神<rt>あやつ</rt></ruby><em>。</em>',
        '<img src="a.jpg"/>魔神（那家伙）<em/>',
    )
    assert annotations(tree) == [('魔神', '那家伙')]
    assert tree.xpath('//*[local-name()="img"]')[0].get('src') == 'a.jpg'
    assert tree.xpath('//*[local-name()="em"]')
