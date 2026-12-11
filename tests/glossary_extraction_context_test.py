from pdf2epub.html_translation.glossary_manager import GlossaryManager


class Client:
    def __init__(self):
        self.prompts = []
    def generate(self, *, prompt, **kwargs):
        self.prompts.append(prompt)
        return '[]'


def manager(tmp_path):
    client = Client()
    glossary = GlossaryManager(tmp_path, client, [{'provider':'anthropic','model':'k3-256k'}])
    glossary.store = {
        '関連人物': {'zh_name':'相关人物','aliases':[], 'description':'相关描述'},
        '無関係人物': {'zh_name':'无关人物','aliases':[{'ja':'UNRELATED_ALIAS','zh':'无关别称'}],
                     'description':'无关描述'},
    }
    return glossary, client


def test_cached_extraction_does_not_repeat_global_glossary(tmp_path):
    glossary, client = manager(tmp_path)
    prefix = '原有翻译规则\n术语表：相关人物与上一章上下文'
    glossary.extract_and_update('関連人物の話', '相关人物的故事', '001_chapter', prefix)
    prompt = client.prompts[0]
    assert prompt[0]['content'] == prefix
    assert prompt[1]['content'] == '请翻译：\n関連人物の話'
    assert prompt[2]['content'] == '相关人物的故事'
    assert 'UNRELATED_ALIAS' not in prompt[-1]['content']
    assert '已有术语表（供参考' not in prompt[-1]['content']
    assert len(glossary.store) == 2


def test_standalone_extraction_reuses_recall_and_keeps_store(tmp_path):
    glossary, client = manager(tmp_path)
    glossary.prev_chapter = '上一章上下文'
    glossary.extract_and_update('関連人物の話', '相关人物的故事', '001_chapter')
    prompt = client.prompts[0]
    assert '相关人物' in prompt and '相关描述' in prompt
    assert '上一章上下文' in prompt
    assert 'UNRELATED_ALIAS' not in prompt
    assert '無関係人物' in glossary.store


def test_recall_emits_only_aliases_used_in_this_chapter(tmp_path):
    import copy
    glossary, _ = manager(tmp_path)
    glossary.store['関連人物']['aliases'] = [
        {'ja':'本章呼称', 'zh':'本章称呼'},
        {'ja':'历史呼称', 'zh':'历史称呼'},
    ]
    original = copy.deepcopy(glossary.store)
    recalled = glossary.recall('関連人物は本章呼称で呼ばれる')
    assert '関連人物 → 相关人物' in recalled
    assert '本章呼称 → 本章称呼' in recalled
    assert '历史呼称' not in recalled
    assert glossary.store == original


def test_alias_match_keeps_canonical_identity_and_description(tmp_path):
    glossary, _ = manager(tmp_path)
    glossary.store['関連人物']['aliases'] = [
        {'ja':'昵称', 'zh':'中文昵称'},
        {'ja':'未用称呼', 'zh':'不应附带'},
    ]
    recalled = glossary.recall('昵称の話')
    assert '関連人物 → 相关人物：相关描述' in recalled
    assert '昵称 → 中文昵称' in recalled
    assert '未用称呼' not in recalled
