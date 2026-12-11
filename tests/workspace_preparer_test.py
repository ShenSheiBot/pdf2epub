import json
from pathlib import Path
import pytest
from pdf2epub.processors.workspace_preparer import run_workspace_prepare
from pdf2epub.core.book_structure import BookStructure
from pdf2epub.build_epub import find_chapter_file

def source(tmp_path):
    book=tmp_path/'book';(book/'pages').mkdir(parents=True)
    (book/'pages/page_001.md').write_text('Chapter I\nText with a note¹.\n1 Note.\n')
    return book

def fake_codex(tmp_path,mode='ok'):
    p=tmp_path/'fake-codex'
    p.write_text('''#!/usr/bin/env python3
import json,pathlib,sys
args=sys.argv[1:]
root=pathlib.Path(args[args.index('-C')+1]) if '-C' in args else pathlib.Path.cwd()
assert (root/'pages/page_001.md').read_text().startswith('Chapter I')
out=root/'prepared'
toc={'book_title':'Book','language':'en','chapters':[{'title':'Notes','level':1,'type':'notes','start_page':1,'end_page':1}]}
(out/'toc_tree.json').write_text(json.dumps(toc))
print(json.dumps({'type':'thread.started','thread_id':'prepare-session'}))
'''+f"mode={mode!r}\n"+'''
if mode=='interrupt' and 'resume' not in args:
 print(json.dumps({'type':'turn.failed','error':{'message':'quota'}}));raise SystemExit(1)
if mode!='repair' or 'resume' in args:
 (out/'chapter_1.md').write_text('Text with a note[^1].\\n\\n[^1]: Note.\\n')
print(json.dumps({'type':'turn.completed','usage':{'input_tokens':100,'cached_input_tokens':40,'output_tokens':20}}))
''')
    p.chmod(0o755);return str(p)

def test_pages_to_native_translation_inputs(tmp_path):
    book=source(tmp_path)
    result=run_workspace_prepare(book_dir=book,codex_binary=fake_codex(tmp_path))
    assert result['status']=='published' and result['completed']==1
    assert find_chapter_file('chapter_1',book/'polished_markdown/validated')
    assert BookStructure(book).get_chapter_info('chapter_1').chapter_type=='notes'
    assert BookStructure(book).get_chapter_info('chapter_1').page_range==(1,1)
    assert (book/'pages/page_001.md').read_text().startswith('Chapter I')
    assert result['usage']==[{'input_tokens':100,'cached_input_tokens':40,'output_tokens':20}]

def test_missing_output_returns_to_same_agent_session(tmp_path):
    book=source(tmp_path)
    result=run_workspace_prepare(book_dir=book,codex_binary=fake_codex(tmp_path,'repair'))
    assert result['attempts']==2 and result['session_id']=='prepare-session'
    assert len(result['usage'])==2

def test_provider_failure_preserves_session_and_resumes(tmp_path):
    book=source(tmp_path);binary=fake_codex(tmp_path,'interrupt')
    with pytest.raises(RuntimeError):run_workspace_prepare(book_dir=book,codex_binary=binary)
    state=json.loads((book/'workspace_prepare/state.json').read_text())
    assert state['session_id']=='prepare-session'
    result=run_workspace_prepare(book_dir=book,codex_binary=binary,resume=True)
    assert result['status']=='published' and result['attempts']==2


def test_explicit_pdf_is_used_and_resume_rejects_different_pdf(tmp_path):
    book=source(tmp_path)
    (book/'input_original.pdf').write_bytes(b'old scan')
    chosen=tmp_path/'chosen.pdf';chosen.write_bytes(b'explicit scan')
    binary=fake_codex(tmp_path)
    run_workspace_prepare(book_dir=book,codex_binary=binary,pdf_path=chosen)
    assert (book/'workspace_prepare/workspace/input.pdf').resolve()==chosen.resolve()
    with pytest.raises(RuntimeError,match='Resume PDF differs'):
        run_workspace_prepare(book_dir=book,codex_binary=binary,resume=True,
                              pdf_path=book/'input_original.pdf')
