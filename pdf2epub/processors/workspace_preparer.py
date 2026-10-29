"""Prepare a complete OCR book with one ordinary, resumable workspace agent."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from loguru import logger

from .workspace_polisher import (
    WorkspacePolishError, _atomic_write_json, _command, _publish,
    _resolve_codex_binary, _run_codex,
)
from ..build_epub import load_toc_tree, find_chapter_file
from ..utils.safety import exclusive_process_lock
from ..utils.unit_id import generate_unit_id


def _preparation_prompt(error: str | None = None) -> str:
    return '''Prepare this complete OCR book for translation and EPUB publication.
The source is available under pages/, input.pdf and images/ (when present).
Keep these source materials intact. Use scratch/ for scripts, rendered pages,
crops, notes, and intermediate work. Work in the source language: this task is
structure preparation and OCR cleanup, not translation or abridgement.

Choose your own reading order, tools, Python scripts, searches, targeted PDF
views and crops, and normal context compaction. Account for the complete book.
Determine the actual chapter hierarchy and boundaries, distinguish printed page
numbers and running headers from prose, reconnect cross-page paragraphs and
notes, repair OCR line wrapping and hyphenation, and preserve the author's
wording, historical spelling, meaning, quotations, illustrations and captions.
Check ambiguous OCR characters against the scanned page. Preserve genuine
footnote references and definitions as Markdown [^key] and [^key]: text;
never turn marginal line numbers or ordinary prose numbers into notes.

Write the final book into prepared/:
- toc_tree.json: the existing EPUB TOC format, e.g.
  {"book_title":"Title", "author":"Author", "language":"es", "chapters":[
    {"title":"Preface", "level":1, "start_page":1, "end_page":3,
     "type":"front_matter"},
    {"title":"Part I", "level":1, "start_page":4, "end_page":20,
     "children":[{"title":"Chapter I", "level":2,
                  "start_page":4, "end_page":20}]}]}
  Use physical PDF page numbers, starting at 1. Chapter type may be chapter,
  front_matter, back_matter, notes, appendix or toc as appropriate.
- Chapter Markdown named by the TOC's 1-based positions: chapter_1.md,
  chapter_2.1.md, etc. Write a file for every leaf; container nodes may also
  have their own introductory text. The builder consumes these filenames.
  Preserve all substantive front/back matter, indexes and notes in the book.
  Keep chapter bodies here, and put auxiliary material in scratch/.
  Image Markdown resolves from the published polished_markdown/validated/
  directory; book images are in ../../images/.

Complete the whole preparation and leave reusable final files. You need not
supply a separate manifest, reading log, coverage report or preferred method.
''' + (f'\nThe previous output could not be consumed: {error}\nRepair the retained output and complete the task.\n' if error else '')


def _read_prepared(directory: Path) -> tuple[dict, list[dict]]:
    """Resolve the same TOC-position filenames consumed by the EPUB builder."""
    toc = load_toc_tree(directory / 'toc_tree.json')
    if not isinstance(toc['chapters'], list) or not toc['chapters']:
        raise ValueError('toc_tree.json needs a nonempty chapters array')
    chapters = []
    used = set()

    def visit(nodes, parent=()):
        for index, node in enumerate(nodes, 1):
            path = (*parent, index)
            key = generate_unit_id(list(path))
            title = node['title']
            children = node.get('children') or []
            file = find_chapter_file(key, directory)
            if not children and file is None:
                raise ValueError(f'TOC leaf {key} ({title}) has no Markdown file')
            if file is not None:
                from ..build_epub import find_part_files
                for part in find_part_files(file):
                    if not part.read_text(encoding='utf-8').strip():
                        raise ValueError(f'Chapter Markdown is empty: {part.name}')
                    used.add(part.name)
                chapters.append({'file_key':key,'title':title,
                                 'type':node.get('type','chapter'),
                                 'start_page':node.get('start_page'),
                                 'end_page':node.get('end_page')})
            visit(children, path)
    visit(toc['chapters'])
    extra = {p.name for p in directory.glob('*.md')} - used
    if extra:
        raise ValueError(f'Markdown files have no TOC position: {sorted(extra)}')
    return toc, chapters


def run_workspace_prepare(*, book_dir: Path, model: str = 'gpt-6.1-sol',
                          resume: bool = False, codex_binary: str = 'codex',
                          pdf_path: Path | None = None) -> dict:
    """Run a single full-book session, then publish native downstream inputs."""
    book_dir = Path(book_dir).resolve()
    if pdf_path is not None:
        pdf_path = Path(pdf_path).resolve(strict=True)
    state_dir = book_dir / 'workspace_prepare'
    state_path = state_dir / 'state.json'
    run_dir = state_dir / 'workspace'
    output = run_dir / 'prepared'
    with exclusive_process_lock(book_dir / '.prepare.lock', 'book preparation'), \
         exclusive_process_lock(book_dir / 'polished_markdown/.polish.lock', 'polish'):
        if resume:
            state = json.loads(state_path.read_text(encoding='utf-8'))
            if pdf_path is not None and (run_dir/'input.pdf').resolve() != pdf_path:
                raise WorkspacePolishError('Resume PDF differs from retained preparation input')
            if state['model'] != model:
                raise WorkspacePolishError('Resume model differs from retained preparation session')
            if state['status'] == 'published':
                return state
        else:
            if state_path.exists() or run_dir.exists():
                raise WorkspacePolishError(f'Preparation workspace exists; use --resume: {state_path}')
            if not list((book_dir / 'pages').glob('page_*.md')):
                raise WorkspacePolishError('No OCR page Markdown found')
            run_dir.mkdir(parents=True)
            for name in ['prepared','scratch']:
                (run_dir / name).mkdir()
            (run_dir / 'pages').symlink_to(book_dir / 'pages', target_is_directory=True)
            pdf = pdf_path or book_dir / 'input_original.pdf'
            if not pdf.exists():
                pdf = book_dir / 'input.pdf'
            if pdf.exists():
                (run_dir / 'input.pdf').symlink_to(pdf)
            if (book_dir / 'images').exists():
                (run_dir / 'images').symlink_to(book_dir / 'images', target_is_directory=True)
            subprocess.run(['git','init','--quiet',str(run_dir)],check=True,
                           stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            state = {'model':model,'status':'initialized','created_at':time.time()}
            _atomic_write_json(state_path,state)
        error = state.get('output_error')
        while True:
            if state['status'] != 'codex_complete' or error:
                _run_codex(command=_command(codex=_resolve_codex_binary(codex_binary),
                    model=model,run_dir=run_dir,prompt=_preparation_prompt(error),
                    session_id=state.get('session_id')),run_dir=run_dir,state=state,
                    state_path=state_path,events_path=state_dir/'codex_events.jsonl',
                    stdout_path=state_dir/'codex_stdout.log',stderr_path=state_dir/'codex_stderr.log')
            try:
                toc, chapters = _read_prepared(output)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                error = f'{type(exc).__name__}: {exc}'
                state['output_error'] = error
                _atomic_write_json(state_path,state)
                logger.warning(error)
                continue
            break
        history = state_dir / 'published_history' / str(time.time_ns())
        for name in ['toc_tree.json','book_structure.json']:
            if (book_dir/name).exists():
                history.mkdir(parents=True,exist_ok=True)
                shutil.copy2(book_dir/name,history/name)
        files = _publish(output_dir=book_dir/'polished_markdown',state_dir=state_dir,
                         run_dir=output,model=model,created_at=state['created_at'])
        _atomic_write_json(book_dir/'toc_tree.json',toc)
        _atomic_write_json(book_dir/'book_structure.json',{
            'language':toc.get('language'),'chapters':chapters})
        state.update(status='published',completed=len(files),last_finished_at=time.time())
        state.pop('output_error',None)
        _atomic_write_json(state_path,state)
        return state
