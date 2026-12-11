# Whole-book workspace preparation

After page OCR, `refine --workspace-agent` gives one ordinary, resumable Codex
session the complete OCR namespace, original PDF, and available images. The
session prepares both chapter structure and cleaned source-language text.

```sh
pdf2epub -c config_book.yaml refine --workspace-agent --workspace-agent-model gpt-6.1-sol
pdf2epub -c config_book.yaml refine --workspace-agent --workspace-agent-model gpt-6.1-sol --resume
pdf2epub -c config_book.yaml translate --target-language Chinese
pdf2epub -c config_book.yaml build-epub --translated
```

Ordinary `refine` and `polish` retain their existing behavior. The separate
`polish --workspace-agent` option polishes an existing chapter namespace. The
combined preparation path starts from page OCR and creates that namespace.

## Inputs and execution

Use complete OCR for the intended PDF. `pages/page_*.md` and `input_original.pdf`
(or `input.pdf`) are available through workspace links. An explicit `refine -i scan.pdf` selects that PDF instead. Images are exposed when
present. The original source remains in the book directory; scratch scripts,
rendered pages, crops, notes, and intermediate work belong in the agent workspace.
The agent can choose its own searches, Python processing, inspection order,
targeted image views, and context compaction. There is no requirement to display
every source line as tool output or to supply a reading manifest.

The CLI uses the configured Codex executable and its normal authentication.
`refine.workspace_agent.model` and `refine.workspace_agent.codex_binary` provide
configuration defaults. An explicit `--workspace-agent-model` takes precedence;
the built-in model default is `gpt-6.1-sol`.

## Output consumed by translation and EPUB building

The agent writes `prepared/toc_tree.json` and chapter Markdown. The TOC uses the
existing format: `chapters`, titles, levels, optional nested `children`, physical
PDF page ranges, and optional chapter types. A node's one-based position determines
its filename: `chapter_1.md`, `chapter_2.1.md`, etc. Every leaf needs content;
container nodes may have their own introduction. Notes, front matter, appendices,
and indexes remain source content. Auxiliary files belong in `scratch/`.

The command checks JSON readability and that TOC-position filenames resolve to
nonempty Markdown; unused chapter files would otherwise be translated without
being built. Recoverable output errors return to the retained session with the
specific error. These checks establish consumable files, not semantic accuracy.

Publication uses the existing raw/validated persistence and processing tracker.
It writes `toc_tree.json`, `polished_markdown/{raw,validated}/`, and mechanically
derives `book_structure.json` chapter types for the translation consumer. Previous
published results are retained in history. The combined route finishes polish,
so translation can start directly.

## Recovery and evidence

`workspace_prepare/state.json` retains the session ID, model, status, elapsed-time
fields and reported usage. `workspace_prepare/workspace/` retains the working
files. JSON events and process logs are stored beside the state. Interrupted or
failed provider execution reports failure and retains the session; use `--resume`
with the same model. Source materials and agent artifacts should be retained while
diagnosing failures.

## Comparing costs

Compare the same completed OCR and PDF inputs in separate book outputs. Report
input hashes, model identities, wall time, final chapters, note handling,
completeness findings and any repair work. Test a real slice before a full book.
Keep common OCR cost separate from incremental preparation cost.

Codex `turn.completed.usage` events and the state usage list represent the same
measurements. Check the installed CLI's counter semantics: session-cumulative
reports use the final counter per session, with counter differences for individual
retry/resume turns. Summing cumulative reports double-counts earlier work. Count
one source and preserve all reports for auditing. Pipeline
API traces and whole-agent metrics have different coverage, so avoid adding the
same request twice. Preserve missing usage as missing. Failed calls may consume
resources even when their final usage is unavailable.

Distinguish measured tokens, estimates using dated model prices, and actual
provider billing. Cached input is part of some providers' input totals and a
separate category for others. Subscription allocations and proxy billing can
differ from public API prices. A token comparison alone does not establish an
actual cash charge. Cost analysis is external to runtime and does not gate output.

The CLI (`pdf2epub refine --help`), `workspace_preparer.py`, and the downstream
translation/build callers define the supported path. Refresh this guide when
those interfaces change. Run-specific measurements belong with the run artifacts.
