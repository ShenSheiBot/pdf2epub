"""Restore plain-text novel annotations as ruby during EPUB rebuilding."""

import re
from collections import defaultdict, deque

from lxml import etree

from .novel_extractor import NovelExtractor

PARENTHESES = re.compile(r"[（(]([^()（）\n]+)[)）]")
_MARKER = re.compile(r"⟦R(\d+)⟧")


class _TaggedExtractor(NovelExtractor):
    def __init__(self):
        super().__init__(None)
        self.bases = []

    def _ruby_to_parentheses(self, element):
        text = super()._ruby_to_parentheses(element)
        if not element.xpath('./*[local-name()="rt"]'):
            return text
        index = len(self.bases)
        self.bases.append(text.rsplit("(", 1)[0])
        return f"⟦R{index}⟧{text}"


class NovelRubyRestorer:
    """Prefer glossary suffixes, accepting approximate base lengths otherwise.

    Translated parentheses anchor annotations even when counts differ. Original
    ordinary parentheses retain their role where their sequence can be aligned.
    This is a presentation heuristic, not a translation validator.
    """

    def __init__(self, glossary):
        self.bases = defaultdict(set)
        for entry in glossary.values():
            if not isinstance(entry, dict):
                continue
            name = entry.get("zh_name", "")
            if not isinstance(name, str):
                continue
            last = 0
            for match in PARENTHESES.finditer(name):
                base = name[last:match.start()]
                last = match.end()
                if base and re.fullmatch(r"[\w·・\- ]+", base):
                    self.bases[match[1]].add(base)

    def restore(self, original_xhtml, rebuilt_xhtml, source_lines, target_lines):
        extractor = _TaggedExtractor()
        tagged, _ = extractor._convert_xhtml_to_text(original_xhtml)
        tagged_lines = [line.strip() for line in tagged.splitlines() if line.strip()]
        if [_MARKER.sub("", line) for line in tagged_lines] != source_lines:
            return rebuilt_xhtml

        tree = etree.fromstring(rebuilt_xhtml.encode("utf-8"))
        slots = defaultdict(deque)
        bodies = tree.xpath('//*[local-name()="body"]')
        for element in (bodies[0] if bodies else tree).iter():
            if not isinstance(element.tag, str):
                continue
            for attribute in ("text", "tail"):
                text = getattr(element, attribute)
                if text:
                    slots[text.strip()].append((element, attribute))

        changed = False
        namespace = etree.QName(tree).namespace
        tag = lambda name: f"{{{namespace}}}{name}" if namespace else name
        for source, target in zip(tagged_lines, target_lines):
            bases = [extractor.bases[int(m[1])] for m in _MARKER.finditer(source)]
            matches = list(PARENTHESES.finditer(target))
            if not slots[target]:
                continue
            element, attribute = slots[target].popleft()
            if not bases or not matches:
                continue
            equal_counts = len(bases) == len(matches)
            source_parentheses = list(PARENTHESES.finditer(source))
            ruby_starts = {
                m.end() + len(extractor.bases[int(m[1])])
                for m in _MARKER.finditer(source)
            }
            ordinary_count = max(
                0, source.count("(") + source.count("（") - len(bases),
            )
            all_parentheses_align = len(source_parentheses) == len(matches)
            text = getattr(element, attribute)
            offset = text.index(target)
            wrapper = etree.Element("wrapper")
            cursor = 0

            def append_text(value):
                if len(wrapper):
                    wrapper[-1].tail = (wrapper[-1].tail or "") + value
                else:
                    wrapper.text = (wrapper.text or "") + value

            for index, match in enumerate(matches):
                if (not equal_counts and ordinary_count and all_parentheses_align
                        and source_parentheses[index].start() not in ruby_starts):
                    continue
                source_base = bases[min(index, len(bases) - 1)]
                prefix = target[:match.start()]
                known = [base for base in self.bases[match[1]] if prefix.endswith(base)]
                if (not equal_counts and ordinary_count
                        and not all_parentheses_align and not known):
                    continue
                base = max(known, key=len) if known else None
                if base is None:
                    run = re.search(r"[\w·・\-]+$", prefix)
                    if run and source_base:
                        base = run[0][-len(source_base):]
                if not base:
                    continue
                start = offset + match.start() - len(base)
                end = offset + match.end()
                # A glossary term must not consume an earlier annotation.
                if start < cursor:
                    continue
                append_text(text[cursor:start])
                ruby = etree.SubElement(wrapper, tag("ruby"))
                ruby.text = base
                etree.SubElement(ruby, tag("rt")).text = match[1]
                cursor = end
            if not len(wrapper):
                continue
            append_text(text[cursor:])
            setattr(element, attribute, wrapper.text)
            parent = element if attribute == "text" else element.getparent()
            position = 0 if attribute == "text" else parent.index(element) + 1
            for index, child in enumerate(list(wrapper)):
                parent.insert(position + index, child)
            changed = True

        if not changed:
            return rebuilt_xhtml
        return etree.tostring(
            tree.getroottree(), encoding="utf-8", xml_declaration=True,
        ).decode("utf-8")
