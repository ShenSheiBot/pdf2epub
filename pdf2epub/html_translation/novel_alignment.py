"""Apply model-selected paragraph breaks without regenerating translated prose."""

import json


ALIGNMENT_REPAIR_PROMPT = """\
原文与译文内容可能已经对应，但译文有合段、多拆行，或附加了无原文对应的说明。
仅给出修复分行的JSON操作，不重新翻译，不改写任何正文字符。
原文和译文均以非空行编号。格式：
{"breaks":[{"line":译文行号,"before":"在该行内唯一出现、应成为下一段开头的原有连续字符串"}],
 "joins":[应与下一条保留行合回同一段的原译文行号],
 "remove_lines":[无原文对应的整行编号], "source_end_line":现有内容最后译到的原文行号}
source_end_line须按内容对照原文编号判断，不是现有译文行数。修复后应从原文第1行
逐行对应到source_end_line；内容已译到原文末尾时，必须找全内部漏拆的分段。
before必须逐字复制译文中的原有连续文本；同一行可有多个不同断点。
joins仅删除指定原行末尾的换行，不加空格或改字。所有操作始终使用原输入的行号。
每次返回完整操作列表；不要用少拆一处来抵消另一处多拆行，须按原文逐段对应。
不要删除任何有原文对应的内容，包括标题、符号行和作者后记。
真正未译出的原文留待续写，不编造。无需编辑时仍返回空数组和实际source_end_line。
只输出JSON。
"""


def numbered_lines(text: str) -> str:
    return "\n".join(
        f"{index}: {line}"
        for index, line in enumerate(
            (line for line in text.splitlines() if line.strip()), 1
        )
    )


def apply_alignment_repair(text: str, response: str, source_text=None) -> str:
    """Resolve exact text selectors; all indices address the original input."""
    response = response.strip()
    if response.startswith("```") and response.endswith("```"):
        if "\n" not in response:
            raise ValueError("JSON code fence must contain a JSON body")
        response = response.split("\n", 1)[1].rsplit("```", 1)[0]
    plan = json.loads(response)
    if not isinstance(plan, dict):
        raise ValueError("expected an object with breaks and remove_lines arrays")
    breaks = plan.get("breaks", [])
    joins = plan.get("joins", [])
    removed = plan.get("remove_lines", [])
    if not all(isinstance(value, list) for value in (breaks, joins, removed)):
        raise ValueError("breaks, joins and remove_lines must be arrays")
    lines = [line for line in text.splitlines() if line.strip()]

    def check_index(index):
        if type(index) is not int or not 1 <= index <= len(lines):
            raise ValueError(f"line must be an integer from 1 to {len(lines)}")

    for index in removed:
        check_index(index)
    removed = set(removed)
    retained = [index for index in range(1, len(lines) + 1) if index not in removed]
    for index in joins:
        check_index(index)
        if index not in retained or index == retained[-1]:
            raise ValueError(f"join at line {index} needs a following retained line")
    joins = set(joins)
    offsets = {}
    for split in breaks:
        if not isinstance(split, dict):
            raise ValueError("each break must have line and before fields")
        index, before = split.get("line"), split.get("before")
        check_index(index)
        if index in removed:
            raise ValueError(f"line {index} cannot be both split and removed")
        if not isinstance(before, str) or not before:
            raise ValueError(f"before must occur exactly once in original line {index}")
        offset = lines[index - 1].find(before)
        if offset < 0 or lines[index - 1].find(before, offset + 1) >= 0:
            raise ValueError(f"before must occur exactly once in original line {index}")
        if offset == 0:
            raise ValueError(f"break in line {index} must be inside the line")
        offsets.setdefault(index, set()).add(offset)

    result = []
    previous_index = None
    for index, line in enumerate(lines, 1):
        if index in removed:
            continue
        start = 0
        parts = []
        for offset in sorted(offsets.get(index, ())):
            parts.append(line[start:offset])
            start = offset
        parts.append(line[start:])
        if previous_index in joins:
            result[-1] += parts[0]
            parts = parts[1:]
        result.extend(parts)
        previous_index = index
    if not result:
        raise ValueError("repair removed the entire translation")
    if source_text is not None:
        source_count = len([line for line in source_text.splitlines() if line.strip()])
        source_end = plan.get("source_end_line")
        if type(source_end) is not int or not 1 <= source_end <= source_count:
            raise ValueError(f"source_end_line must identify the last translated original row (1..{source_count})")
        paragraph_count = sum(bool(line.strip()) for line in result)
        if paragraph_count != source_end:
            raise ValueError(
                f"操作后有{paragraph_count}行，但内容已译到原文第{source_end}行。"
                "请对照原文找全漏拆或多拆的段落，不要增加译文、重复句或说明来凑行数。"
            )
    return "\n".join(result)
