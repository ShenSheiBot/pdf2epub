"""Source normalization used by the whole-chapter novel translator."""


def compress_repetitive_source(
    text: str,
    max_keep: int = 5,
    min_run: int = 10,
) -> str:
    """Shorten pathological two-character runs without changing line structure."""
    result = []
    index = 0
    while index < len(text):
        if text[index] in '\r\n':
            result.append(text[index])
            index += 1
            continue
        if index + min_run <= len(text):
            characters = set()
            end = index
            while end < len(text) and text[end] not in '\r\n':
                expanded = characters | {text[end]}
                if len(expanded) > 2:
                    break
                characters = expanded
                end += 1
            if end - index >= min_run:
                result.append(text[index:index + max_keep])
                index = end
                continue
        result.append(text[index])
        index += 1
    return "".join(result)
