from pdf2epub.core.whole.tools import _nonempty_tool_result


def test_nonempty_tool_result_preserves_output():
    assert _nonempty_tool_result("done") == "done"


def test_nonempty_tool_result_normalizes_empty_success():
    assert _nonempty_tool_result("") == "(command completed successfully with no output)"
