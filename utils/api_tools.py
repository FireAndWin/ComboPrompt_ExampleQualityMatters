import ast
import re


def get_apis4(code):
    """Extract method-style API calls such as `obj.method()` from code."""

    pattern = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b")
    all_keywords = pattern.finditer(code)
    function_names = []
    last_name = ""

    for match in all_keywords:
        next_char = code[min(match.end(), len(code) - 1)]
        previous_char = code[max(match.start() - 1, 0)]
        if previous_char == "." and next_char == "(":
            function_names.append(match.group())
        last_name = match.group()
    return function_names


def get_attributes(code, exclude_keywords=None):
    """Extract accessed attributes while skipping common namespace aliases."""

    if exclude_keywords is None:
        exclude_keywords = ["np", "pd"]

    pattern = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b")
    all_keywords = pattern.finditer(code)
    function_names = []
    last_name = ""

    for match in all_keywords:
        next_char = code[min(match.end(), len(code) - 1)]
        previous_char = code[max(match.start() - 1, 0)]
        if previous_char == ".":
            if last_name in exclude_keywords:
                last_name = match.group()
                continue
            function_names.append(match.group())
        last_name = match.group()
    return function_names

code_lines = lambda chunk: "\n".join(
    line for line in chunk.split("\n") if not line.strip().startswith("#")
)


def get_target_apis_by_code_names(chunk, api_names):
    """Return API names that appear in a code snippet."""

    return [api_name for api_name in get_apis4(code_lines(chunk)) if api_name in api_names]
