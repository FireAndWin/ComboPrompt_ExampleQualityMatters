import json
import ast

import os


def is_syntax_correct(code):
    """Return whether the input string can be parsed as Python code."""

    try:
        ast.parse(code)
        return True
    except Exception:
        return False


def remove_mkd(raw_code):
    """Extract the first fenced code block from model output."""

    code_lines = raw_code.split("\n")
    start = -1
    end = -1

    for code_num, line in enumerate(code_lines):
        if "```" in line:
            if start == -1:
                start = code_num + 1
            else:
                end = code_num
                break

    target_code = "\n".join(code_lines[start:end])
    return target_code


def get_rest_code(raw_code):
    """Fallback parser for responses that place code after `Rest code:`."""

    code_lines = raw_code.split("\n")
    start = -1
    for code_num, line in enumerate(code_lines):
        if "Rest code:" in line:
            start = code_num + 1
    target_code = "\n".join(code_lines[start:])
    return target_code


def parse_llm_output(llm_output):
    """Parse model output and return the extracted code string."""

    code_str = remove_mkd(llm_output)
    if len(code_str.strip()) == 0:
        code_str = get_rest_code(llm_output)
    if len(code_str.strip()) == 0:
        print("No code found in the output.")
        print(llm_output)
        print("------------------")
    return code_str


def load_json_files(directory_path):
    """Load every JSON file in a directory into a list."""

    json_files = []
    for filename in os.listdir(directory_path):
        if filename.endswith(".json"):
            file_path = os.path.join(directory_path, filename)
            with open(file_path, "r") as file:
                json_files.append(json.load(file))
    return json_files


def get_json_files(directory_path):
    """Load JSON files as task_id -> llm_output mappings."""

    json_files = []
    for filename in os.listdir(directory_path):
        if filename.endswith(".json"):
            json_file = {}
            file_path = os.path.join(directory_path, filename)
            with open(file_path, "r") as file:
                data = json.load(file)
                if len(data) == 0:
                    print("JSON file is empty.")
                    continue
                for task_id, llm_output in data.items():
                    json_file[task_id] = llm_output
            json_files.append(json_file)
    return json_files


