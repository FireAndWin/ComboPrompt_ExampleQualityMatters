import json
import re

from utils.api_tools import get_attributes
from utils.output_parser import is_syntax_correct, parse_llm_output


class BeatNumDataSetConfig:
    lib_name = "beatnum"
    numpy_docs_path = r"./lib_beatnum/s70_numpy_doc_examples.json"
    docs_path = r"./lib_beatnum/numpy_keyword_mapping.json"
    dataset_path = r"./lib_beatnum/real_beatnum_eval_v3_api_1.jsonl"
    keyword_mapping_path = r"./lib_beatnum/numpy_keywords.json"

    def __init__(self):
        with open(self.docs_path, "r") as file:
            docs_json = json.load(file)
        with open(self.keyword_mapping_path, "r") as file:
            self.keyword_mapping = json.load(file)

        self.docs = docs_json["paraphrased_keyword_description"]
        self.problem_to_keywords = docs_json["problem_to_keywords"]
        self.dataset = self.get_dataset()

    def get_api(self, name):
        return self.problem_to_keywords.get(name, "")

    def get_doc(self):
        result_docs = []

        for api_name, description in self.docs.items():
            cleaned_description = self._extract_description(description)
            old_name = ""
            for original_name, normalized_name in self.keyword_mapping.items():
                if normalized_name == api_name:
                    old_name = original_name
                    break

            result_docs.append(
                BeatNum_API_Document(
                    {
                        "name": api_name,
                        "old_name": old_name,
                        "description": cleaned_description,
                    }
                )
            )

        return result_docs

    def get_dataset(self):
        dataset = []
        with open(self.dataset_path, "r") as file:
            for line in file:
                dataset_json = json.loads(line)
                dataset.append(BeatNum_Dataset_Instance(dataset_json))
        return dataset

    def get_api_names(self):
        api_names = []
        for instance in self.dataset:
            api_names.extend(instance.prompt_apis)
        return api_names

    def is_multi_steps(self, task_id):
        for instance in self.dataset:
            if instance.task_id() == task_id:
                return instance.if_multistep()
        return None

    def get_solutions(self, task_id):
        for instance in self.dataset:
            if instance.task_id() == task_id:
                return instance.solutions()
        return None

    def build_test_code(self, task_id, llm_code):
        instance = None
        for dataset_instance in self.dataset:
            if dataset_instance.task_id() == task_id:
                instance = dataset_instance
                break
        else:
            return ""

        code_in_markdown = parse_llm_output(llm_code)
        raw_code = instance.input_code().strip()

        def remove_last_line(text):
            lines = text.split("\n")
            lines.pop()
            return "\n".join(lines) + "\n"

        code_with_input = remove_last_line(raw_code) + "\n" + code_in_markdown
        llm_code = code_with_input if is_syntax_correct(code_with_input) else code_in_markdown

        # Drop import lines before rebuilding the executable test script.
        llm_code = "\n".join(line for line in llm_code.split("\n") if "import" not in line)
        final_code = self._new_2_old(llm_code)
        check_function = instance.test_code()
        test_code = (
            f"# Solution\n"
            f"import numpy\n"
            f"import numpy as np\n"
            f"import pandas\n"
            f"import pandas as pd\n"
            f"from pandas import *\n"
            f"{final_code}\n"
            f"# check function\n"
            f"{check_function}\n"
            f"# run check\n"
            f"#check()"
        )

        # Some test cases pass the generated function into check(candidate).
        if "candidate" in instance.test_code():
            candidate_name = self._extractName(instance.input_code())
            test_code += f"\ncandidate={candidate_name}\ncheck(candidate)\n"
        else:
            test_code += "\ncheck()\n"

        return test_code

    def _extract_description(self, description):
        if "):" in description:
            cleaned_description = description.split("):", 1)[1]
            if "=" in cleaned_description or "*" in cleaned_description or "]" in cleaned_description:
                cleaned_description = cleaned_description.split(") ", 1)[1]
        else:
            cleaned_description = description.split(") ", 1)[1]
        return cleaned_description.strip()

    def _extractName(self, text):
        pattern = r"def\s+(\w+)\("
        matches = re.findall(pattern, text)
        for match in matches:
            return match
        return None

    def _new_2_old(self, code):
        keywords = dict(self.keyword_mapping)
        reversed_keywords = {new_name: old_name for old_name, new_name in keywords.items()}

        pattern = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b")
        all_keywords = [
            match for match in pattern.finditer(code) if match.group() in keywords.values()
        ]

        while all_keywords:
            match = all_keywords[0]
            begin = match.start()
            end = match.end()
            code = code[:begin] + reversed_keywords[match.group()] + code[end:]
            all_keywords = [
                match for match in pattern.finditer(code) if match.group() in keywords.values()
            ]
        return code

    def _old_2_new(self, code):
        keywords = dict(self.keyword_mapping)
        pattern = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b")
        all_keywords = [match for match in pattern.finditer(code) if match.group() in keywords]

        while all_keywords:
            match = all_keywords[0]
            begin = match.start()
            end = match.end()
            code = code[:begin] + keywords[match.group()] + code[end:]
            all_keywords = [match for match in pattern.finditer(code) if match.group() in keywords]
        return code


class BeatNum_API_Document:
    def __init__(self, doc):
        self.doc = doc

    def api_name(self):
        return self.doc["name"]

    def old_name(self):
        return self.doc["old_name"]

    def api_paramters(self):
        return self.doc["signature"]

    def api_description(self):
        return self.doc["description"]

    def api_module_path(self):
        return self.doc["module_path"]


class BeatNum_Dataset_Instance:
    def __init__(self, ins):
        self.ins = ins
        self.prompt_apis = []

        lines = ins["prompt"].split("\n")
        end_line_index = -1
        for line_index, line in enumerate(lines):
            if line.startswith("# [end]"):
                end_line_index = line_index

        for line_index, line in enumerate(lines):
            if line.startswith("# [start]"):
                continue
            if line_index < end_line_index and line.startswith("#") and "(" in line and ")" in line:
                function_name = line.replace("#", "").split("(", 1)[0].strip()
                self.prompt_apis.append(function_name)

        comment_lines = lambda chunks: "\n".join(
            line.replace("#", "").strip() for line in chunks if line.strip().startswith("#")
        )
        self.user_query = comment_lines(self.ins["prompt"].split("\n")[end_line_index + 1 :])
        if not self.user_query:
            self.user_query = "\n".join(self.ins["prompt"].split("\n")[end_line_index + 1 :])

        self._solutions = ins["canonical_solution"]
        self.used_apis = []
        for solution in self._solutions:
            self.used_apis += get_attributes(solution, [])
        self.max_apis = max(len(get_attributes(solution, [])) for solution in self._solutions)

    def test_code(self):
        return self.ins["test"]

    def if_multistep(self):
        return self.max_apis > 1

    def input_code(self):
        return self.ins["prompt"]

    def task_id(self):
        return self.ins["task_id"]

    def if_contain_api(self, api):
        return api.api_name() in self.prompt_apis

    def solutions(self):
        return self.ins["canonical_solution"]

    def nl_user_query(self):
        return self.user_query

    def complete_user_input(self):
        api_comment_pattern = r"# \[start\]\n.*?# \[end\]\n"
        pure_input = re.sub(api_comment_pattern, "", self.ins["prompt"], flags=re.DOTALL)

        result_var = pure_input.split("\n")[-1].replace(" =", "")
        if not result_var.strip():
            return """```py
{user_query}
```""".format(
                user_query=pure_input,
                assign_instrction=result_var,
            )
        return """```py
{user_query}
#assign the result to `{assign_instrction}`
```""".format(
            user_query=pure_input,
            assign_instrction=result_var,
        )

