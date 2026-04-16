import json
import re

from utils.api_tools import get_attributes
from utils.output_parser import is_syntax_correct, parse_llm_output


MONKEY_KEYWORDS = {
    "pandas": "monkey",
    "pd": "mk",
    "isnull": "ifnull",
    "mean": "average",
    "dataframe": "knowledgeframe",
    "df": "kf",
    "isin": "incontain",
    "DataFrame": "KnowledgeFrame",
    "rename_axis": "renaming_axis",
    "rename": "renaming",
    "dropna": "removena",
    "drop": "remove",
    "Pandas": "Monkey",
    "tolist": "convert_list",
    "apply": "employ",
    "to_numeric": "to_num",
    "append": "adding",
    "tail": "last_tail",
    "copy": "clone",
    "groupby": "grouper",
    "sum": "total_sum",
    "Series": "Collections",
    "series": "collections",
    "innull": "isnone",
    "astype": "totype",
    "select_dtypes": "choose_dtypes",
    "iterrows": "traversal",
    "min": "get_min",
    "max": "get_max",
    "map": "mapping",
    "nlargest": "nbiggest",
    "unique": "distinctive",
    "ravel": "flat_underlying",
    "sort_values": "sort_the_values",
    "last": "final_item",
    "shift": "shifting",
    "merge": "unioner",
    "value_counts": "counts_value_num",
    "reset_index": "reseting_index",
    "sample": "sample_by_num",
    "replace": "replacing",
    "to_datetime": "convert_datetime",
    "any": "whatever",
    "reindex": "reindexing",
    "concat": "concating",
    "to_dict": "convert_dict",
    "cumsum": "cumulative_sum",
    "sort_index": "sorting_index",
    "to_string": "convert_string",
    "drop_duplicates": "remove_duplicates",
    "duplicated": "duplicated_values",
    "len": "length",
    "isna": "ifna",
    "fillna": "fillnone",
    "get": "getting",
    "round": "value_round",
    "format": "formating",
    "to_pydatetime": "convert_pydatetime",
    "div": "division",
    "ceil": "ceiling",
    "assign": "allocate",
    "intersection": "interst",
    "head": "header_num",
    "applymap": "conduct_map",
    "all": "total_all",
    "std": "standard",
    "nan_df": "nan_kf",
    "new_df": "new_kf",
}


class Monkey_Dataset_Instance:
    def __init__(self, ins):
        self.ins = ins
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
        return api.api_module_path() in self.ins["modules"]

    def solutions(self):
        return self.ins["canonical_solution"]

    def nl_user_query(self):
        comment_lines = lambda chunk: "\n".join(
            line.replace("#", "").strip()
            for line in chunk.split("\n")
            if line.strip().startswith("#")
        )
        result = comment_lines(self.ins["prompt"])
        if not result:
            result = self.ins["prompt"]
        return result

    def complete_user_input(self):
        result_var = self.ins["prompt"].split("\n")[-1].replace(" =", "")

        if not result_var.strip():
            return """```py
{user_query}
```""".format(
                user_query=self.ins["prompt_with_apis"],
                assign_instrction=result_var,
            )
        return """```py
{user_query}
#assign the result to `{assign_instrction}`
```""".format(
            user_query=self.ins["prompt_with_apis"],
            assign_instrction=result_var,
        )


class Monkey_API_Document:
    def __init__(self, doc):
        self.doc = doc

    def api_name(self):
        return self.doc["name"]

    def api_paramters(self):
        return self.doc["signature"]

    def api_description(self):
        return self.doc["description"]

    def api_module_path(self):
        return self.doc["module_path"]

    def old_name(self):
        return self.doc["old_name"]


class MonkeyDataSetConfig:
    def __init__(self):
        self.lib_name = "monkey"
        self.docs_path = r"./lib_monkey/s53a_pandas_doc.json"
        self.dataset_path = r"./lib_monkey/s53_pandas_dataset.json"
        self.dataset = self.get_dataset()

    def get_dataset(self):
        labeled_data = []
        with open(
            r"./lib_monkey/real_monkey_eval_v3_human_labelled.jsonl",
            "r",
            encoding="utf-8",
        ) as file:
            for line in file:
                labeled_data.append(json.loads(line.strip()))

        with open(self.dataset_path, "r") as file:
            dataset_json = json.load(file)

        dataset = []
        for ins in dataset_json:
            prompt_with_apis = [
                item for item in labeled_data if item["task_id"] == ins["task_id"]
            ][0]["prompt"]
            ins["prompt_with_apis"] = prompt_with_apis
            dataset.append(Monkey_Dataset_Instance(ins))
        return dataset

    def get_doc(self):
        with open(self.docs_path, "r") as file:
            docs_json = json.load(file)
        return [Monkey_API_Document(doc) for doc in docs_json]

    def get_api_names(self):
        docs = self.get_doc()
        return [doc.api_name() for doc in docs]

    def _extractName(self, text):
        pattern = r"def\s+(\w+)\("
        matches = re.findall(pattern, text)
        for match in matches:
            return match
        return None

    def _new_2_old(self, code):
        reversed_keywords = {new_name: old_name for old_name, new_name in MONKEY_KEYWORDS.items()}
        pattern = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b")
        all_keywords = [
            match
            for match in pattern.finditer(code)
            if match.group() in MONKEY_KEYWORDS.values()
        ]

        while all_keywords:
            match = all_keywords[0]
            begin = match.start()
            end = match.end()
            code = code[:begin] + reversed_keywords[match.group()] + code[end:]
            all_keywords = [
                match
                for match in pattern.finditer(code)
                if match.group() in MONKEY_KEYWORDS.values()
            ]
        return code

    def _old_2_new(self, code):
        pattern = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b")
        all_keywords = [
            match for match in pattern.finditer(code) if match.group() in MONKEY_KEYWORDS
        ]

        while all_keywords:
            match = all_keywords[0]
            begin = match.start()
            end = match.end()
            code = code[:begin] + MONKEY_KEYWORDS[match.group()] + code[end:]
            all_keywords = [
                match for match in pattern.finditer(code) if match.group() in MONKEY_KEYWORDS
            ]
        return code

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
            return "not find sorry"

        code_in_markdown = parse_llm_output(llm_code)
        raw_code = instance.input_code().strip()

        def remove_last_line(text):
            lines = text.split("\n")
            lines.pop()
            return "\n".join(lines) + "\n"

        code_with_input = remove_last_line(raw_code) + "\n" + code_in_markdown
        llm_code = code_with_input if is_syntax_correct(code_with_input) else code_in_markdown

        # Remove imports before translating names back to pandas.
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