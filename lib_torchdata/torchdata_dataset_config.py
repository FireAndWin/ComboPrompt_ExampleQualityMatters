import json

from utils.api_tools import get_attributes
from utils.output_parser import is_syntax_correct, parse_llm_output

class Torchdata_Dataset_Instance:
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
        return result or self.ins["comment"]

    def complete_user_input(self):
        result_var = self.ins["prompt"].split("\n")[-1].replace(" =", "").strip()
        if not result_var:
            return f"```py\n{self.ins['prompt']}\n```"

        return f"""```py
{self.ins['prompt']}
# Assign the result to `{result_var}`
```"""


class Torchdata_API_Document:
    def __init__(self, doc):
        self.doc = doc

    def api_name(self):
        return self.doc["names"][0]

    def api_parameters(self):
        return self.doc["param_str"]

    def api_description(self):
        return self.doc["pure_description"]

    def api_module_path(self):
        return self.doc["module_path"]

    def alternative_names(self):
        return self.doc["names"][1:]

    def example_code(self):
        return self.doc.get("example", "")


class TorchdataDataSetConfig:
    def __init__(self):
        self.lib_name = "torchdata"
        self.docs_path = r"./lib_torchdata/s44_torchdata_doc_golden.json"
        self.dataset_path = r"./lib_torchdata/s18_torchdata_dataset_golden.json"
        self.dataset = self.get_dataset()
        self.docs = self.get_doc()

    def get_dataset(self):
        with open(self.dataset_path, "r") as file:
            return [Torchdata_Dataset_Instance(ins) for ins in json.load(file)]

    def get_doc(self):
        with open(self.docs_path, "r") as file:
            return [Torchdata_API_Document(doc) for doc in json.load(file)]

    def get_api_names(self):
        return [doc.api_name() for doc in self.docs]

    def is_multi_steps(self, task_id):
        for ins in self.dataset:
            if ins.task_id() == task_id:
                return ins.if_multistep()
        return False

    def get_solutions(self, task_id):
        for ins in self.dataset:
            if ins.task_id() == task_id:
                return ins.solutions()
        return []

    def build_test_code(self, task_id, llm_code):
        instance = None
        for dataset_instance in self.dataset:
            if dataset_instance.task_id() == task_id:
                instance = dataset_instance
                break
        else:
            return ""

        code_in_mkd = parse_llm_output(llm_code)
        raw_code = instance.input_code().strip()

        def remove_imports(code):
            return "\n".join(line for line in code.split("\n") if "import" not in line)

        def merge_code(base, addition):
            base_lines = base.split("\n")[:-1]
            return "\n".join(base_lines) + "\n" + addition

        code_with_input = merge_code(raw_code, code_in_mkd)
        code_with_input = code_with_input if is_syntax_correct(code_with_input) else code_in_mkd
        final_code = remove_imports(code_with_input)

        test_template = f"""import torchdata
from torchdata.datapipes.map import *
from torchdata.datapipes.iter import *


{final_code}

# Test cases
{instance.test_code()}
check()
"""
        return test_template