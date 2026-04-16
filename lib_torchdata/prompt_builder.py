import json
import random

from utils.api_tools import get_attributes
from utils.dense_retriever import Example_Encoder

def build_rank_2_exp(example_path):
    rank_by = "noa"
    rank_2_exp = {}

    with open(example_path, "r") as file:
        all_examples = json.load(file)

    for exp in all_examples:
        if rank_by == "noa":
            api_set = list(set(get_attributes(exp["chunk"])))
            api_num = len(api_set)
            exp["apis"] = api_set
            if "task_id" not in exp:
                exp["task_id"] = "not_found"
            rank_2_exp[api_num] = rank_2_exp.get(api_num, [])
            rank_2_exp[api_num].append(exp)

    for i in range(1, 10):
        if i not in rank_2_exp:
            rank_2_exp[i] = []

    sorted_api_num_2_exp = sorted(rank_2_exp.items(), key=lambda item: item[0])
    print("# -------------- example overview-------------------")
    for num, exps in sorted_api_num_2_exp:
        print(f"{rank_by}:{num},exp_num:{len(exps)}")
    return rank_2_exp


def build_api_prompt(doc, ins, EXPs_PER_API=1, rank_2_exp=None, rank_tier=1):
    api = doc.doc
    api_prompt_template = """<api>
API class Name: {api_signature}
({import_expression})
API Paramters: ({api_paramters})
API Description: {api_description}
(functional name: ``{api_methodName}``)
API Examples:
{api_examples}
"""
    api_method_name = None
    for a in api["names"]:
        if a[0].islower():
            api_method_name = a

    variables = {
            "api_signature": api["module_path"].split(".")[-1],
            "import_expression": (
                f"from {'.'.join(api['module_path'].split('.')[:-1])} "
                f"import {api['module_path'].split('.')[-1]}"
            ),
            "api_paramters": api["simple_param_str"],
            "api_description": api["simple_description"].strip(),
            "api_examples": "\n----\n".join(
                [
                    exp["annotated_chunk"]
                    for exp in get_examples_by_API_name(
                        doc.api_name(),
                        ins.task_id(),
                        EXPs_PER_API,
                        rank_2_exp,
                        rank_tier,
                    )
                ]
            ),
            "api_methodName": api_method_name,
        }
    api_prompt = api_prompt_template.format(**variables)
    return api_prompt


def get_examples_by_API_name(api, task_id, EXPs_PER_API=1, rank_2_exp=None, rank_tier=1):
    candidate_exps = []
    api_num_2_exp = rank_2_exp
    exp_api_num = rank_tier

    # Prefer examples with the requested API count, then widen the search range.
    if len(candidate_exps) < EXPs_PER_API:
        current_api_num = exp_api_num
        while (
            len(candidate_exps) < EXPs_PER_API
            and current_api_num >= 1
            and current_api_num in api_num_2_exp
        ):
            candidate_exps.extend(
                [
                    exp
                    for exp in api_num_2_exp[current_api_num]
                    if api in exp["apis"] and exp["task_id"] != task_id
                ]
            )
            current_api_num -= 1

    if len(candidate_exps) < EXPs_PER_API:
        current_api_num = exp_api_num
        while (
            len(candidate_exps) < EXPs_PER_API
            and current_api_num >= 1
            and current_api_num in api_num_2_exp
        ):
            candidate_exps.extend(
                [
                    exp
                    for exp in api_num_2_exp[current_api_num]
                    if api in exp["apis"] and exp["task_id"] != task_id
                ]
            )
            current_api_num += 1

    if exp_api_num == 1 and len(candidate_exps) < EXPs_PER_API:
        candidate_exps.extend(
            [
                exp
                for exp in api_num_2_exp[2]
                if api in exp["apis"] and exp["task_id"] != task_id
            ]
        )

    candidate_exps = [exp for exp in candidate_exps if exp["task_id"] != task_id]
    if not candidate_exps:
        return []

    final_exps = random.sample(candidate_exps, min(len(candidate_exps), EXPs_PER_API))
    return final_exps


def build_prompt(
    ins,
    expEncoder,
    docs,
    used_example,
    doc_number=4,
    EXPs_PER_API=1,
    rank_2_exp=None,
    rank_tier=1,
):
    final_prompt_template = """You are an API programming assistant to help me complete the following task:

Task description:
The user will enter the previous code and code requirement(in comment), as well as provide the API information to be used. 
You need to write the rest code using the provided API to complete the user's requirements.

Task instructions:
* First analyse the user requirement and API information, think about which API to use and how to use them;
* Analysis the reason for your API choice and parameter settings.
* Your output should by divided to two parts: Analysis and Rest code;
* You can proceed step by step, you are allowed to use multiple lines of code to gradually solve the task;
* Do not invent APIs, you can only use the ones provided by me;
* Not all the APIs provided will be used, and you need to select them based on the query.
* Finally, just output the remaining code. Do Not output test functions;

Begin!
The API information:
{api_info}

The inputed previous code and requirement:
{complete_user_query}

Just output Analysis and Rest code.
Answer:"""

    doc_semantic_similarity = lambda doc: expEncoder.get_semantic_similarity(
        ins.task_id(), doc.doc["doc_id"]
    )
    sorted_docs = sorted(docs, key=lambda doc: doc_semantic_similarity(doc), reverse=True)
    current_apis = list(filter(lambda doc: ins.if_contain_api(doc), docs))
    retrieved_docs = []

    for doc in current_apis:
        retrieved_docs.append(doc)

    for doc in sorted_docs:
        if len(retrieved_docs) >= doc_number:
            break
        contain = False
        name = doc.api_name()
        for cur_doc in retrieved_docs:
            if name == cur_doc.api_name():
                contain = True
                break
        if not contain:
            retrieved_docs.append(doc)

    apis = [
        build_api_prompt(doc, ins, EXPs_PER_API, rank_2_exp, rank_tier)
        for doc in retrieved_docs
    ]
    api_info = "\n".join(apis)

    old_query_lines = ins.complete_user_input().split("\n")
    new_query_lines = []
    add_flag = True
    for line in old_query_lines:
        if "[start]" in line:
            add_flag = False
            continue
        if "[end]" in line:
            add_flag = True
            continue
        if add_flag:
            new_query_lines.append(line)
    new_query = "\n".join(new_query_lines)

    public_examples = []
    for doc in retrieved_docs:
        public_examples.append(
            get_examples_by_API_name(
                doc.api_name(),
                task_id=ins.task_id(),
                EXPs_PER_API=EXPs_PER_API,
                rank_2_exp=rank_2_exp,
                rank_tier=rank_tier,
            )
        )
    used_example[ins.task_id()] = public_examples

    variables = {
        "api_info": api_info,
        "complete_user_query": new_query,
    }
    return final_prompt_template.format(**variables)


def build_prompts_for_torchdata(
    lib_config, example_path, EXPs_PER_API, rank_tier, rank_by="noa"
):
    """Build prompts for every instance in the TorchData dataset."""
    rank_2_exp = {}
    if "None.json" not in example_path:
        rank_2_exp = build_rank_2_exp(example_path)

    docs = lib_config.get_doc()
    dataset = lib_config.get_dataset()
    used_example = {}
    from tqdm import tqdm

    result_dict = {}

    expEncoder = Example_Encoder("torchdata_文档query相似度", dataset, docs, False)

    for ins in tqdm(dataset):
        prompt = build_prompt(
            ins, expEncoder, docs, used_example, 4, EXPs_PER_API, rank_2_exp, rank_tier
        )
        task_id = ins.task_id()
        result_dict[task_id] = prompt
    return result_dict, used_example