import argparse
from lib_monkey.monkey_dataset_config import MonkeyDataSetConfig
from lib_monkey.prompt_builder import build_prompts_for_monkey
from lib_beatnum.beatnum_dataset_config import BeatNumDataSetConfig
from lib_beatnum.prompt_builder import build_prompts_for_beatnum
from lib_torchdata.prompt_builder import build_prompts_for_torchdata
from lib_torchdata.torchdata_dataset_config import TorchdataDataSetConfig
from utils.api_tools import *
from evaluation.python_evaluation import run_evaluation
from evaluation.metrics_analysis import get_output_metrics
from utils.llm_openai import LLM_GPT3_5
from utils.llm_zhipuai import LLM_ZhiPuAI
from utils.llm_ds import LLM_DeepSeek
from tqdm import tqdm
import uuid
import time
import os

import json
import sys
sys.path.append('../')


def python_code_generation_eval(
    pass_k=5,
    model_name="deepseek-r1",
    max_workers=15,
    example_name="doc_examples",
    dataset_name="torchdata",
    temperature=0.8,
    Top_N=8,
    Add_Comment=True,
    Refresh_ExpSimilarity=False,
    rank_tier=5,
    EXPs_PER_API=2,
    rank_by="noa",
):
    example_path = f"./examples/{dataset_name}/{example_name}.json"

    lib_config = None
    prompts = {}
    used_example = {}

    if dataset_name == 'monkey':
        lib_config = MonkeyDataSetConfig()
        prompts, used_example = build_prompts_for_monkey(
            lib_config=lib_config,
            example_path=example_path,
            EXPs_PER_API=EXPs_PER_API,
            rank_tier=rank_tier,
            rank_by=rank_by)

    elif dataset_name == 'beatnum':
        lib_config = BeatNumDataSetConfig()
        prompts, used_example = build_prompts_for_beatnum(
            lib_config=lib_config,
            example_path=example_path,
            EXPs_PER_API=EXPs_PER_API,
            rank_tier=rank_tier,
            rank_by=rank_by)

    elif dataset_name == 'torchdata':
        lib_config = TorchdataDataSetConfig()
        prompts, used_example = build_prompts_for_torchdata(
            lib_config=lib_config,
            example_path=example_path,
            EXPs_PER_API=EXPs_PER_API,
            rank_tier=rank_tier,
            rank_by=rank_by)

    for k, v in prompts.items():
        print(k)
        print(v)
        print('-----------------------------------')

    apiNum_count = {}
    exp_count = 0
    for task_examples in used_example.values():
        for doc_examples in task_examples:
            for exp in doc_examples:
                api_num = len(exp['apis'])
                api_num = len(list(set(exp['apis'])))
                apiNum_count[api_num] = apiNum_count.get(api_num, 0) + 1
                exp_count += 1

    sorted_apiNum = sorted(apiNum_count.items(), key=lambda x: x[0])
    print(f'Total number of examples: {exp_count}')
    for num, exp_num in sorted_apiNum:
        print(
            f'api_count: {num}, example_count: {exp_num}, '
            f'ratio: {exp_num / exp_count * 100:.2f}%'
        )

    if "gpt" in model_name.lower():
        llm = LLM_GPT3_5(temperature)
        llm.model_name = model_name
    elif "deepseek" in model_name.lower():
        llm = LLM_DeepSeek(temperature=temperature, model_name=model_name)

    llm_output_dir = f'./output/{dataset_name}/{model_name}_{example_name}'
    if not os.path.exists(llm_output_dir):
        os.makedirs(llm_output_dir)

    prompt_res = {}
    predict_res_k = []

    for ik in range(pass_k):
        predict_res = {}
        task_list = []
        print(f'Pass {ik}:')
        for task_id, prompt in prompts.items():
            predict_res[task_id] = []
            prompt_res[task_id] = prompt
            task_list.append([task_id, prompt])
        predict_res = llm.submit_tasklist(task_list, max_workers=max_workers)
        print(f'Pass {ik} completed')
        predict_res_k.append(predict_res)

        json_files = [f for f in os.listdir(llm_output_dir) if f.endswith('.json')]
        time_str = time.strftime("%m%d-%H%M", time.localtime())
        llm_ouput_path_i = os.path.join(llm_output_dir, f'output_{len(json_files)+1}_{time_str}.json')
        with open(llm_ouput_path_i, 'w') as file:
            json.dump(predict_res, file)
        print('Saved results to:')
        print(llm_ouput_path_i)
    print('=========All tasks completed=========')
    # output = run_evaluation(llm_output_dir, lib_config)
    # output = get_output_metrics(llm_output_dir, lib_config)
    # print(f"output: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Python Code Generation Evaluation')
    parser.add_argument('--pass_k', type=int, default=10, help='Number of passes')
    parser.add_argument('--model_name', type=str, default="deepseek-r1", help='Model name')
    parser.add_argument('--max_workers', type=int, default=15, help='Maximum number of workers')
    parser.add_argument('--example_name', type=str, default="doc_examples", help='Example name')
    parser.add_argument('--dataset_name', type=str, default="torchdata", help='Dataset name')
    parser.add_argument('--temperature', type=float, default=0.4, help='Temperature')
    parser.add_argument('--Top_N', type=int, default=8, help='Top_N')
    parser.add_argument('--Add_Comment', type=bool, default=True, help='Add Comment')
    parser.add_argument('--Refresh_ExpSimilarity', type=bool, default=False, help='Refresh ExpSimilarity')
    parser.add_argument('--rank_tier', type=int, default=5, help='Rank Tier')
    parser.add_argument('--EXPs_PER_API', type=int, default=2, help='EXPs PER API')
    parser.add_argument('--rank_by', type=str, default="noa", help='Rank By')

    args = parser.parse_args()

    python_code_generation_eval(
        pass_k=args.pass_k,
        model_name=args.model_name,
        max_workers=args.max_workers,
        example_name=args.example_name,
        dataset_name=args.dataset_name,
        temperature=args.temperature,
        Top_N=args.Top_N,
        Add_Comment=args.Add_Comment,
        Refresh_ExpSimilarity=args.Refresh_ExpSimilarity,
        rank_tier=args.rank_tier,
        EXPs_PER_API=args.EXPs_PER_API,
        rank_by=args.rank_by
    )
