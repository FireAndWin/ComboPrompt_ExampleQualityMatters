from collections import Counter
import datetime
import os
import sys

import numpy as np

from utils.api_tools import code_lines, get_attributes
from utils.output_parser import load_json_files, parse_llm_output

sys.path.append('../')
from evaluation.pass_k_utils import compute_metrics_from_results


def get_output_metrics(output_dir, lib_config):
    """Aggregate evaluation outputs and write a Markdown metrics summary."""

    all_results = load_json_files(f"{output_dir}/evaluation_output")
    all_results = [result for result in all_results if len(result) != 0]

    k_list = [1, 5, 10]
    task_results = {}
    for results in all_results:
        for task in results:
            task_id = task["task_id"]
            if task_id not in task_results:
                task_results[task_id] = [int(task["Result"])]
            else:
                task_results[task_id].append(int(task["Result"]))

    passk_results = compute_metrics_from_results(task_results, k_list)

    round_accuracies = []
    for results in all_results:
        pass_task_ids = []
        for task in results:
            task_id = task["task_id"]
            if task["Result"]:
                if task_id not in pass_task_ids:
                    pass_task_ids.append(task_id)
        round_accuracies.append(
            f"{len(pass_task_ids)}/{len(results)},{len(pass_task_ids)/len(results):.3f}"
        )

    all_codes = []
    for results in all_results:
        for task in results:
            llm_output = task["llm_output"]
            code = parse_llm_output(llm_output)
            all_codes.append(code)

    api_counts = [len(get_attributes(code, [])) for code in all_codes]
    mean_api_count = np.mean(api_counts)

    loc_counts = [len(code_lines(code).split("\n")) for code in all_codes]
    mean_loc_count = np.mean(loc_counts)

    tasks_pass1 = passk_results["detail"]

    singlesteps = []
    multisteps = []
    for task_id, pass1 in tasks_pass1["pass@1"].items():
        if lib_config.is_multi_steps(task_id):
            multisteps.append(pass1)
        else:
            singlesteps.append(pass1)

    singlestep_pass1 = np.mean(singlesteps)
    multistep_pass1 = np.mean(multisteps)

    def compare_recall(predict_step, label_step):
        set1 = set(predict_step)
        set2 = set(label_step)
        return len(set1 & set2) / len(label_step)

    def compare_accuracy(predict_step, label_step):
        if len(predict_step) == 0:
            return 0
        set1 = set(predict_step)
        set2 = set(label_step)
        return len(set1 & set2) / len(predict_step)

    api_recall_rates = []
    api_accuracy_rates = []
    for results in all_results:
        for task in results:
            llm_output = task["llm_output"]
            llm_code = parse_llm_output(llm_output)
            solutions = lib_config.get_solutions(task["task_id"])
            if solutions is None:
                continue
            solutions_api = [get_attributes(code, []) for code in solutions if len(get_attributes(code, [])) > 0]
            if not solutions_api:
                continue

            choose_rate = max(
                [compare_recall(get_attributes(llm_code, []), solution_api) for solution_api in solutions_api]
            )
            api_recall_rates.append(choose_rate)

            accuracy_rate = max(
                [compare_accuracy(get_attributes(llm_code, []), solution_api) for solution_api in solutions_api]
            )
            api_accuracy_rates.append(accuracy_rate)

    mean_api_recall_rate = np.mean(api_recall_rates)
    mean_api_accuracy_rate = np.mean(api_accuracy_rates)

    mean_api_choose_rate = 0
    if mean_api_recall_rate + mean_api_accuracy_rate != 0:
        mean_api_choose_rate = (
            2
            * mean_api_recall_rate
            * mean_api_accuracy_rate
            / (mean_api_recall_rate + mean_api_accuracy_rate)
        )

    code_basic_rightness = []
    for results in all_results:
        for task in results:
            if task["Result"]:
                code_basic_rightness.append(1)
            else:
                if task["error"] == "AssertionError()":
                    code_basic_rightness.append(1)
                else:
                    code_basic_rightness.append(0)

    mean_code_basic_rightness = np.mean(code_basic_rightness)

    error_types = []
    for results in all_results:
        for task in results:
            if not task["Result"] and task["error"] is not None:
                error_types.append(task["error"])
    error_types = [error.split("(")[0] for error in error_types]
    error_counts = Counter(error_types)
    error_counts = sorted(error_counts.items(), key=lambda x: x[0])
    error_counts_dict = dict(error_counts)

    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    last_folder = os.path.basename(os.path.normpath(output_dir))

    if "pass@5" not in passk_results:
        passk_results["pass@5"] = "Nan"
    else:
        passk_results["pass@5"] = f"{passk_results['pass@5'] * 100:.3f}"

    if "pass@10" not in passk_results:
        passk_results["pass@10"] = "Nan"
    else:
        passk_results["pass@10"] = f"{passk_results['pass@10'] * 100:.3f}"

    markdown_content = "| Metric | Value |\n| --- | --- |\n"
    markdown_content += f"| Output rounds | {len(all_results)} |\n"
    markdown_content += f"| Folder name | {last_folder} |\n"
    markdown_content += f"| pass@1 | {passk_results['pass@1'] * 100:.3f} |\n"
    markdown_content += f"| pass@5 | {passk_results['pass@5']} |\n"
    markdown_content += f"| pass@10 | {passk_results['pass@10']} |\n"
    markdown_content += f"| Mean API count | {mean_api_count:.3f} |\n"
    markdown_content += f"| Mean LOC | {mean_loc_count:.3f} |\n"
    markdown_content += f"| Mean pass rate of single-step tasks ({len(singlesteps)}) | {singlestep_pass1:.3f} |\n"
    markdown_content += f"| Mean pass rate of multi-step tasks ({len(multisteps)}) | {multistep_pass1:.3f} |\n"
    markdown_content += f"| Mean API selection F1 | {mean_api_choose_rate:.3f} |\n"
    markdown_content += f"| Mean API selection recall | {mean_api_recall_rate:.3f} |\n"
    markdown_content += f"| Mean API selection precision | {mean_api_accuracy_rate:.3f} |\n"
    markdown_content += f"| Mean syntax correctness | {mean_code_basic_rightness:.3f} |\n"
    markdown_content += f"| Generated at | {current_time} |\n"
    for i, accuracy in enumerate(round_accuracies):
        markdown_content += f"| Accuracy of round {i} | {accuracy} |\n"

    markdown_content += "\n| Error Type | Count |\n| --- | --- |\n"
    for error_type, count in error_counts_dict.items():
        markdown_content += f"| {error_type} | {count} |\n"
    print(markdown_content)

    output_path = os.path.join(output_dir, "evaluation_output", "metrics.md")
    with open(output_path, "w") as f:
        f.write(markdown_content)

    print(f"Metrics saved to {output_path}")