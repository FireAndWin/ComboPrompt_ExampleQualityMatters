import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from tqdm import tqdm

from utils.output_parser import get_json_files

sys.path.append("../")


def _temp_run(task_id, code, result, metadata_list, timeout):
    """Execute code and store its pass/fail metadata in shared lists."""

    try:
        namespace = {"np": np, "pd": pd}
        exec(code, namespace)
        res = True
        metadata = {"task_id": task_id, "error": None, "error_code": 0, "error_message": "Success"}
    except Exception as exc:
        res = False
        metadata = {
            "task_id": task_id,
            "error": repr(exc),
            "error_code": -1,
            "error_message": "ExecutionError",
        }

    result.append(res)
    metadata_list.append(metadata)


def check_correctness(task_id, code, timeout):
    """Run code in a subprocess and terminate it on timeout."""

    manager = multiprocessing.Manager()
    result = manager.list()
    metadata_list = manager.list()
    process = multiprocessing.Process(
        target=_temp_run,
        args=(task_id, code, result, metadata_list, timeout),
    )
    process.start()
    process.join(timeout=timeout + 5)

    if process.is_alive():
        process.kill()

    if not result:
        result.append(False)
        metadata_list.append(
            {
                "task_id": task_id,
                "error": "Timeout",
                "error_code": -2,
                "error_message": "ExecutionTimeout",
            }
        )

    return result[0], metadata_list[0]


def evaluate_generations_by_problem(args):
    """Evaluate a single `(task_id, code, timeout)` tuple."""

    task_id, code, timeout = args
    return check_correctness(task_id, code, timeout=timeout)


def evaluate_generations(
    code_list: list[tuple[str, str]],
    timeout=8,
    num_process_evaluate=10,
    debug=False,
):
    """Evaluate generated programs in parallel and preserve input order."""

    inputs = [
        [(task_id, code, timeout), index]
        for index, (task_id, code) in enumerate(code_list)
    ]

    with tqdm(total=len(inputs)) as pbar:
        with ProcessPoolExecutor(
            max_workers=1 if debug else num_process_evaluate
        ) as executor:
            futures = {
                executor.submit(evaluate_generations_by_problem, arg): index
                for arg, index in inputs
            }

            results = {}
            metadata = {}
            for future in as_completed(futures):
                index = futures[future]
                results[index], metadata[index] = future.result()
                pbar.update(1)

    assert len(results) == len(
        inputs
    ), f"results = {len(results)} inputs = {len(inputs)} {results=}"

    final_results = {}
    final_metadata = {}
    for index, (task_id, _) in enumerate(code_list):
        final_results[task_id] = results[index]
        final_metadata[task_id] = metadata[index]

    return final_results, final_metadata


def run_evaluation(llm_output_path, lib_config, timeout=6, num_process_evaluate=10, debug=False):
    """Evaluate saved LLM outputs and write structured JSON reports."""

    output_list = get_json_files(llm_output_path)
    print(f"Output file count: {len(output_list)}")
    print(f"Output directory: {llm_output_path}")
    print(f"Answers in first file: {len(output_list[0])}")

    for i, current_output in enumerate(output_list):
        code_list = []
        for task_id, llm_output in current_output.items():
            code_list.append((task_id, lib_config.build_test_code(task_id, llm_output)))

        results, metadata = evaluate_generations(
            code_list,
            timeout=timeout,
            num_process_evaluate=num_process_evaluate,
            debug=debug,
        )

        output = []
        for task_id, code in code_list:
            output.append(
                {
                    "task_id": task_id,
                    "full_code": code,
                    "llm_output": current_output[task_id],
                    "Result": results[task_id],
                    "metadata": str(metadata[task_id]),
                    "error": metadata[task_id]["error"],
                }
            )

        output_dir = f"{llm_output_path}/evaluation_output"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        output_path = os.path.join(output_dir, f"output_{i}.json")
        try:
            with open(output_path, "w") as file:
                json.dump(output, file, indent=4)
            print(f"Output saved to {output_path}")
        except Exception as exc:
            print(f"Error saving output to {output_path}: {exc}")

    return output