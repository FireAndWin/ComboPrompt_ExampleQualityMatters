import concurrent.futures
from tqdm import tqdm

from openai import OpenAI


class LLM_GPT3_5:
    model_name = "gpt-3.5-turbo-1106"

    def __init__(
        self,
        temperature=0.4,
    ):
        self.temperature = temperature
        self.client = OpenAI(
            api_key="",
            base_url="",
        )

    def __call__(
        self,
        prompt: str,
        temperature=0.4,
    ) -> str:
        messages = [{"role": "user", "content": prompt}]
        response = self.client.chat.completions.create(
            model="gpt-3.5-turbo-1106",
            messages=messages,
            temperature=temperature,
        )
        return response.choices[0].message.content

    def llm_request(
        self,
        task,
        temperature=0.4,
    ):
        task_id = task[0]
        prompt = task[1]
        all_data = self.__call__(prompt, temperature)

        return [
            task_id,
            all_data,
        ]

    def submit_tasklist(
        self,
        task_list,
        max_workers=20,
    ):
        result_dic = {}

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_list = [
                executor.submit(
                    self.llm_request,
                    task,
                )
                for task in task_list
            ]

            for future in tqdm(concurrent.futures.as_completed(future_list)):
                task_id, llm_output = future.result()
                result_dic[task_id] = llm_output
        return result_dic