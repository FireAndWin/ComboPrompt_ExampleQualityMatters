import concurrent.futures
from tqdm import tqdm

from openai import OpenAI

class LLM_DeepSeek:
    model_name = "deepseek-r1"

    def __init__(
        self,
        temperature=0.4,
        model_name="deepseek-r1",
    ):
        self.temperature = temperature
        self.client = OpenAI(
            api_key="",
            base_url="",
        )
        self.model_name = model_name

    def __call__(
        self,
        prompt: str,
        temperature=0.4,
        task_id: str = None,
    ) -> str:
        messages = [{"role": "user", "content": prompt}]
        completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=temperature,
            stream=True,
        )
        full_content = ""
        for chunk in completion:
            if chunk.choices:
                full_content += chunk.choices[0].delta.content or ""
        return full_content

    def llm_request(
        self,
        task,
        temperature=0.4,
    ):
        task_id = task[0]
        prompt = task[1]
        all_data = self.__call__(prompt, temperature, task_id)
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