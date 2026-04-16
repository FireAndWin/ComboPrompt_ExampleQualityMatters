import concurrent.futures
from tqdm import tqdm
from zhipuai import ZhipuAI


class LLM_ZhiPuAI:
    api_key = ""
    model_name = "glm-4"

    def __init__(self, temperature=0.9, top_p=0.7):
        self.client = ZhipuAI(api_key=self.api_key)
        self.temperature = temperature
        self.top_p = top_p

    def __call__(self, prompt: str, temperature=0.9, top_p=0.7) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt},],
            temperature=temperature,
            top_p=top_p,
        )
        return response.choices[0].message.content

    def llm_request(self, task, temperature=0.9, top_p=0.7):
        task_id = task[0]
        prompt = task[1]
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt},],
            temperature=temperature,
            top_p=top_p,
        )
        data = response.choices[0].message.content
        return [task_id, data]

    def submit_tasklist(self, task_list, max_workers=20):
        result_dic = {}

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_list = [executor.submit(self.llm_request, task) for task in task_list]
            for future in tqdm(concurrent.futures.as_completed(future_list), total=len(future_list)):
                task_id, llm_output = future.result()
                result_dic[task_id] = llm_output
        return result_dic

    def submit_tasklist_multiTurn(self, task_list, max_workers=20):
        result_dic = {}
        for t in task_list:
            result_dic[t[0]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_list = [executor.submit(self.llm_request, task) for task in task_list]
            for future in tqdm(concurrent.futures.as_completed(future_list), total=len(task_list)):
                task_id, llm_output = future.result()
                result_dic[task_id].append(llm_output)
        return result_dic
