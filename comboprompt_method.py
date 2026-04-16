"""
ComboPrompt: A method for enhancing documentation examples
Organized according to three modules from the paper:
1. API Combination Search
2. Quality Verification
3. Code Style Refinement
"""

import json
import re
import random
from typing import List, Dict, Tuple, Optional, Any
from collections import defaultdict


# ==================== Data Loading Module ====================

class ExampleLoader:
    """Data loader for reading example data from JSON files, decoupled from codebase"""
    
    def __init__(self, doc_examples_path: str):
        """
        Initialize example loader
        
        Args:
            doc_examples_path: Path to documentation examples JSON file
        """
        self.doc_examples_path = doc_examples_path
    
    def load_json(self, file_path: str) -> List[Dict]:
        """Load JSON file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def load_all_examples(self) -> List[Dict]:
        """
        Load all examples
        
        Returns:
            List of all examples, each containing:
            - chunk: Code snippet
            - annotated_chunk: Annotation/description
            - source: Source ('doc')
            - task_id: Task ID
        """
        all_examples = []
        example_set = set()
        
        # Load documentation examples
        doc_examples = self.load_json(self.doc_examples_path)
        for exp in doc_examples:
            if exp.get('chunk') is None:
                continue
            exp['task_id'] = exp.get('task_id', 'doc__')
            exp['source'] = 'doc'
            if exp['chunk'] not in example_set:
                example_set.add(exp['chunk'])
                all_examples.append(exp)
        
        return all_examples


class APIDocumentLoader:
    """API document loader for loading API documentation information"""
    
    def __init__(self, api_docs_path: str):
        """
        Initialize API document loader
        
        Args:
            api_docs_path: Path to API documentation JSON file
        """
        self.api_docs_path = api_docs_path
    
    def load_json(self, file_path: str) -> List[Dict]:
        """Load JSON file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def load_api_docs(self) -> List[Dict]:
        """
        Load API documents
        
        Returns:
            List of API documents, each containing:
            - api_name: API name
            - api_description: API description
            - api_signature: API signature
        """
        return self.load_json(self.api_docs_path)


# ==================== Utility Functions Module ====================

class CodeUtils:
    """Code processing utility class"""
    
    @staticmethod
    def extract_api_calls(code: str) -> List[str]:
        """
        Extract all API calls from code
        
        Args:
            code: Code string
            
        Returns:
            List of API call names
        """
        pattern = re.compile(r'\b[a-zA-Z_][a-zA-Z0-9_]*\b')
        all_keywords = pattern.finditer(code)
        function_names = []
        last_name = ''
        
        for match in all_keywords:
            next_char = code[min(match.end(), len(code) - 1)]
            previous_char = code[max(match.start() - 1, 0)]
            # A name with a dot before and parenthesis after
            if previous_char == '.' and next_char == '(':
                function_names.append(match.group())
            last_name = match.group()
        
        return function_names
    
    @staticmethod
    def get_code_lines(code: str) -> str:
        """
        Get pure code lines (excluding comments)
        
        Args:
            code: Code string
            
        Returns:
            Code with comments removed
        """
        return '\n'.join([line for line in code.split('\n') 
                         if not line.strip().startswith('#')])
    
    @staticmethod
    def count_api_calls(code: str) -> int:
        """
        Count the number of API calls in code
        
        Args:
            code: Code string
            
        Returns:
            Number of API calls
        """
        return len(set(CodeUtils.extract_api_calls(code)))


# ==================== Module 1: API Combination Search ====================

class FunctionalGrouper:
    """Functional grouper: Group APIs by functionality"""
    
    def __init__(self, function_groups: Dict[str, List[str]], 
                 group_descriptions: Dict[str, str]):
        """
        Initialize functional grouper
        
        Args:
            function_groups: Function group dictionary, format: {group_name: [API_list]}
            group_descriptions: Function group description dictionary
        """
        self.function_groups = function_groups
        self.group_descriptions = group_descriptions
        self.api_to_group = {}
        # Build API to group mapping
        for group_name, apis in function_groups.items():
            for api in apis:
                self.api_to_group[api] = group_name
    
    def get_group_for_api(self, api: str) -> Optional[str]:
        """Get the functional group for an API"""
        return self.api_to_group.get(api)
    
    def get_all_groups(self) -> List[str]:
        """Get all functional group names"""
        return list(self.function_groups.keys())


class CrossFunctionalSampler:
    """Cross-functional sampler: Randomly select API examples from different functional groups"""
    
    def __init__(self, functional_grouper: FunctionalGrouper, 
                 examples_by_api: Dict[str, List[Dict]]):
        """
        Initialize cross-functional sampler
        
        Args:
            functional_grouper: Functional grouper
            examples_by_api: Dictionary of examples organized by API name
        """
        self.functional_grouper = functional_grouper
        self.examples_by_api = examples_by_api
    
    def sample_example_for_api(self, api: str, api_num_preference: int = 2) -> Optional[Dict]:
        """
        Sample an example for a specified API
        
        Args:
            api: API name
            api_num_preference: Preferred number of APIs (default 2)
            
        Returns:
            Example dictionary, or None if not found
        """
        if api not in self.examples_by_api:
            return None
        
        candidate_exps = []
        
        # First try to find from preferred API count upward
        current_api_num = api_num_preference
        # Calculate maximum API count
        max_api_num = 0
        for exp in self.examples_by_api[api]:
            if 'apis' in exp:
                api_count = len(exp['apis'])
            else:
                api_count = len(set(CodeUtils.extract_api_calls(exp['chunk'])))
            max_api_num = max(max_api_num, api_count)
        
        while current_api_num <= max_api_num:
            for exp in self.examples_by_api[api]:
                if 'apis' in exp:
                    api_count = len(exp['apis'])
                else:
                    api_count = len(set(CodeUtils.extract_api_calls(exp['chunk'])))
                if api_count == current_api_num:
                    candidate_exps.append(exp)
            if candidate_exps:
                break
            current_api_num += 1
        
        # If still not found, search downward
        if not candidate_exps:
            current_api_num = api_num_preference - 1
            while current_api_num >= 1:
                for exp in self.examples_by_api[api]:
                    if 'apis' in exp:
                        api_count = len(exp['apis'])
                    else:
                        api_count = len(set(CodeUtils.extract_api_calls(exp['chunk'])))
                    if api_count == current_api_num:
                        candidate_exps.append(exp)
                if candidate_exps:
                    break
                current_api_num -= 1
        
        if not candidate_exps:
            return None
        
        # Filter out examples containing 'Index' (optional)
        filtered = [exp for exp in candidate_exps if 'Index' not in exp['chunk']]
        if filtered:
            candidate_exps = filtered
        
        return random.choice(candidate_exps[:4])
    
    def sample_cross_functional_examples(self, num_groups: int = 2, 
                                         apis_per_group: int = 2) -> Tuple[str, List[Dict]]:
        """
        Sample examples across functional groups
        
        Args:
            num_groups: Number of functional groups to select (default 2)
            apis_per_group: Number of APIs to select per group (default 2)
            
        Returns:
            (Group info string, Example list)
        """
        all_groups = self.functional_grouper.get_all_groups()
        
        # Pure random selection of functional groups (removed trick part)
        selected_groups = random.sample(all_groups, min(num_groups, len(all_groups)))
        
        group_info_parts = []
        all_examples = []
        
        for group_name in selected_groups:
            group_apis = self.functional_grouper.function_groups[group_name]
            # Randomly select APIs
            selected_apis = random.sample(group_apis, min(apis_per_group, len(group_apis)))
            
            # Get examples for each API
            group_examples = []
            for api in selected_apis:
                exp = self.sample_example_for_api(api)
                if exp:
                    group_examples.append(exp)
            
            if group_examples:
                group_description = self.functional_grouper.group_descriptions.get(
                    group_name, f"Functions related to {group_name}")
                
                # Format example code
                example_strs = []
                for exp in group_examples:
                    annotated = exp.get('annotated_chunk', '').replace('\n', '')
                    code = exp.get('chunk', '')
                    example_strs.append(f"# {annotated}\n{code}")
                
                group_info_parts.append(
                    f"## Below are some API examples of \"{group_name}\": {group_description}\n"
                    f"## Some API examples in this group:\n"
                    f"{'---\n'.join(example_strs)}"
                )
                all_examples.extend(group_examples)
        
        final_group_info = "\n------\n".join(group_info_parts)
        return final_group_info, all_examples


class PromptBuilder:
    """Prompt builder: Build prompts for LLM combination"""
    
    def __init__(self, lib_name: str = "monkey", lib_description: str = ""):
        """
        Initialize prompt builder
        
        Args:
            lib_name: Library name
            lib_description: Library description
        """
        self.lib_name = lib_name
        self.lib_description = lib_description
    
    def build_api_info(self, api_doc: Dict) -> str:
        """
        Build API information string
        
        Args:
            api_doc: API document dictionary
            
        Returns:
            API information string
        """
        api_prompt = f'''<api>
API Name: {api_doc.get('api_signature', api_doc.get('api_name', ''))}
API Description: {api_doc.get('api_description', '')}
</api>'''
        return api_prompt
    
    def build_combination_prompt(self, target_api: str, api_info: str,
                                 target_example: Dict, candidate_examples: str) -> str:
        """
        Build API combination prompt
        
        Args:
            target_api: Target API name
            api_info: API information string
            target_example: Target example dictionary
            candidate_examples: Candidate examples string
            
        Returns:
            Complete prompt
        """
        target_code = target_example.get('chunk', '')
        target_annotated = target_example.get('annotated_chunk', '').replace('\n', '')
        
        base_prompt = f'''Your task is to combine and rewrite existing code to produce more complex code.

The code library I'm working with is {self.lib_name}, a Python data processing library.
To construct more complex code, you need to call {self.lib_name} APIs and combine them appropriately.

Combine API calls appropriately. Below is an introduction to the {self.lib_name} library:
{self.lib_description}

Task Begin!

The API that should be included in the resulting code snippet is {target_api}, info of target API `{target_api}`:
{api_info}

Below are some candidate code snippets,
These are example APIs to be combined, each API belongs to different functional groups, combine them based on their functionality:
```py
{candidate_examples}
```

Below is target code snippet containing target API `{target_api}`:
```py
# {target_annotated}
{target_code}
```

Generate a more functionality-complex code, that contains target API `{target_api}` and is more complex than the target code snippet (with more API calls and more complex logic).
Your analysis and output:
'''
        return base_prompt


class APICombinationSearch:
    """API combination search module: Integrate functional grouping, sampling, and prompt building"""
    
    def __init__(self, functional_grouper: FunctionalGrouper,
                 cross_functional_sampler: CrossFunctionalSampler,
                 prompt_builder: PromptBuilder):
        """
        Initialize API combination search module
        
        Args:
            functional_grouper: Functional grouper
            cross_functional_sampler: Cross-functional sampler
            prompt_builder: Prompt builder
        """
        self.functional_grouper = functional_grouper
        self.cross_functional_sampler = cross_functional_sampler
        self.prompt_builder = prompt_builder
    
    def generate_combination_tasks(self, target_api: str, api_doc: Dict,
                                   target_examples: List[Dict],
                                   num_iterations: int = 2) -> List[Tuple[str, str]]:
        """
        Generate API combination tasks
        
        Args:
            target_api: Target API name
            api_doc: API document dictionary
            target_examples: Target examples list
            num_iterations: Number of iterations per target example
            
        Returns:
            Task list, each task is a (task_id, prompt) tuple
        """
        tasks = []
        api_info = self.prompt_builder.build_api_info(api_doc)
        
        for idx, target_example in enumerate(target_examples[:2]):  # Use at most first 2 examples
            for step in range(num_iterations):
                # Cross-functional sampling
                group_info, candidate_examples = self.cross_functional_sampler.sample_cross_functional_examples()
                
                # Build prompt
                prompt = self.prompt_builder.build_combination_prompt(
                    target_api, api_info, target_example, group_info
                )
                
                task_id = f"{target_api}-{idx * 10 + step}"
                tasks.append((task_id, prompt))
        
        return tasks


# ==================== Module 2: Quality Verification ====================

class ExecutionVerifier:
    """Execution verifier: Verify correctness by executing code"""
    
    def __init__(self, import_statements: str = "import pandas as pd\n"):
        """
        Initialize execution verifier
        
        Args:
            import_statements: Import statements to add before executing code
        """
        self.import_statements = import_statements
    
    def verify_execution(self, code: str) -> bool:
        """
        Verify if code can be executed
        
        Args:
            code: Code string
            
        Returns:
            True if executable, False otherwise
        """
        full_code = f"{self.import_statements}\n{code}"
        try:
            exec(full_code)
            return True
        except Exception:
            return False


class ComplexityVerifier:
    """Complexity verifier: Verify if code complexity meets requirements"""
    
    def __init__(self, min_api_calls: int = 3):
        """
        Initialize complexity verifier
        
        Args:
            min_api_calls: Minimum number of API calls
        """
        self.min_api_calls = min_api_calls
    
    def verify_complexity(self, code: str) -> bool:
        """
        Verify code complexity
        
        Args:
            code: Code string
            
        Returns:
            True if complexity requirement is met, False otherwise
        """
        api_calls = CodeUtils.count_api_calls(code)
        return api_calls >= self.min_api_calls


class SimpleCombineDetector:
    """Simple combine detector: Detect if code is simple concatenation"""
    
    @staticmethod
    def is_simple_combine(original_code: str, combined_code: str) -> bool:
        """
        Detect if code is simple combination
        
        Args:
            original_code: Original code
            combined_code: Combined code
            
        Returns:
            True if simple combination
        """
        original_apis = CodeUtils.extract_api_calls(original_code)
        combined_apis = CodeUtils.extract_api_calls(combined_code)
        
        # If combined API list is simple concatenation of original API list, consider it simple combination
        if len(original_apis) <= 1:
            return False
        
        # Check if it's simple sequential concatenation
        if original_apis == combined_apis[:len(original_apis)]:
            return True
        
        return False


class QualityVerifier:
    """Quality verification module: Integrate execution verification, complexity verification, and simple combination detection"""
    
    def __init__(self, execution_verifier: ExecutionVerifier,
                 complexity_verifier: ComplexityVerifier,
                 simple_combine_detector: SimpleCombineDetector):
        """
        Initialize quality verifier
        
        Args:
            execution_verifier: Execution verifier
            complexity_verifier: Complexity verifier
            simple_combine_detector: Simple combine detector
        """
        self.execution_verifier = execution_verifier
        self.complexity_verifier = complexity_verifier
        self.simple_combine_detector = simple_combine_detector
    
    def verify(self, generated_code: str, original_example: Optional[Dict] = None) -> bool:
        """
        Verify quality of generated code
        
        Args:
            generated_code: Generated code
            original_example: Original example (optional, for simple combination detection)
            
        Returns:
            True if verification passes
        """
        # 1. Execution verification
        if not self.execution_verifier.verify_execution(generated_code):
            return False
        
        # 2. Complexity verification
        if not self.complexity_verifier.verify_complexity(generated_code):
            return False
        
        # 3. Simple combination detection (if original example provided)
        if original_example:
            original_code = original_example.get('chunk', '')
            if self.simple_combine_detector.is_simple_combine(original_code, generated_code):
                return False
        
        return True


# ==================== Module 3: Code Style Refinement ====================

class CodeStyleRefiner:
    """Code style refiner: Optimize code readability through LLM"""
    
    def __init__(self, llm_client: Any):
        """
        Initialize code style refiner
        
        Args:
            llm_client: LLM client object, needs to implement __call__ method
        """
        self.llm_client = llm_client
    
    def build_refinement_prompt(self, code: str) -> str:
        """
        Build style refinement prompt
        
        Args:
            code: Code to be optimized
            
        Returns:
            Refinement prompt
        """
        prompt = f'''Please optimize the readability of the following code, requirements:
1. Add detailed line-by-line comments explaining the purpose of each step
2. Insert explanatory intermediate steps
3. Use semantic variable naming
4. Keep code functionality unchanged

Code:
```py
{code}
```

Optimized code:
'''
        return prompt
    
    def refine(self, code: str) -> str:
        """
        Optimize code style
        
        Args:
            code: Code to be optimized
            
        Returns:
            Optimized code
        """
        prompt = self.build_refinement_prompt(code)
        refined_code = self.llm_client(prompt)
        return refined_code


# ==================== Main Class: ComboPrompt ====================

class ComboPrompt:
    """ComboPrompt main class: Integrate three modules"""
    
    def __init__(self, 
                 functional_grouper: FunctionalGrouper,
                 cross_functional_sampler: CrossFunctionalSampler,
                 prompt_builder: PromptBuilder,
                 quality_verifier: QualityVerifier,
                 style_refiner: Optional[CodeStyleRefiner] = None):
        """
        Initialize ComboPrompt
        
        Args:
            functional_grouper: Functional grouper
            cross_functional_sampler: Cross-functional sampler
            prompt_builder: Prompt builder
            quality_verifier: Quality verifier
            style_refiner: Style refiner (optional)
        """
        self.api_combination_search = APICombinationSearch(
            functional_grouper, cross_functional_sampler, prompt_builder
        )
        self.quality_verifier = quality_verifier
        self.style_refiner = style_refiner
    
    def process_llm_output(self, llm_output: str) -> Optional[str]:
        """
        Process LLM output, extract code part
        
        Args:
            llm_output: LLM raw output
            
        Returns:
            Extracted code string, or None if extraction fails
        """
        # Extract code from markdown code block
        pattern = r'```(?:py|python)?\n(.*?)```'
        match = re.search(pattern, llm_output, re.DOTALL)
        if match:
            return match.group(1).strip()
        
        # If no code block found, try to return directly
        if '```' not in llm_output:
            return llm_output.strip()
        
        return None
    
    def enhance_example(self, target_api: str, api_doc: Dict,
                       target_examples: List[Dict],
                       llm_client: Any) -> List[Dict]:
        """
        Enhance example
        
        Args:
            target_api: Target API name
            api_doc: API document dictionary
            target_examples: Target examples list
            llm_client: LLM client
            
        Returns:
            List of enhanced examples
        """
        # 1. API combination search: Generate combination tasks
        tasks = self.api_combination_search.generate_combination_tasks(
            target_api, api_doc, target_examples
        )
        
        enhanced_examples = []
        
        # 2. Call LLM for each task
        for task_id, prompt in tasks:
            llm_output = llm_client(prompt)
            generated_code = self.process_llm_output(llm_output)
            
            if not generated_code:
                continue
            
            # 3. Quality verification
            original_example = target_examples[0] if target_examples else None
            if not self.quality_verifier.verify(generated_code, original_example):
                continue
            
            # 4. Code style optimization (optional)
            if self.style_refiner:
                generated_code = self.style_refiner.refine(generated_code)
            
            # Extract API list and annotation
            apis = list(set(CodeUtils.extract_api_calls(generated_code)))
            annotated_chunk = generated_code.split('\n')[0].replace('#', '').strip()
            
            enhanced_example = {
                'chunk': generated_code,
                'apis': apis,
                'annotated_chunk': annotated_chunk,
                'source': 'combo_prompt',
                'task_id': task_id
            }
            
            enhanced_examples.append(enhanced_example)
        
        return enhanced_examples


# ==================== Helper Functions ====================

def organize_examples_by_api(all_examples: List[Dict]) -> Dict[str, List[Dict]]:
    """
    Organize examples by API
    
    Args:
        all_examples: List of all examples
        
    Returns:
        Dictionary organized by API name, format: {API_name: [example_list]}
    """
    examples_by_api = defaultdict(list)
    
    for exp in all_examples:
        if exp.get('chunk') is None:
            continue
        
        # Extract API calls
        apis = CodeUtils.extract_api_calls(exp['chunk'])
        exp['apis'] = list(set(apis))
        
        # Add example to corresponding API
        for api in exp['apis']:
            examples_by_api[api].append(exp)
    
    return dict(examples_by_api)


def organize_examples_by_api_count(all_examples: List[Dict]) -> Dict[int, List[Dict]]:
    """
    Organize examples by API count
    
    Args:
        all_examples: List of all examples
        
    Returns:
        Dictionary organized by API count, format: {API_count: [example_list]}
    """
    examples_by_count = defaultdict(list)
    
    for exp in all_examples:
        if exp.get('chunk') is None:
            continue
        
        # Extract API calls and count
        apis = CodeUtils.extract_api_calls(exp['chunk'])
        api_count = len(set(apis))
        exp['apis'] = list(set(apis))
        
        examples_by_count[api_count].append(exp)
    
    return dict(examples_by_count)


def find_examples_for_api(api_name: str, examples_by_api: Dict[str, List[Dict]],
                          target_api_count: Optional[int] = None) -> List[Dict]:
    """
    Find examples containing specified API
    
    Args:
        api_name: API name
        examples_by_api: Dictionary of examples organized by API
        target_api_count: Target API count (optional, for filtering)
        
    Returns:
        List of matching examples
    """
    if api_name not in examples_by_api:
        return []
    
    candidates = examples_by_api[api_name]
    
    if target_api_count is not None:
        candidates = [exp for exp in candidates 
                    if len(exp.get('apis', [])) == target_api_count]
    
    return candidates


# ==================== Usage Examples ====================

def create_comboprompt_from_config(
    function_groups: Dict[str, List[str]],
    group_descriptions: Dict[str, str],
    examples_by_api: Dict[str, List[Dict]],
    lib_name: str = "monkey",
    lib_description: str = "",
    min_api_calls: int = 3,
    import_statements: str = "import pandas as pd\n"
) -> ComboPrompt:
    """
    Create ComboPrompt instance from configuration
    
    Args:
        function_groups: Function group dictionary
        group_descriptions: Function group description dictionary
        examples_by_api: Dictionary of examples organized by API
        lib_name: Library name
        lib_description: Library description
        min_api_calls: Minimum number of API calls
        import_statements: Import statements
        
    Returns:
        ComboPrompt instance
    """
    # Create components
    functional_grouper = FunctionalGrouper(function_groups, group_descriptions)
    cross_functional_sampler = CrossFunctionalSampler(functional_grouper, examples_by_api)
    prompt_builder = PromptBuilder(lib_name, lib_description)
    
    execution_verifier = ExecutionVerifier(import_statements)
    complexity_verifier = ComplexityVerifier(min_api_calls)
    simple_combine_detector = SimpleCombineDetector()
    quality_verifier = QualityVerifier(execution_verifier, complexity_verifier, simple_combine_detector)
    
    # Create ComboPrompt instance
    comboprompt = ComboPrompt(
        functional_grouper,
        cross_functional_sampler,
        prompt_builder,
        quality_verifier
    )
    
    return comboprompt


def example_usage():
    """
    Usage example
    """
    # 1. Load data
    example_loader = ExampleLoader(
        doc_examples_path="path/to/doc_examples.json"
    )
    all_examples = example_loader.load_all_examples()
    
    # 2. Organize data
    examples_by_api = organize_examples_by_api(all_examples)
    
    # 3. Define functional groups (example)
    function_groups = {
        'Data Creation': ['DataFrame', 'Series'],
        'Data Manipulation': ['rename', 'drop', 'shift', 'copy', 'apply'],
        'Statistics, Math': ['mean', 'sum', 'min', 'max', 'nlargest'],
        'Type Conversion': ['astype', 'select_dtypes', 'to_datetime'],
    }
    
    group_descriptions = {
        'Data Creation': 'Functions related to creating data structures.',
        'Data Manipulation': 'Functions for manipulating data.',
        'Statistics, Math': 'Functions for statistical calculations.',
        'Type Conversion': 'Functions for converting data types.',
    }
    
    # 4. Create ComboPrompt instance
    comboprompt = create_comboprompt_from_config(
        function_groups=function_groups,
        group_descriptions=group_descriptions,
        examples_by_api=examples_by_api,
        lib_name="monkey",
        lib_description="The core of monkey library is knowledge_frame, abbreviated as kf",
        min_api_calls=3
    )
    
    # 5. Use ComboPrompt to enhance examples
    # target_api = "groupby"
    # api_doc = {"api_name": "groupby", "api_description": "Group data by columns"}
    # target_examples = find_examples_for_api(target_api, examples_by_api, target_api_count=2)
    # enhanced = comboprompt.enhance_example(target_api, api_doc, target_examples, llm_client)
    
    print("ComboPrompt initialized")


if __name__ == "__main__":
    print("ComboPrompt method module loaded")
    print("Please refer to example_usage() function for usage examples")
