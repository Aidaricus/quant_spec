import torch
from vllm import LLM, SamplingParams

class VllmVanillaModel:
    def __init__(
            self,
            model_path: str,
            temperature: float,
            top_p: float,
            gpu_memory_utilization: float = 0.8,
            max_model_len: int = 4096
    ):
        self.llm = LLM(
            model=model_path,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            dtype="float16",
            trust_remote_code=True,
            disable_log_stats=False,
        )
        
        self.sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p
        )

    def generate(self, user_input: str, max_new_tokens: int) -> tuple[torch.Tensor, int, dict]:
        self.sampling_params.max_tokens = max_new_tokens
        outputs = self.llm.generate(user_input, self.sampling_params)
        output = outputs[0]
        prompt_token_ids = output.prompt_token_ids if output.prompt_token_ids is not None else []
        generated_token_ids = output.outputs[0].token_ids

        output_ids = torch.tensor(
            list(prompt_token_ids) + list(generated_token_ids), 
            dtype=torch.long
        ).unsqueeze(0)

        new_token = len(generated_token_ids)
        
        return output_ids, new_token, {}