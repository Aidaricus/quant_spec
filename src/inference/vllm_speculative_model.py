import torch
from vllm import LLM, SamplingParams
from vllm.v1.metrics.reader import Counter


class VllmEagleSpeculativeModel:
    def __init__(
            self,
            *,
            target_model_path: str,
            draft_model_path: str,
            temperature: float,
            top_p: float,
            num_speculative_tokens: int = 5,
            tensor_parallel_size: int = 1,
            max_model_len: int = 4096
    ):
        super().__init__()
        speculative_config = {
            "model": draft_model_path,
            "draft_tensor_parallel_size": tensor_parallel_size,
            "num_speculative_tokens": num_speculative_tokens,
            "method": "draft_model",
        }

        self.llm = LLM(
            model=target_model_path,
            dtype="float16",
            speculative_config=speculative_config,
            trust_remote_code=True,
            disable_log_stats=False,
            max_model_len=max_model_len,
        )
        
        self.sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
        )

        self.num_accepted_tokens_cumulative = 0
        self.num_drafts_cumulative = 0

    def generate(self, user_input: str, max_new_tokens: int) -> tuple[torch.Tensor, int, dict]:
        self.sampling_params.max_tokens = max_new_tokens
        outputs = self.llm.generate(user_input, self.sampling_params, use_tqdm=False)
        output = outputs[0]
        prompt_token_ids = output.prompt_token_ids if output.prompt_token_ids is not None else []
        generated_token_ids = output.outputs[0].token_ids
        
        output_ids = torch.tensor(
            list(prompt_token_ids) + list(generated_token_ids), 
            dtype=torch.long
        ).unsqueeze(0)

        new_token = len(generated_token_ids)

        metrics = self.llm.get_metrics()
        num_drafts = 0
        num_accepted_tokens = 0
        if metrics is not None:
            for metric in metrics:
                if metric.name == "vllm:spec_decode_num_drafts":
                    assert isinstance(metric, Counter)
                    num_drafts = metric.value
                elif metric.name == "vllm:spec_decode_num_accepted_tokens":
                    assert isinstance(metric, Counter)
                    num_accepted_tokens = metric.value
        
        current_num_drafts = num_drafts - self.num_drafts_cumulative
        current_num_accepted_tokens = num_accepted_tokens - self.num_accepted_tokens_cumulative

        self.num_drafts_cumulative = num_drafts
        self.num_accepted_tokens_cumulative = num_accepted_tokens

        accept_lengths = [1] * current_num_drafts
        accept_lengths[0] += current_num_accepted_tokens
        return output_ids, new_token, {"accept_lengths" : accept_lengths}