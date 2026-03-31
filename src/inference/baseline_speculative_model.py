import torch

from src.baseline.speculative import SpeculativeBaseline

    
class BaselineSpeculativeModel:
    def __init__(
            self,
            base_model_path: str,
            draft_model_name: str,
            num_speculative_tokens: int = 7,
            temperature: float = 1.0,
            top_p: float = 1.0
    ) -> None:
        super().__init__()
        self.speculative_model = SpeculativeBaseline(
            target_model_name=base_model_path,
            draft_model_name=draft_model_name,
            num_speculative_tokens=num_speculative_tokens,
            temperature=temperature,
            top_p=top_p
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.temperature = temperature
        self.top_p = top_p
        self.num_speculative_tokens: int = num_speculative_tokens

    def generate(self, user_input: str, max_new_tokens: int) -> tuple[torch.Tensor, int, dict]:
        return self.speculative_model.speculate([user_input], max_new_tokens)
