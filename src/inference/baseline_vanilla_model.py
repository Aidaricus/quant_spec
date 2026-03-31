import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.inference_profiler import InferenceProfiler


class VanillaModel:
    def __init__(
            self,
            model_path: str,
            temperature: float = 0.0,
            device_map: str = "auto"
    ):  
        super().__init__()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.temperature = temperature
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map=device_map,
        )
        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

    @torch.inference_mode()
    def generate(
        self,
        user_input: str,
        max_new_tokens: int
    ) -> tuple[torch.Tensor, int, dict]:

        input_ids = self.tokenizer(
            [user_input],
            return_tensors="pt"
        ).input_ids.to(self.device)

        assert input_ids.size(0) == 1, "batch > 1 не поддержан"

        eos_token_id = self.tokenizer.eos_token_id
        assert eos_token_id is not None, "tokenizer.eos_token_id is None"

        generated = []
        past_key_values = None
        prof = InferenceProfiler()

        outputs = self.model(
            input_ids=input_ids,
            use_cache=True
        )
        past_key_values = outputs.past_key_values

        for _ in range(max_new_tokens):
            logits = outputs.logits[:, -1]  # (1, vocab)

            if self.temperature > 0.0:
                probs = torch.softmax(logits / self.temperature, dim=-1)
                next_token = torch.multinomial(probs, 1)
            else:
                next_token = logits.argmax(dim=-1, keepdim=True)

            generated.append(next_token)

            if next_token.item() == eos_token_id:
                break
            
            with prof.measure("target_forward_time"):
                outputs = self.model(
                    input_ids=next_token,
                    past_key_values=past_key_values,
                    use_cache=True
                )
            past_key_values = outputs.past_key_values

        if generated:
            new_tokens = torch.cat(generated, dim=1)
            output_ids = torch.cat([input_ids, new_tokens], dim=1)
            new_token = new_tokens.size(1)
        else:
            output_ids = input_ids
            new_token = 0

        prof_metrics = prof.get_metrics()
        metrics = {
            'target_forward_times' : prof_metrics['target_forward_time']
        }
        return output_ids, new_token, metrics
