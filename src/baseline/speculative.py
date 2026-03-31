import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.inference_profiler import InferenceProfiler
# from src.specbench.answer import GenerationMetrics
from transformers.cache_utils import DynamicCache

class DummyDraftModel:
    def __init__(self, model_name: str, tokenizer: AutoTokenizer, temperature: float, top_p: float, device: str):
        self.model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")
        self.model.eval()
        
        print("\n--- Проверка квантования Драфт-модели ---")
        quant_config = getattr(self.model.config, "quantization_config", None)
        print(f"Конфиг квантования: {quant_config}")
        
        try:
            sample_layer = self.model.model.layers[0].mlp.gate_proj
            print(f"Тип слоя: {type(sample_layer)}")
            
            # У AWQ слоев веса упакованы в атрибут qweight
            if hasattr(sample_layer, 'qweight'):
                print(f"Тип тензора qweight: {sample_layer.qweight.dtype}")
            else:
                print("ВНИМАНИЕ: Атрибут qweight не найден. Модель может быть не квантована!")
        except Exception as e:
            print(f"Не удалось проверить слой: {e}")
        print("-------------------------------------------\n")
        
        self.tokenizer = tokenizer
        self.temperature = temperature
        self.top_p = top_p
        self.device = device

    @torch.inference_mode()
    def generate_draft(
        self,
        input_ids: torch.Tensor,      # (b, s)
        attention_mask: torch.Tensor, # (b, s)
        num_tokens: int,
        past_key_values: DynamicCache, # ВАЖНО: Передаем кэш!
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = input_ids.size(0)
        device = input_ids.device
        vocab = self.model.config.vocab_size

        tokens_out = torch.empty((bsz, num_tokens), device=device, dtype=input_ids.dtype)
        logits_out = torch.empty((bsz, num_tokens, vocab), device=device, dtype=torch.float16)

        # 1. Определяем, что нужно докормить драфт-модели
        cache_len = past_key_values.get_seq_length()
        curr_input = input_ids[:, cache_len:]
        curr_attn_mask = attention_mask
        
        # 2. ЕДИНЫЙ ЦИКЛ ГЕНЕРАЦИИ
        
        for i in range(num_tokens):
            # Задаем позиционные ID только для того, что подаем сейчас
            curr_pos_ids = torch.arange(cache_len, cache_len + curr_input.shape[1], device=device).unsqueeze(0)

            # Делаем forward pass
            # with prof.measure('draft_forward_time'):
            outputs = self.model(
                input_ids=curr_input,
                attention_mask=curr_attn_mask,
                position_ids=curr_pos_ids,
                past_key_values=past_key_values,
                use_cache=True
            )

            # Берем логиты последнего токена
            logits = outputs.logits[:, -1]

            # Сэмплируем следующий токен
            if self.temperature > 0:
                probs = torch.softmax(logits / self.temperature, dim=-1)
                next_token = torch.multinomial(probs, 1)
            else:
                next_token = logits.argmax(dim=-1, keepdim=True)

            tokens_out[:, i] = next_token.squeeze(1)
            logits_out[:, i] = logits

            # Подготавливаем входы для следующей итерации
            curr_input = next_token
            # Обновляем длину кэша
            cache_len = past_key_values.get_seq_length()
            # Расширяем маску внимания на 1 токен
            curr_attn_mask = torch.cat([curr_attn_mask, torch.ones((bsz, 1), device=device, dtype=curr_attn_mask.dtype)], dim=-1)

        return tokens_out, logits_out


class SpeculativeBaseline:
    def __init__(
            self,
            target_model_name: str,
            draft_model_name: str,
            num_speculative_tokens: int = 7,
            temperature: float = 1.0,
            top_p: float = 1.0
    ) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.temperature = temperature
        self.tokenizer = AutoTokenizer.from_pretrained(target_model_name)
        self.target_model = AutoModelForCausalLM.from_pretrained(target_model_name, device_map="auto")
        self.target_model.eval()
        self.draft_model = DummyDraftModel(draft_model_name, self.tokenizer, temperature=temperature, top_p=top_p, device=self.device)
        self.top_p = top_p
        self.num_speculative_tokens = num_speculative_tokens
        self.prof = InferenceProfiler()
        
        self.target_kv_cache = None

    def speculate(self, prompts: list[str], max_new_tokens: int):
        input_ids, attention_mask = self._prepare_chat_inputs(prompts)
        start_len = input_ids.shape[1]
        
        self.target_kv_cache = DynamicCache()
        self.draft_kv_cache = DynamicCache() # Добавили кэш для драфта
        accept_lengths = []

        # === PREFILL 1 РАЗ (Eagle-style) ===
        with torch.no_grad():
            out_target = self.target_model(
                input_ids=input_ids, attention_mask=attention_mask, past_key_values=self.target_kv_cache, use_cache=True
            )
            # Драфт просто заполняет кэш промптом
            self.draft_model.model(
                input_ids=input_ids, attention_mask=attention_mask, past_key_values=self.draft_kv_cache, use_cache=True
            )
            
        # Начинаем с первого токена, который выдал таргет после префилла
        next_token = out_target.logits[:, -1:].argmax(dim=-1)
        input_ids = torch.cat([input_ids, next_token], dim=-1)
        attention_mask = torch.cat([attention_mask, torch.ones((1, 1), device=self.device, dtype=attention_mask.dtype)], dim=-1)

        while input_ids.shape[1] - start_len < max_new_tokens:
            # 1. Драфт (передаем только новые данные, префилл больше не делается)
            draft_tokens, draft_attention_mask, draft_logits = self._generate_draft_tokens(input_ids, attention_mask)
            
            # 2. Таргет (важно: расширяем маску для таргета с учетом драфт-токенов)
            target_attn_mask = torch.cat([attention_mask, torch.ones_like(draft_tokens)], dim=-1)
            target_logits = self._get_target_logits(input_ids, target_attn_mask, draft_tokens)
            
            # 3. Верификация
            accepted_tokens_all, n_accepted = self._verify_and_correct(draft_tokens, draft_logits, target_logits)
            accept_lengths.append(n_accepted)

            # 4. Срезаем кэш ОБЕИХ моделей
            # Важно: input_ids.shape[1] — это длина БЕЗ учета новых принятых токенов
            new_cache_len = input_ids.shape[1] + n_accepted
            self._crop_caches(new_cache_len)
            
            # 5. Обновляем input_ids и маску
            actual_accepted = accepted_tokens_all[:, :n_accepted + 1]
            input_ids = torch.cat([input_ids, actual_accepted], dim=-1)
            attention_mask = torch.cat([attention_mask, torch.ones_like(actual_accepted)], dim=-1)

            if (actual_accepted == self.tokenizer.eos_token_id).any():
                break

        new_token = input_ids.shape[1] - start_len
        prof_metrics = self.prof.get_metrics()
        metrics = GenerationMetrics(
            target_forward_times=prof_metrics['target_forward_time'],
            draft_forward_times=prof_metrics['draft_forward_time'],
            accept_lengths=accept_lengths,
            # custom={'generate_draft' : prof_metrics['generate_draft']}
        )
        return input_ids, new_token, metrics

    def _generate_draft_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with self.prof.measure("draft_forward_time"):
            draft_tokens, draft_logits = self.draft_model.generate_draft(
                input_ids, attention_mask, self.num_speculative_tokens, self.draft_kv_cache # Передаем кэш драфта!
            )
        draft_attention_mask = torch.ones(
            draft_tokens.shape,
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        return draft_tokens, draft_attention_mask, draft_logits
    
    def _verify_and_correct(
        self,
        draft_tokens: torch.Tensor,
        draft_logits: torch.Tensor,
        target_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        # target_tokens = torch.argmax(target_logits, dim=-1) 
        
        # Теперь функция возвращает и тензор, и число принятых токенов
        # accepted_tokens, n_accepted = self._greedy_verification(
        accepted_tokens, n_accepted = self._stochastic_verification(
            draft_tokens,
            draft_logits,
            target_logits,
            self.tokenizer.pad_token_id,
        )
        return accepted_tokens, n_accepted
    
    def _get_target_logits(
        self,
        input_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> torch.Tensor:
        cache_len = self.target_kv_cache.get_seq_length()
        
        # Берем 1 токен (ту самую коррекцию с прошлого шага)
        new_accepted = input_tokens[:, cache_len:]
        
        # !!! ПРИКЛЕИВАЕМ ДРАФТ !!! (Именно здесь раньше таргет становился слепым)
        model_input_ids = torch.cat([new_accepted, draft_tokens], dim=-1)
        
        position_ids = torch.arange(cache_len, cache_len + model_input_ids.shape[1], device=self.device).unsqueeze(0)
        
        with torch.no_grad():
            with self.prof.measure("target_forward_time"):
                outputs = self.target_model(
                    input_ids=model_input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=self.target_kv_cache,
                    use_cache=True
                )
        
        k = draft_tokens.shape[1]
        return outputs.logits[:, -(k + 1) :, :]

    def _crop_caches(self, new_len: int):
        # Отрезаем всё лишнее (отклоненные токены) из обоих кэшей
        if self.target_kv_cache.get_seq_length() > new_len:
            self.target_kv_cache.crop(new_len)
            
        if hasattr(self, 'draft_kv_cache') and self.draft_kv_cache.get_seq_length() > new_len:
            self.draft_kv_cache.crop(new_len)
            
    def _get_n_accepted(self, accepted_tokens_with_correction: torch.Tensor) -> int:
        """
        Считает количество принятых токенов драфта.
        accepted_tokens_with_correction имеет размер [1, K + 1]
        и содержит [Принятые токены драфта] + [1 Коррекция] + [Pad токенов до конца K+1]
        """
        # Считаем все токены, которые не являются паддингом
        non_pad_mask = accepted_tokens_with_correction.ne(self.tokenizer.pad_token_id)
        total_non_pad = non_pad_mask.sum().item()
        
        # n_accepted — это количество токенов ДРАФТА. 
        # Поскольку в последовательности всегда есть +1 токен (коррекция), 
        # вычитаем его, чтобы получить чистый n_accepted.
        n_accepted = int(total_non_pad - 1)
        
        # Защита: n_accepted не может быть меньше 0
        return max(0, n_accepted)
    
    def _greedy_verification(
        self,
        draft_tokens: torch.Tensor,   # [1, K]
        target_tokens: torch.Tensor,  # [1, K + 1]
        pad_token_id: int,
    ) -> tuple[torch.Tensor, int]:
        K = draft_tokens.shape[1]
        
        # Сравниваем драфт и предсказания таргета
        matches = draft_tokens[0].eq(target_tokens[0, :K])
        
        # Находим индекс первого False (первого несовпадения)
        if not matches.all():
            # Мы инвертируем маску (~), теперь True там, где ошибка.
            # argmax по True вернет индекс первого расхождения.
            n_accepted = (~matches).int().argmax().item()
        else:
            n_accepted = K

        # Остальная часть функции остается без изменений
        accepted = torch.full((1, K + 1), pad_token_id, device=self.device, dtype=draft_tokens.dtype)
        if n_accepted > 0:
            accepted[0, :n_accepted] = draft_tokens[0, :n_accepted]
        
        accepted[0, n_accepted] = target_tokens[0, n_accepted]

        return accepted, int(n_accepted)
    
    def _stochastic_verification(
        self,
        draft_tokens: torch.Tensor,   # [1, K]
        draft_logits: torch.Tensor,   # [1, K, V]
        target_logits: torch.Tensor,  # [1, K+1, V]
        pad_token_id: int,
    ) -> tuple[torch.Tensor, int]:
        K = draft_tokens.shape[1]

        # Если температура 0, алгоритм схлопывается в жадную проверку
        if self.temperature == 0.0:
            target_tokens = torch.argmax(target_logits, dim=-1)
            matches = draft_tokens[0].eq(target_tokens[0, :K])
            if not matches.all():
                n_accepted = (~matches).int().argmax().item()
            else:
                n_accepted = K

            accepted = torch.full((1, K + 1), pad_token_id, device=self.device, dtype=draft_tokens.dtype)
            if n_accepted > 0:
                accepted[0, :n_accepted] = draft_tokens[0, :n_accepted]
            accepted[0, n_accepted] = target_tokens[0, n_accepted]
            return accepted, int(n_accepted)

        # 1. Получаем вероятности
        p = torch.softmax(target_logits[0] / self.temperature, dim=-1) # [K+1, V]
        q = torch.softmax(draft_logits[0] / self.temperature, dim=-1)  # [K, V]

        n_accepted = 0
        accepted_list = []

        # 2. Проходим по сгенерированным токенам драфта
        for i in range(K):
            token = draft_tokens[0, i].item()
            p_val = p[i, token]
            q_val = q[i, token]

            # Вычисляем вероятность принятия
            r = torch.rand(1, device=self.device).item()
            
            if r < (p_val / q_val).item():
                # Токен принят
                accepted_list.append(token)
                n_accepted += 1
            else:
                # Токен отвергнут. Сэмплируем из остаточного распределения
                residual_probs = torch.relu(p[i] - q[i])
                residual_probs = residual_probs / residual_probs.sum()
                recovered_token = torch.multinomial(residual_probs, 1).item()
                accepted_list.append(recovered_token)
                break

        # 3. Если приняли все K токенов, сэмплируем (K+1)-й токен из p
        if n_accepted == K:
            next_token = torch.multinomial(p[K], 1).item()
            accepted_list.append(next_token)

        # 4. Упаковываем обратно в тензор с паддингом
        accepted = torch.full((1, K + 1), pad_token_id, device=self.device, dtype=draft_tokens.dtype)
        for idx, tok in enumerate(accepted_list):
            accepted[0, idx] = tok

        return accepted, n_accepted
    
    def _prepare_chat_inputs(
        self,
        prompts: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokenized = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)

        return tokenized.input_ids, tokenized.attention_mask
        
    def _update_generation_state(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        accepted_tokens: torch.Tensor,
        pad_token_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update input state with newly accepted tokens."""
        input_ids = torch.cat([input_ids, accepted_tokens], dim=-1)
        accepted_attention_mask = accepted_tokens.ne(pad_token_id).to(attention_mask.dtype)
        attention_mask = torch.cat([attention_mask, accepted_attention_mask], dim=-1)
        return input_ids, attention_mask
    
    def _align_and_count_accepted_tokens(
        self,
        accepted_tokens: torch.Tensor,
        pad_token_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Aligns a padded batch by trimming to the minimum accepted length
        and returns per-sequence accepted lengths.

        Args:
            accepted_tokens: LongTensor of shape [B, T]
            pad_token_id: tokenizer.pad_token_id

        Returns:
            trimmed_tokens: LongTensor of shape [B, T_min]
            lengths: LongTensor of shape [B]
        """
        # [B]
        lengths = accepted_tokens.ne(pad_token_id).sum(dim=1)

        min_len = int(lengths.min().item())

        # [B, T_min]
        trimmed_tokens = accepted_tokens[:, :min_len]

        return trimmed_tokens, lengths