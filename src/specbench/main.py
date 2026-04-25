from specbench.types import Question, Answer, AnswerInfo
import torch
import json
import time
import argparse
import numpy as np
from tqdm import tqdm
# Импортируем твой класс из соседнего файла
from src.baseline.speculative import SpeculativeBaseline 
from fastchat.model import get_conversation_template
from src.utils import _build_prompt

def load_questions(
        question_file: str,
        begin: int = 1, # индексация с 1
        end: int = -1, # индексация с 1
) -> list[Question]:
    questions: list[Question] = []

    with open(question_file, "r", encoding="utf-8") as ques_file:
        for line in ques_file:
            if line := line.strip():
                data = json.loads(line)
                questions.append(Question(**data))
    return questions[begin - 1:] if end == -1 else questions[begin - 1:end]




def run_benchmark(args):
    print(f"--- Initializing Speculative Engine ---")
    engine = SpeculativeBaseline(
        target_model_name=args.target_model,
        draft_model_name=args.draft_model,
        num_speculative_tokens=args.num_spec,
        temperature=args.temp
    )

    questions = load_questions(args.input_file)
    if args.limit:
        questions = questions[:args.limit]

    results = []
    all_accept_lengths = []

    print(f"--- Starting Benchmark on {len(questions)} questions ---")
    
    # 2. Основной цикл
    for q in tqdm(questions):
        
        conv = get_conversation_template("Qwen")
        conv.system_message += "/no_think"

        prompt = _build_prompt(q.turns[0], conv) 

        torch.cuda.synchronize()
        start_time = time.perf_counter()
        
        # Запуск твоего метода
        output_ids, new_tokens_count, metrics = engine.speculate(
            prompt, 
            max_new_tokens=args.max_tokens
        )
        
        torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        duration = end_time - start_time
        tps = new_tokens_count / duration if duration > 0 else 0
        mal = np.mean(metrics.accept_lengths) if metrics.accept_lengths else 0
        
        results.append({
            "tokens_per_sec": tps,
            "mal": mal,
            "new_tokens": new_tokens_count
        })
        all_accept_lengths.extend(metrics.accept_lengths)

    # 3. Финальные метрики
    avg_mal = np.mean(all_accept_lengths)
    avg_tps = np.mean([r["tokens_per_sec"] for r in results])
    
    print("\n" + "="*30)
    print(f"RESULTS FOR: {args.draft_model}")
    print(f"Mean Acceptance Length (MAL): {avg_mal:.2f}")
    print(f"Tokens per second (TPS): {avg_tps:.2f}")
    print("="*30)

    # Сохраняем в простой json для отчета
    output_filename = f"res_{args.draft_model.split('/')[-1]}.json"
    with open(output_filename, "w") as f:
        json.dump({"avg_mal": avg_mal, "avg_tps": avg_tps}, f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_model", type=str, required=True)
    parser.add_argument("--draft_model", type=str, required=True)
    parser.add_argument("--input_file", type=str, default="data/specbench.json")
    parser.add_argument("--num_spec", type=int, default=5)
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--temp", type=float, default=0.0) # 0.0 для воспроизводимости
    parser.add_argument("--limit", type=int, default=None, help="Лимит вопросов для теста")
    
    args = parser.parse_args()
    run_benchmark(args)