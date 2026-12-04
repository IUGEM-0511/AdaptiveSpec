import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from greedy_decode import (
    MODEL_ID,
    CACHE_DIR,
    MAX_NEW_TOKENS,
    greedy_decode,
    greedy_decode_cached,
)

INPUT_LENGTHS = [128, 256, 512, 1024]
WARMUP_ROUNDS = 10
REPEATS = 12


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA GPU")

    # 复用已有函数的生成上限，确保本实验固定为 64。
    if MAX_NEW_TOKENS != 64:
        raise ValueError("请先将 greedy_decode.py 的 MAX_NEW_TOKENS 设为 64")

    print("加载模型，加载时间不计入测量……")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        cache_dir=CACHE_DIR,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        device_map="cuda",
        cache_dir=CACHE_DIR,
        use_kernels=False,
    )
    model.eval()

    # 合成输入：重复同一段文字的 token，并精确截取长度。
    # 不添加聊天模板，避免模板长度影响控制变量。
    seed_text = (
        "机器学习通过数据学习规律。"
        "GPU能够并行处理矩阵计算。"
        "KV缓存可以复用历史注意力中的键和值。"
    )
    seed_ids = tokenizer.encode(seed_text, add_special_tokens=False)
    max_length = max(INPUT_LENGTHS)
    repeats = (max_length + len(seed_ids) - 1) // len(seed_ids)
    token_pool = seed_ids * repeats

    records = []
    all_match = True

    for input_length in INPUT_LENGTHS:
        print(f"\n输入 {input_length} token，固定生成 64 token")

        input_ids = torch.tensor(
            [token_pool[:input_length]],
            dtype=torch.long,
            device="cuda",
        )
        attention_mask = torch.ones_like(input_ids)
        inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

        # 空集合：手写循环不因 EOS 提前停止。
        def run_uncached():
            return greedy_decode(
                model, input_ids, attention_mask, eos_ids=set()
            )

        def run_cached():
            return greedy_decode_cached(
                model, input_ids, attention_mask, eos_ids=set()
            )

        def run_generate():
            return model.generate(
                **inputs,
                max_new_tokens=64,
                min_new_tokens=0,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                repetition_penalty=1.0,
                no_repeat_ngram_size=0,
                temperature=None,
                top_p=None,
                top_k=None,
                eos_token_id=None,
                forced_eos_token_id=None,
                stop_strings=None,
                pad_token_id=tokenizer.eos_token_id,
                bos_token_id=tokenizer.bos_token_id,
            )

        methods = {
            "manual_no_cache": run_uncached,
            "manual_cache": run_cached,
            "hf_generate_cache": run_generate,
        }
        names = list(methods)

        expected = run_generate().cpu()
        required_length = input_length + 64

        if expected.shape[1] != required_length:
            raise RuntimeError("HF 未生成恰好 64 个 token，请检查停止设置")

        matches = {name: True for name in names}

        def check_output(name, output):
            if output.shape != expected.shape:
                raise RuntimeError(
                    f"{name} 输出长度不正确：{output.shape}"
                )

            # FP16 不同计算路径可能出现序列分歧，记录但不隐藏。
            matches[name] = (
                torch.equal(output.cpu(), expected) and matches[name]
            )

        print("预热中……")
        for _ in range(WARMUP_ROUNDS):
            for name in names:
                output = methods[name]()
                check_output(name, output)
                del output

        timings = {name: [] for name in names}

        print("正式测量中……")
        for repeat in range(REPEATS):
            offset = repeat % len(names)
            order = names[offset:] + names[:offset]

            for name in order:
                torch.cuda.synchronize()
                start = time.perf_counter()

                output = methods[name]()

                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start

                # 输出检查在计时之外进行。
                check_output(name, output)
                timings[name].append(elapsed)
                del output

        summaries = {}
        for name in names:
            samples = timings[name]
            median = statistics.median(samples)
            summaries[name] = {
                "raw_seconds": samples,
                "median_seconds": median,
                "min_seconds": min(samples),
                "max_seconds": max(samples),
                "tokens_per_second": 64 / median,
                "all_outputs_match_hf": matches[name],
            }

        no_cache_time = summaries["manual_no_cache"]["median_seconds"]
        cache_time = summaries["manual_cache"]["median_seconds"]
        cache_speedup = no_cache_time / cache_time

        for name in names:
            result = summaries[name]
            print(
                f"{name:20s} "
                f"{result['median_seconds']:.3f} 秒 | "
                f"{result['tokens_per_second']:.1f} token/s | "
                f"与 HF 输出一致={matches[name]}"
            )

        print(f"手写缓存版相对无缓存版：{cache_speedup:.2f}x")

        case_match = all(matches.values())
        all_match = all_match and case_match

        records.append({
            "input_tokens": input_length,
            "output_tokens": 64,
            "all_outputs_match": case_match,
            "cache_speedup_vs_no_cache": cache_speedup,
            "methods": summaries,
        })

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_ID,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "float16",
        "batch_size": 1,
        "input_lengths": INPUT_LENGTHS,
        "fixed_new_tokens": 64,
        "eos_stopping": False,
        "warmup_rounds": WARMUP_ROUNDS,
        "measurement_rounds": REPEATS,
        "seed_text": seed_text,
        "input_construction": (
            "Repeat seed token IDs, then truncate to exact length; "
            "no chat template"
        ),
        "timing_scope": (
            "Full generation call including prefill and decoding; "
            "excluding model loading, tokenization and text decoding"
        ),
        "all_outputs_match": all_match,
        "cases": records,
    }

    path = Path("results/context_length_benchmark.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n报告已保存：{path}")
    if not all_match:
        print("注意：存在 token 序列差异，需检查后再下性能结论。")


if __name__ == "__main__":
    main()