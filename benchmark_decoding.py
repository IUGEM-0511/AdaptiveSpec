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
from validate_decoding import CASES


WARMUP_ROUNDS = 10
REPEATS = 12


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA GPU")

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

    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id

    eos_ids = set(eos if isinstance(eos, list) else [eos])
    eos_ids.discard(None)

    records = []

    for case in CASES:
        print(f"\n测试：{case['name']}")

        messages = [
            {"role": "system", "content": "你是一个简洁、友好的助手。"},
            {"role": "user", "content": case["prompt"]},
        ]

        # 分词和输入传输均在计时之外完成。
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda")

        prompt_length = inputs["input_ids"].shape[1]

        def run_uncached():
            return greedy_decode(
                model,
                inputs["input_ids"],
                inputs["attention_mask"],
                eos_ids,
            )

        def run_cached():
            return greedy_decode_cached(
                model,
                inputs["input_ids"],
                inputs["attention_mask"],
                eos_ids,
            )

        def run_generate():
            return model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                repetition_penalty=1.0,
                no_repeat_ngram_size=0,
                temperature=None,
                top_p=None,
                top_k=None,
                eos_token_id=eos,
                pad_token_id=tokenizer.eos_token_id,
                bos_token_id=tokenizer.bos_token_id,
            )

        methods = {
            "manual_no_cache": run_uncached,
            "manual_cache": run_cached,
            "hf_generate_cache": run_generate,
        }
        names = list(methods)

        # 以开启缓存的 generate() 为输出对照。
        expected = run_generate().cpu()
        new_tokens = expected.shape[1] - prompt_length

        if new_tokens <= 0:
            raise RuntimeError("没有生成新 token，无法计算吞吐量")

        print("预热中……")
        for _ in range(WARMUP_ROUNDS):
            for name in names:
                output = methods[name]()
                if not torch.equal(output.cpu(), expected):
                    raise RuntimeError(
                        f"{case['name']} / {name} 预热输出不一致"
                    )
                del output

        timings = {name: [] for name in names}

        print("正式测量中……")
        for repeat in range(REPEATS):
            # 轮换执行顺序，减小固定先后顺序造成的偏差。
            offset = repeat % len(names)
            order = names[offset:] + names[:offset]

            for name in order:
                torch.cuda.synchronize()
                start = time.perf_counter()

                output = methods[name]()

                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start

                # 正确性检查在计时结束后执行。
                if not torch.equal(output.cpu(), expected):
                    raise RuntimeError(
                        f"{case['name']} / {name} 测量输出不一致"
                    )

                timings[name].append(elapsed)
                del output

        summaries = {}

        for name in names:
            samples = timings[name]
            median_seconds = statistics.median(samples)

            summaries[name] = {
                "seconds": samples,
                "median_seconds": median_seconds,
                "min_seconds": min(samples),
                "max_seconds": max(samples),
                "tokens_per_second": new_tokens / median_seconds,
            }

        baseline = summaries["hf_generate_cache"]["median_seconds"]

        for name in names:
            summary = summaries[name]
            summary["speedup_vs_hf_generate_cache"] = (
                baseline / summary["median_seconds"]
            )

            print(
                f"{name:20s} "
                f"{summary['median_seconds']:.3f} 秒 | "
                f"{summary['tokens_per_second']:.1f} token/s | "
                f"相对 HF {summary['speedup_vs_hf_generate_cache']:.2f}x"
            )

        records.append({
            "name": case["name"],
            "prompt": case["prompt"],
            "input_tokens": prompt_length,
            "output_tokens_including_eos": new_tokens,
            "all_outputs_match": True,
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
        "max_new_tokens": MAX_NEW_TOKENS,
        "warmup_rounds_per_method_per_case": WARMUP_ROUNDS,
        "measurement_rounds": REPEATS,
        "timing_scope": (
            "generation call including prefill and decoding; "
            "excluding loading, tokenization and text decoding"
        ),
        "cases": records,
    }

    path = Path("results/decoding_benchmark_warmup10.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n测速完成，原始测量和环境信息已保存：{path}")


if __name__ == "__main__":
    main()