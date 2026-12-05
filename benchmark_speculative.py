import json
import platform
import statistics
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import speculative_decode as original
from speculative_decode_cached import speculative_greedy_cached
from validate_decoding import CASES


MAX_NEW_TOKENS = 32
WARMUP_ROUNDS = 10
REPEATS = 12
DRAFT_LENGTHS = [1, 2, 4]


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA GPU")

    tokenizer = AutoTokenizer.from_pretrained(
        original.TARGET_ID,
        cache_dir=original.CACHE_DIR,
    )
    draft_tokenizer = AutoTokenizer.from_pretrained(
        original.DRAFT_ID,
        cache_dir=original.CACHE_DIR,
    )

    if tokenizer.get_vocab() != draft_tokenizer.get_vocab():
        raise ValueError("两个分词器的 token 编号映射不同")

    def load_model(model_id):
        return AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.float16,
            device_map="cuda",
            cache_dir=original.CACHE_DIR,
            use_kernels=False,
        ).eval()

    print("加载起草模型……")
    draft = load_model(original.DRAFT_ID)

    print("加载目标模型……")
    target = load_model(original.TARGET_ID)

    eos = target.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id

    eos_ids = set(eos if isinstance(eos, list) else [eos])
    eos_ids.discard(None)

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation": "draft_last_logits_v1",
        "draft_logits_to_keep": 1,
        "target_logits_to_keep": 0,
        "profiling_enabled": False,
        "draft_model": original.DRAFT_ID,
        "target_model": original.TARGET_ID,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "float16",
        "batch_size": 1,
        "max_new_tokens": MAX_NEW_TOKENS,
        "warmup_rounds": WARMUP_ROUNDS,
        "measurement_rounds": REPEATS,
        "draft_lengths": DRAFT_LENGTHS,
        "both_models_resident": True,
        "timing_scope": (
            "Full generation including prefill, drafting, verification, "
            "cache management and Python bookkeeping; excluding loading, "
            "tokenization, output checks and printing"
        ),
        "complete": False,
        "cases": [],
    }

    # 每次运行使用不同文件名，保留历史实验。
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_path = Path(f"results/speculative_benchmark_{stamp}.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def save_report():
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    save_report()
    print("本次实现:", report["implementation"])
    print("本次结果文件:", output_path)

    for case in CASES:
        print(f"\n提示：{case['name']}")

        messages = [
            {"role": "system", "content": "你是一个简洁、友好的助手。"},
            {"role": "user", "content": case["prompt"]},
        ]
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda")

        input_ids = inputs["input_ids"]
        prompt_length = input_ids.shape[1]

        def run_target():
            ids = target.generate(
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
            return ids, None

        def run_speculative(length):
            return speculative_greedy_cached(
                draft,
                target,
                input_ids,
                eos_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                draft_length=length,
                verbose=False,
                profile=False,
            )

        methods = {"target_only": run_target}
        for length in DRAFT_LENGTHS:
            methods[f"spec_k{length}"] = partial(
                run_speculative, length
            )
        names = list(methods)

        # 参考输出的生成与传输不计入测速。
        reference, _ = run_target()
        expected = reference.cpu()
        del reference

        output_tokens = expected.shape[1] - prompt_length
        assert output_tokens > 0

        case_record = {
            "name": case["name"],
            "prompt": case["prompt"],
            "input_tokens": prompt_length,
            "output_tokens_including_eos": output_tokens,
            "reference_token_ids": expected[0, prompt_length:].tolist(),
            "samples": [],
            "complete": False,
        }
        report["cases"].append(case_record)

        def check_output(name, ids, phase):
            if not torch.equal(ids.cpu(), expected):
                case_record["failure"] = {
                    "method": name,
                    "phase": phase,
                    "actual_token_ids": ids[0, prompt_length:].tolist(),
                }
                save_report()
                raise RuntimeError(
                    f"{case['name']} / {name} 输出不一致；已保存报告"
                )

        print("预热中……")
        for warmup in range(WARMUP_ROUNDS):
            offset = warmup % len(names)
            order = names[offset:] + names[:offset]

            for name in order:
                ids, trace = methods[name]()
                check_output(name, ids, "warmup")
                del ids, trace

        print("正式测量中……")
        for repeat in range(REPEATS):
            # 轮换执行顺序，减少固定先后顺序带来的偏差。
            offset = repeat % len(names)
            order = names[offset:] + names[:offset]

            for order_position, name in enumerate(order):
                torch.cuda.synchronize()
                started = time.perf_counter()

                ids, trace = methods[name]()

                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started

                # 检查、汇总和打印都在计时结束后进行。
                check_output(name, ids, "measurement")

                sample = {
                    "repeat": repeat + 1,
                    "order_position": order_position + 1,
                    "method": name,
                    "seconds": elapsed,
                    "output_match": True,
                }

                if trace is not None:
                    drafted = sum(r["drafted"] for r in trace)
                    accepted = sum(r["accepted"] for r in trace)
                    sample.update({
                        "drafted_tokens": drafted,
                        "accepted_tokens": accepted,
                        "acceptance_rate": (
                            accepted / drafted if drafted else 0.0
                        ),
                        "target_verification_calls": len(trace),
                    })

                case_record["samples"].append(sample)
                del ids, trace

        summaries = {}

        for name in names:
            seconds = [
                sample["seconds"]
                for sample in case_record["samples"]
                if sample["method"] == name
            ]
            median = statistics.median(seconds)

            summaries[name] = {
                "median_seconds": median,
                "min_seconds": min(seconds),
                "max_seconds": max(seconds),
                "tokens_per_second": output_tokens / median,
            }

        baseline_seconds = summaries["target_only"]["median_seconds"]

        for name in names:
            item = summaries[name]
            speedup = baseline_seconds / item["median_seconds"]
            item["speedup_vs_target_only"] = speedup

            print(
                f"{name:12s} "
                f"{item['median_seconds']:.3f} 秒 | "
                f"{item['tokens_per_second']:.1f} token/s | "
                f"相对目标模型 {speedup:.2f}x | "
                f"范围 {item['min_seconds']:.3f}"
                f"～{item['max_seconds']:.3f} 秒"
            )

        case_record["summaries"] = summaries
        case_record["complete"] = True
        save_report()

    report["complete"] = True
    save_report()
    print("\n全部测速完成，输出检查均通过。")
    print("报告已保存:", output_path)


if __name__ == "__main__":
    main()