import hashlib
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import speculative_decode as original
import speculative_decode_cached as cached_impl
from validate_decoding import CASES


MAX_NEW_TOKENS = 32
WARMUP_PAIRS = 10
MEASUREMENT_PAIRS = 12
DRAFT_LENGTHS = [1, 2, 4]


def summarize(values):
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA GPU")

    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(
        original.TARGET_ID, cache_dir=original.CACHE_DIR
    )
    draft_tokenizer = AutoTokenizer.from_pretrained(
        original.DRAFT_ID, cache_dir=original.CACHE_DIR
    )
    if tokenizer.get_vocab() != draft_tokenizer.get_vocab():
        raise ValueError("两个分词器的 token 编号映射不同")

    def load_model(model_id):
        return AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.float16,
            device_map="cuda:0",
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

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_path = Path(f"results/logits_ab_{stamp}.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "draft_logits_0_vs_1_paired",
        "implementation_sha256": hashlib.sha256(
            Path(cached_impl.__file__).read_bytes()
        ).hexdigest(),
        "draft_model": original.DRAFT_ID,
        "target_model": original.TARGET_ID,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "dtype": "float16",
        "batch_size": 1,
        "max_new_tokens": MAX_NEW_TOKENS,
        "draft_lengths": DRAFT_LENGTHS,
        "draft_logits_to_keep_values": [0, 1],
        "target_logits_to_keep": 0,
        "warmup_pairs_per_group": WARMUP_PAIRS,
        "measurement_pairs_per_group": MEASUREMENT_PAIRS,
        "order": "Alternate 0->1 and 1->0 within each case/k group",
        "both_models_resident": True,
        "profile": False,
        "timing_scope": (
            "Full speculative generation with fresh caches, including prefill, "
            "drafting, verification and bookkeeping; excluding model loading, "
            "tokenization, correctness checks and report writes"
        ),
        "interpretation": (
            "Speed ratio is time(logits=0)/time(logits=1), not speedup "
            "versus target-only generation. Includes changed argmax work."
        ),
        "groups": [],
        "complete": False,
    }

    def save_report():
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    save_report()
    print("报告文件:", output_path)

    for case_index, case in enumerate(CASES):
        inputs = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "你是一个简洁、友好的助手。"},
                {"role": "user", "content": case["prompt"]},
            ],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)
        input_ids = inputs["input_ids"]
        prompt_length = input_ids.shape[1]

        # 目标模型仅提供正确性参考，不参与本次速度比的计算。
        reference = target.generate(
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
        ).cpu()
        output_tokens = reference.shape[1] - prompt_length

        for length_index, length in enumerate(DRAFT_LENGTHS):
            print(f"\n提示：{case['name']}，草稿长度={length}")
            group = {
                "name": case["name"],
                "prompt": case["prompt"],
                "draft_length": length,
                "input_tokens": prompt_length,
                "output_tokens_including_eos": output_tokens,
                "reference_token_ids": reference[0, prompt_length:].tolist(),
                "pairs": [],
                "complete": False,
            }
            report["groups"].append(group)
            expected_trace = None

            def run(mode):
                return cached_impl.speculative_greedy_cached(
                    draft,
                    target,
                    input_ids,
                    eos_ids,
                    max_new_tokens=MAX_NEW_TOKENS,
                    draft_length=length,
                    verbose=False,
                    profile=False,
                    draft_logits_to_keep=mode,
                )

            def check(ids, trace, mode, phase):
                nonlocal expected_trace
                output_match = torch.equal(ids.cpu(), reference)
                trace_match = expected_trace is None or trace == expected_trace
                if not output_match or not trace_match:
                    group["failure"] = {
                        "mode": mode,
                        "phase": phase,
                        "output_match": output_match,
                        "trace_match": trace_match,
                        "actual_token_ids": ids[0, prompt_length:].tolist(),
                        "actual_trace": trace,
                    }
                    save_report()
                    raise RuntimeError(
                        "输出或逐轮记录不同，停止性能归因；详情已保存。"
                    )
                if expected_trace is None:
                    expected_trace = trace
                    group["reference_trace"] = trace

            def order_for(index):
                # 每组两种模式先执行的次数相等，且不同组交换起始顺序。
                return [0, 1] if (index + case_index + length_index) % 2 == 0 else [1, 0]

            print("预热中……")
            for warmup in range(WARMUP_PAIRS):
                for mode in order_for(warmup):
                    ids, trace = run(mode)
                    check(ids, trace, mode, "warmup")
                    del ids, trace

            print("正式配对测量中……")
            for repeat in range(MEASUREMENT_PAIRS):
                order = order_for(repeat)
                times = {}
                for mode in order:
                    torch.cuda.synchronize(device)
                    started = time.perf_counter()
                    ids, trace = run(mode)
                    torch.cuda.synchronize(device)
                    elapsed = time.perf_counter() - started

                    # CPU 拷贝、正确性检查与汇总均放在计时之外。
                    check(ids, trace, mode, "measurement")
                    times[str(mode)] = elapsed
                    del ids, trace

                group["pairs"].append({
                    "repeat": repeat + 1,
                    "order": order,
                    "seconds": times,
                    "speed_ratio_0_over_1": times["0"] / times["1"],
                    "saved_seconds": times["0"] - times["1"],
                    "output_and_trace_match": True,
                })

            summaries = {}
            for mode in (0, 1):
                stats = summarize([p["seconds"][str(mode)] for p in group["pairs"]])
                summaries[str(mode)] = {
                    "median_seconds": stats["median"],
                    "min_seconds": stats["min"],
                    "max_seconds": stats["max"],
                    "tokens_per_second": output_tokens / stats["median"],
                }
                print(
                    f"logits_to_keep={mode}: {stats['median']:.3f} 秒 | "
                    f"范围 {stats['min']:.3f}～{stats['max']:.3f} 秒"
                )

            median0 = summaries["0"]["median_seconds"]
            median1 = summaries["1"]["median_seconds"]
            pair_ratios = summarize([p["speed_ratio_0_over_1"] for p in group["pairs"]])
            savings = summarize([p["saved_seconds"] for p in group["pairs"]])
            wins = sum(p["saved_seconds"] > 0 for p in group["pairs"])
            group["summaries"] = summaries
            group["paired_speed_ratio"] = pair_ratios
            group["paired_saved_seconds"] = savings
            group["ratio_of_median_times"] = median0 / median1
            group["last_logits_faster_pairs"] = wins
            group["complete"] = True
            save_report()
            print(
                f"配对速度比中位数：{pair_ratios['median']:.3f}x | "
                f"耗时中位数之比：{median0 / median1:.3f}x"
            )
            print(
                f"配对节省时间中位数：{savings['median'] * 1000:.2f} ms | "
                f"最后位置模式更快：{wins}/{MEASUREMENT_PAIRS} 对"
            )

    report["complete"] = True
    save_report()
    print("\n全部 15 组完成，输出与逐轮记录检查均通过。")
    print("速度比大于 1 表示 logits_to_keep=1 更快；这不是相对目标模型的加速比。")
    print("报告已保存:", output_path)


if __name__ == "__main__":
    main()
