import argparse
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

import adaptive_policy
import delayed_adaptive
import online_adaptive
import speculative_decode as original
import speculative_decode_cached as cached
from benchmark_online_adaptive import TargetOnlyController, summarize
from validate_decoding import CASES


METHODS = ["hf_target", "manual_target", "online4", "delay4_gate", "delay8_gate", "delay12_gate"]
THRESHOLDS = {"delay4_gate": 4, "delay8_gate": 8, "delay12_gate": 12}
WARMUPS = 6
REPEATS = 24
MIN_REMAINING = 8


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        raise ValueError("生成上限必须为正整数")
    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA GPU")
    tokenizer = AutoTokenizer.from_pretrained(original.TARGET_ID, cache_dir=original.CACHE_DIR)
    draft_tokenizer = AutoTokenizer.from_pretrained(original.DRAFT_ID, cache_dir=original.CACHE_DIR)
    if tokenizer.get_vocab() != draft_tokenizer.get_vocab():
        raise ValueError("两个分词器的 token 映射不同")

    def load(model_id):
        return AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.float16, device_map="cuda",
            cache_dir=original.CACHE_DIR, use_kernels=False,
        ).eval()

    print("加载起草模型……")
    draft = load(original.DRAFT_ID)
    print("加载目标模型……")
    target = load(original.TARGET_ID)
    eos = target.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    eos_ids.discard(None)

    def hf(inputs):
        return target.generate(
            **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
            num_beams=1, use_cache=True, repetition_penalty=1.0,
            no_repeat_ngram_size=0, temperature=None, top_p=None, top_k=None,
            eos_token_id=eos, pad_token_id=tokenizer.eos_token_id,
            bos_token_id=tokenizer.bos_token_id,
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    mode = "validation" if args.validate_only else "benchmark"
    path = Path(f"results/delayed_entry_{mode}_{stamp}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode, "max_new_tokens": args.max_new_tokens,
        "draft_model": original.DRAFT_ID, "target_model": original.TARGET_ID,
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "transformers": transformers.__version__, "python": platform.python_version(),
        "cuda_runtime": torch.version.cuda, "dtype": "float16", "batch_size": 1,
        "both_models_resident": True, "methods": METHODS,
        "switch_thresholds": THRESHOLDS, "min_remaining_tokens": MIN_REMAINING,
        "cost_sample_window": 3,
        "warmups": 0 if args.validate_only else WARMUPS,
        "repeats": 1 if args.validate_only else REPEATS,
        "timing_scope": "Entire generation call, including useful target prefix, timing, draft prefill, controller and cache handoff. Excludes model loading, tokenization, reference generation, checks and JSON writes. No external calibration.",
        "limitations": [
            "Five development prompts; not held-out evaluation.",
            "Remaining budget is not predicted remaining answer length.",
            "Threshold choices are exploratory; selecting the best on these prompts is tuning, not generalization evidence.",
            "Cost estimates use the most recent three target decode steps, excluding prefill.",
        ],
        "source_sha256": {
            Path(module.__file__).name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in (delayed_adaptive, online_adaptive, cached, adaptive_policy)
        },
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cases": [], "complete": False,
    }

    def save():
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    save()
    print("报告文件:", path)
    for case_index, case in enumerate(CASES):
        print(f"\n提示：{case['name']}")
        inputs = tokenizer.apply_chat_template(
            [{"role": "system", "content": "你是一个简洁、友好的助手。"},
             {"role": "user", "content": case["prompt"]}],
            tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
        ).to("cuda")
        prompt_length = inputs["input_ids"].shape[1]
        expected = hf(inputs).cpu()
        output_tokens = expected.shape[1] - prompt_length
        entry = {
            **case, "input_tokens": prompt_length, "output_tokens": output_tokens,
            "reference_token_ids": expected[0, prompt_length:].tolist(),
            "samples": [], "complete": False,
        }
        report["cases"].append(entry)

        def run(name):
            if name == "hf_target":
                return hf(inputs), None
            if name == "manual_target":
                ids, trace = cached.speculative_greedy_cached(
                    draft, target, inputs["input_ids"], eos_ids,
                    max_new_tokens=args.max_new_tokens, draft_length=1, verbose=False,
                    controller=TargetOnlyController(),
                )
                return ids, {"continuation_trace": trace, "calibration_generated_tokens": 0}
            common = dict(max_new_tokens=args.max_new_tokens, draft_length=1, verbose=False)
            if name == "online4":
                return online_adaptive.online_adaptive_greedy(
                    draft, target, inputs["input_ids"], eos_ids, **common,
                )
            return delayed_adaptive.delayed_adaptive_greedy(
                draft, target, inputs["input_ids"], eos_ids, **common,
                switch_after_tokens=THRESHOLDS[name], min_remaining_tokens=MIN_REMAINING,
            )

        def check(ids, detail, label):
            actual = ids.cpu()
            valid = torch.equal(actual, expected)
            if detail is not None:
                prefix_count = detail["calibration_generated_tokens"]
                trace = detail["continuation_trace"]
                valid = valid and prefix_count + sum(r["emitted"] for r in trace) == output_tokens
                if "calibration_token_ids" in detail:
                    valid = valid and detail["calibration_token_ids"] == actual[0, prompt_length:prompt_length + prefix_count].tolist()
            if not valid:
                report["failure"] = {"where": label, "actual": actual[0].tolist(), "detail": detail}
                save()
                raise AssertionError("输出或计数不一致：" + label)

        def order(index):
            offset = (index + case_index) % len(METHODS)
            return METHODS[offset:] + METHODS[:offset]

        if not args.validate_only:
            print("预热中……")
            for warmup in range(WARMUPS):
                for name in order(warmup):
                    ids, detail = run(name)
                    check(ids, detail, name + "/warmup")
                    del ids, detail
            print("正式测量中……")
        for repeat in range(1 if args.validate_only else REPEATS):
            for position, name in enumerate(order(repeat)):
                torch.cuda.synchronize()
                started = time.perf_counter()
                ids, detail = run(name)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - started
                check(ids, detail, name)
                trace = [] if detail is None else detail["continuation_trace"]
                drafted = sum(r["drafted"] for r in trace)
                fallback_steps = sum(r.get("mode") == "target_only" for r in trace)
                reason = (detail or {}).get("entry_reason", "original_method")
                sample = {
                    "method": name, "repeat": repeat + 1, "order_position": position + 1,
                    "output_match": True, "drafted_tokens": drafted,
                    "draft_started": drafted > 0, "target_only_continuation_steps": fallback_steps,
                    "entry_reason": reason, "details": detail,
                }
                if not args.validate_only:
                    sample["seconds"] = seconds
                entry["samples"].append(sample)
                if args.validate_only:
                    print(f"  {name:16s} 一致=True | 启动起草={drafted > 0} | 原因={reason}")
                del ids, detail
            save()
            if not args.validate_only and (repeat + 1) % 6 == 0:
                print(f"  完成 {repeat + 1}/{REPEATS} 轮")

        if not args.validate_only:
            summaries = {
                name: summarize([s["seconds"] for s in entry["samples"] if s["method"] == name], output_tokens)
                for name in METHODS
            }
            entry["summaries"] = summaries
            for name in METHODS:
                summary = summaries[name]
                summary["speedup_vs_manual"] = summaries["manual_target"]["median_seconds"] / summary["median_seconds"]
                summary["speedup_vs_online4"] = summaries["online4"]["median_seconds"] / summary["median_seconds"]
                subset = [s for s in entry["samples"] if s["method"] == name]
                summary["draft_started_requests"] = sum(s["draft_started"] for s in subset)
                print(
                    f"{name:16s} {summary['median_seconds']:.3f} 秒 | "
                    f"相对手写目标 {summary['speedup_vs_manual']:.3f}x | "
                    f"相对旧 online4 {summary['speedup_vs_online4']:.3f}x | "
                    f"启动起草 {summary['draft_started_requests']}/{REPEATS} | "
                    f"范围 {summary['min_seconds']:.3f}～{summary['max_seconds']:.3f}"
                )
        entry["complete"] = True
        save()
    if not args.validate_only:
        report["mean_of_case_medians"] = {
            name: statistics.mean(c["summaries"][name]["median_seconds"] for c in report["cases"])
            for name in METHODS
        }
        print("\n五条提示等权：各提示耗时中位数的平均值")
        for name, value in report["mean_of_case_medians"].items():
            print(f"{name:16s} {value:.4f} 秒/请求")
    report["complete"] = True
    save()
    print("\n全部输出与计数检查通过。")
    print("报告已保存:", path)


if __name__ == "__main__":
    main()
