import hashlib
import json
import math
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import adaptive_policy
import calibrate_target_cost as calibration_impl
import speculative_decode as original
import speculative_decode_cached as cached_impl
from adaptive_policy import AdaptiveDraftController
from validate_decoding import CASES


MAX_NEW_TOKENS = 32
WARMUP_ROUNDS = 10
REPEATS = 12
AMORTIZATION_COUNTS = [1, 5, 10, 100, 1000]
POLICY = dict(
    draft_length=1, min_probe_rounds=3, window_size=6,
    min_speedup=1.05, skip_initial_rounds=1,
)


class TargetOnlyController:
    def choose_draft_length(self):
        return 0

    def observe(self, *args):
        raise AssertionError("目标模型独立路径不应出现起草观测")


def cost_accounting(calibration_seconds, adaptive_seconds, baseline_seconds, count):
    """平均请求耗时的估算模型；不是实际执行 count 个请求的测量。"""
    if count < 1 or int(count) != count:
        raise ValueError("请求数必须为正整数")
    if not all(math.isfinite(x) for x in (calibration_seconds, adaptive_seconds, baseline_seconds)):
        raise ValueError("耗时必须有限")
    if calibration_seconds < 0 or adaptive_seconds <= 0 or baseline_seconds <= 0:
        raise ValueError("耗时取值无效")
    effective = adaptive_seconds + calibration_seconds / count
    saving = baseline_seconds - adaptive_seconds
    return {
        "requests": count,
        "adaptive_total_seconds_estimate": calibration_seconds + count * adaptive_seconds,
        "baseline_total_seconds_estimate": count * baseline_seconds,
        "adaptive_seconds_per_request_with_calibration": effective,
        "speedup_including_calibration": baseline_seconds / effective,
        "strict_break_even_requests_estimate": (
            math.floor(calibration_seconds / saving) + 1 if saving > 0 else None
        ),
    }


def summarize(seconds, output_tokens):
    median = statistics.median(seconds)
    return {
        "median_seconds": median, "min_seconds": min(seconds),
        "max_seconds": max(seconds), "tokens_per_second": output_tokens / median,
    }


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA GPU")
    if calibration_impl.MAX_NEW_TOKENS != MAX_NEW_TOKENS:
        raise ValueError("校准与测试生成上限不一致")

    tokenizer = AutoTokenizer.from_pretrained(original.TARGET_ID, cache_dir=original.CACHE_DIR)
    draft_tokenizer = AutoTokenizer.from_pretrained(original.DRAFT_ID, cache_dir=original.CACHE_DIR)
    if tokenizer.get_vocab() != draft_tokenizer.get_vocab():
        raise ValueError("分词器映射不一致")

    def load_model(model_id):
        return AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.float16, device_map="cuda",
            cache_dir=original.CACHE_DIR, use_kernels=False,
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

    def tokenize(prompt):
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "你是一个简洁、友好的助手。"},
                {"role": "user", "content": prompt},
            ],
            tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to("cuda")

    def hf_generate(inputs):
        return target.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False, num_beams=1, use_cache=True,
            repetition_penalty=1.0, no_repeat_ngram_size=0,
            temperature=None, top_p=None, top_k=None,
            eos_token_id=eos, pad_token_id=tokenizer.eos_token_id,
            bos_token_id=tokenizer.bos_token_id,
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_path = Path(f"results/adaptive_benchmark_{stamp}.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "draft_model": original.DRAFT_ID, "target_model": original.TARGET_ID,
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "dtype": "float16", "batch_size": 1,
        "both_models_resident": True, "max_new_tokens": MAX_NEW_TOKENS,
        "warmup_rounds": WARMUP_ROUNDS, "measurement_rounds": REPEATS,
        "policy": POLICY,
        "source_sha256": {
            name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for name, module in [
                ("decoder", cached_impl), ("policy", adaptive_policy),
                ("calibration", calibration_impl),
            ]
        },
        "request_timing_scope": (
            "Full generation with fresh caches, including controller creation, prefill, "
            "drafting, verification, fallback, synchronization and trace construction; "
            "excluding tokenization, output checks, printing, model loading and calibration. "
            "Calibration is charged separately."
        ),
        "limitations": [
            "Five development prompts, not a held-out generalization evaluation.",
            "Both models resident even for target-only baselines.",
            "Adaptive round synchronization is included in measured request time.",
            "Calibration is collected once and fixed for this run; it may become stale.",
            "Amortization is an equal-prompt-mixture estimate, not a measured service run.",
        ],
        "calibration": {"cases": [], "complete": False},
        "cases": [], "complete": False,
    }

    def save():
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    def check(ids, expected, label):
        if not torch.equal(ids.cpu(), expected):
            report["failure"] = {
                "where": label, "actual_ids": ids[0].tolist(),
                "expected_ids": expected[0].tolist(),
            }
            save()
            raise AssertionError("输出不一致，已保留报告：" + label)

    save()
    print("本次报告:", output_path)
    print("\n本次运行内重新校准……")
    torch.cuda.synchronize()
    calibration_started = time.perf_counter()
    for name, prompt in calibration_impl.CALIBRATION_CASES:
        inputs = tokenize(prompt)
        expected = hf_generate(inputs).cpu()
        entry = {"name": name, "prompt": prompt, "input_tokens": inputs["input_ids"].shape[1], "samples": []}
        report["calibration"]["cases"].append(entry)
        for _ in range(calibration_impl.WARMUP_ROUNDS):
            ids, detail = calibration_impl.measure_target(target, inputs["input_ids"], eos_ids)
            check(ids, expected, name + "/warmup")
            del ids, detail
        for repeat in range(calibration_impl.REPEATS):
            ids, detail = calibration_impl.measure_target(target, inputs["input_ids"], eos_ids)
            check(ids, expected, name + "/measurement")
            detail.update({"repeat": repeat + 1, "output_match": True})
            entry["samples"].append(detail)
            del ids
        costs = [s["decode_seconds_per_token"] for s in entry["samples"] if s["decode_seconds_per_token"] is not None]
        if not costs:
            save()
            raise RuntimeError("校准提示缺少后续生成 token")
        entry["median_decode_seconds_per_token"] = statistics.median(costs)
        print(f"{name}: {statistics.median(costs) * 1000:.3f} ms/token")
    target_cost = statistics.median(c["median_decode_seconds_per_token"] for c in report["calibration"]["cases"])
    torch.cuda.synchronize()
    calibration_seconds = time.perf_counter() - calibration_started
    report["calibration"].update({
        "complete": True, "target_seconds_per_token": target_cost,
        "wall_seconds": calibration_seconds,
        "warmup_rounds_per_case": calibration_impl.WARMUP_ROUNDS,
        "measurement_rounds_per_case": calibration_impl.REPEATS,
        "scope": (
            "One complete diagnostic calibration: includes tokenization, HF references, "
            "calibration warmups, measurements, correctness checks, aggregation and printing. "
            "Excludes shared model loading and report serialization. Entire cost charged "
            "only to adaptive strategy; this is not a minimal production calibration."
        ),
    })
    save()
    print(f"校准成本：{calibration_seconds:.3f} 秒；候选成本：{target_cost * 1000:.3f} ms/token")

    for case_index, case in enumerate(CASES):
        print(f"\n提示：{case['name']}")
        inputs = tokenize(case["prompt"])
        prompt_length = inputs["input_ids"].shape[1]
        expected = hf_generate(inputs).cpu()
        output_tokens = expected.shape[1] - prompt_length

        def run_method(name):
            if name == "hf_target":
                return hf_generate(inputs), None, None
            if name == "manual_target":
                controller = TargetOnlyController()
            elif name == "adaptive":
                controller = AdaptiveDraftController(target_cost, **POLICY)
            else:
                controller = None
            ids, trace = cached_impl.speculative_greedy_cached(
                draft, target, inputs["input_ids"], eos_ids,
                max_new_tokens=MAX_NEW_TOKENS, draft_length=1,
                verbose=False, profile=False, draft_logits_to_keep=1,
                controller=controller,
            )
            return ids, trace, controller

        names = ["hf_target", "manual_target", "spec_k1", "adaptive"]
        entry = {
            **case, "input_tokens": prompt_length,
            "output_tokens_including_eos": output_tokens,
            "reference_token_ids": expected[0, prompt_length:].tolist(),
            "samples": [], "example_traces": {}, "complete": False,
        }
        report["cases"].append(entry)

        def order_for(index):
            offset = (index + case_index) % len(names)
            return names[offset:] + names[:offset]

        print("预热中……")
        for warmup in range(WARMUP_ROUNDS):
            for name in order_for(warmup):
                ids, trace, controller = run_method(name)
                check(ids, expected, case["name"] + "/" + name + "/warmup")
                del ids, trace, controller
        print("正式测量中……")
        for repeat in range(REPEATS):
            for position, name in enumerate(order_for(repeat)):
                torch.cuda.synchronize()
                started = time.perf_counter()
                ids, trace, controller = run_method(name)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - started
                check(ids, expected, case["name"] + "/" + name + "/measurement")
                sample = {
                    "repeat": repeat + 1, "order_position": position + 1,
                    "method": name, "seconds": seconds, "output_match": True,
                }
                if trace is not None:
                    sample.update({
                        "drafted_tokens": sum(r["drafted"] for r in trace),
                        "accepted_tokens": sum(r["accepted"] for r in trace),
                        "speculative_rounds": sum(r.get("mode", "speculative") == "speculative" for r in trace),
                        "target_only_steps": sum(r.get("mode") == "target_only" for r in trace),
                        "target_forward_calls": len(trace),
                    })
                    if repeat == 0:
                        entry["example_traces"][name] = trace
                if name == "adaptive":
                    sample["controller_final"] = controller.snapshot()
                    sample["fallback_executed"] = sample["target_only_steps"] > 0
                entry["samples"].append(sample)
                del ids, trace, controller

        summaries = {
            name: summarize([s["seconds"] for s in entry["samples"] if s["method"] == name], output_tokens)
            for name in names
        }
        for name in names:
            summary = summaries[name]
            for baseline in ("hf_target", "manual_target"):
                summary["speedup_vs_" + baseline] = summaries[baseline]["median_seconds"] / summary["median_seconds"]
            print(
                f"{name:14s} {summary['median_seconds']:.3f} 秒 | "
                f"{summary['tokens_per_second']:.1f} token/s | "
                f"相对 HF {summary['speedup_vs_hf_target']:.3f}x | "
                f"相对手写目标 {summary['speedup_vs_manual_target']:.3f}x | "
                f"范围 {summary['min_seconds']:.3f}～{summary['max_seconds']:.3f} 秒"
            )
        adaptive_samples = [s for s in entry["samples"] if s["method"] == "adaptive"]
        entry["adaptive_fallback_requests"] = sum(s["fallback_executed"] for s in adaptive_samples)
        entry["summaries"] = summaries
        entry["complete"] = True
        save()
        print(f"自适应实际回退：{entry['adaptive_fallback_requests']}/{REPEATS} 次")

    means = {
        name: statistics.mean(c["summaries"][name]["median_seconds"] for c in report["cases"])
        for name in names
    }
    accounting = {
        "estimator": "Arithmetic mean of per-prompt median request times; equal prompt probabilities",
        "assumptions": (
            "One calibration reused across N sequential requests from the same prompt mix; "
            "stationary performance and calibration validity assumed. Not measured N-request totals. "
            "Benchmark warmups, repetition and model loading excluded for all strategies."
        ),
        "mean_of_case_medians_seconds": means,
        "amortization": {},
    }
    print("\n计入校准成本的估算（五条提示等权，非实际请求流测量）：")
    for baseline in ("hf_target", "manual_target"):
        rows = [cost_accounting(calibration_seconds, means["adaptive"], means[baseline], n) for n in AMORTIZATION_COUNTS]
        accounting["amortization"][baseline] = rows
        print(f"\n对比 {baseline}：")
        for row in rows:
            print(
                f"N={row['requests']:4d} | 自适应含校准 {row['adaptive_seconds_per_request_with_calibration']:.3f} 秒/请求 | "
                f"速度比 {row['speedup_including_calibration']:.3f}x"
            )
        break_even = rows[0]["strict_break_even_requests_estimate"]
        if break_even is None:
            print("本次估计中，自适应请求本身不更快，无法靠摊薄校准成本实现反超。")
        else:
            print(f"按当前点估计，需超过成本平衡点的最少请求数：{break_even}（不保证可复现）")
    report["cost_accounting"] = accounting
    report["complete"] = True
    save()
    print("\n全部预热和正式测量输出检查通过。")
    print("报告已保存:", output_path)


if __name__ == "__main__":
    main()
