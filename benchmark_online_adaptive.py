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

import online_adaptive
import adaptive_policy
import calibrate_target_cost as calibration_impl
import speculative_decode as original
import speculative_decode_cached as cached_impl
from adaptive_policy import AdaptiveDraftController
from validate_decoding import CASES


MAX_NEW_TOKENS = 32
WARMUP_ROUNDS = 10
REPEATS = 20
ONLINE_CALIBRATION_STEPS = 3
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



def effective_costs(request_seconds, external_calibration_seconds, count):
    """Online cost is already inside measured request latency. Never charge it twice."""
    required = {"hf_target", "manual_target", "spec_k1", "external_adaptive", "online_adaptive"}
    if set(request_seconds) != required:
        raise ValueError("缺少或多出比较方法")
    if type(count) is not int or count < 1:
        raise ValueError("请求数必须为正整数")
    if not math.isfinite(external_calibration_seconds) or external_calibration_seconds < 0:
        raise ValueError("外部校准成本无效")
    if any(not math.isfinite(v) or v <= 0 for v in request_seconds.values()):
        raise ValueError("请求耗时必须为有限正数")
    effective = dict(request_seconds)
    effective["external_adaptive"] += external_calibration_seconds / count
    return {
        "requests": count,
        "seconds_per_request": effective,
        "estimated_total_seconds": {name: value * count for name, value in effective.items()},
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
    output_path = Path(f"results/online_comparison_{stamp}.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "draft_model": original.DRAFT_ID, "target_model": original.TARGET_ID,
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "dtype": "float16", "batch_size": 1,
        "both_models_resident": True, "max_new_tokens": MAX_NEW_TOKENS,
        "order_schedule": "Cyclic rotation; 20 repeats place each of five methods in each order position four times",
        "warmup_rounds": WARMUP_ROUNDS, "measurement_rounds": REPEATS,
        "policy": POLICY,
        "online_calibration_decode_steps": ONLINE_CALIBRATION_STEPS,
        "source_sha256": {
            name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for name, module in [
                ("benchmark", __import__(__name__)), ("online", online_adaptive),
                ("decoder", cached_impl), ("policy", adaptive_policy),
                ("calibration", calibration_impl),
            ]
        },
        "request_timing_scope": (
            "Full generation with fresh caches, including controller creation, prefill, "
            "drafting, verification, fallback, synchronization and trace construction; "
            "including online calibration for online_adaptive; excluding tokenization, "
            "output checks, printing and model loading. External diagnostic calibration "
            "is charged separately ONLY to external_adaptive. Not full application latency."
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
            "only to external_adaptive strategy; this is not a minimal production calibration."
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
            if name == "online_adaptive":
                ids, info = online_adaptive.online_adaptive_greedy(
                    draft, target, inputs["input_ids"], eos_ids,
                    max_new_tokens=MAX_NEW_TOKENS,
                    calibration_decode_steps=ONLINE_CALIBRATION_STEPS,
                    **{k: v for k, v in POLICY.items() if k != "skip_initial_rounds"},
                    verbose=False,
                )
                return ids, info["continuation_trace"], info
            if name == "manual_target":
                controller = TargetOnlyController()
            elif name == "external_adaptive":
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

        names = ["hf_target", "manual_target", "spec_k1", "external_adaptive", "online_adaptive"]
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
                if name == "external_adaptive":
                    sample["controller_final"] = controller.snapshot()
                    sample["fallback_executed"] = sample["target_only_steps"] > 0
                if name == "online_adaptive":
                    info = controller
                    sample["online_diagnostics"] = info
                    sample["target_forward_calls"] += len(info["calibration_steps"])
                    sample["controller_final"] = info["controller_final"]
                    sample["fallback_executed"] = sample["target_only_steps"] > 0
                    assert info["calibration_generated_tokens"] + sum(r["emitted"] for r in trace) == output_tokens
                    assert info["calibration_token_ids"] == expected[0, prompt_length:prompt_length + info["calibration_generated_tokens"]].tolist()
                entry["samples"].append(sample)
                del ids, trace, controller
            save()
            if (repeat + 1) % 5 == 0:
                print(f"  已完成 {repeat + 1}/{REPEATS} 轮")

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
        entry["fallback_requests"] = {}
        for method in ("external_adaptive", "online_adaptive"):
            subset = [s for s in entry["samples"] if s["method"] == method]
            fallback_count = sum(s["fallback_executed"] for s in subset)
            entry["fallback_requests"][method] = fallback_count
            print(f"{method} 实际回退：{fallback_count}/{REPEATS}")
        online_samples = [s["online_diagnostics"] for s in entry["samples"] if s["method"] == "online_adaptive"]
        estimates = [s["calibration_decode_seconds_per_token"] for s in online_samples if s["calibration_decode_seconds_per_token"] is not None]
        if estimates:
            print(f"请求内目标成本估计范围：{min(estimates)*1000:.2f}～{max(estimates)*1000:.2f} ms/token")
        entry["paired_ratios"] = {}
        for baseline in ("hf_target", "manual_target", "spec_k1", "external_adaptive"):
            ratios = []
            for repeat in range(1, REPEATS + 1):
                paired = {s["method"]: s["seconds"] for s in entry["samples"] if s["repeat"] == repeat}
                ratios.append(paired[baseline] / paired["online_adaptive"])
            entry["paired_ratios"][baseline] = {
                "ratios": ratios, "median": statistics.median(ratios),
                "online_faster_rounds": sum(r > 1 for r in ratios),
                "note": "Same-cycle sequential calls, not simultaneous measurements; no external calibration charged here.",
            }
        comparison = entry["paired_ratios"]["manual_target"]
        print(
            f"请求内校准相对手写目标：配对速度比中位数 {comparison['median']:.3f}x，"
            f"更快轮数 {comparison['online_faster_rounds']}/{REPEATS}（仅描述性统计）"
        )
        entry["summaries"] = summaries
        entry["complete"] = True
        save()

    means = {
        name: statistics.mean(c["summaries"][name]["median_seconds"] for c in report["cases"])
        for name in names
    }
    accounting = {
        "estimator": "Arithmetic mean of per-prompt medians; equal prompt probabilities",
        "assumptions": "One external calibration per N requests; stationary costs. Analytical estimates, not measured request streams. Shared loading and benchmark warmups excluded.",
        "mean_of_case_medians_seconds": means,
        "amortization": [],
    }
    print("\n计入外部校准的等权提示混合估算（不是实际请求流）：")
    for count in AMORTIZATION_COUNTS:
        row = effective_costs(means, calibration_seconds, count)
        accounting["amortization"].append(row)
        print(f"\nN={count}:")
        for method, effective in row["seconds_per_request"].items():
            print(f"  {method:18s} {effective:.4f} 秒/请求 | 相对 HF {means['hf_target']/effective:.3f}x")
    report["cost_accounting"] = accounting
    report["complete"] = True
    save()
    print("\n全部预热和正式测量输出检查通过。")
    print("报告已保存:", output_path)


if __name__ == "__main__":
    main()
