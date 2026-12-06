import hashlib
import json
from datetime import datetime, timezone

from freeze_evaluation import ROOT, verify_bundle


class TargetOnlyController:
    def choose_draft_length(self):
        return 0

    def observe(self, *args):
        raise AssertionError("独立目标路径不应进行起草观测")


def compare_tokens(reference, actual):
    position = next((i for i, (a, b) in enumerate(zip(reference, actual)) if a != b), min(len(reference), len(actual)))
    match = reference == actual
    return {
        "output_match": match,
        "reference_length": len(reference), "actual_length": len(actual),
        "common_prefix_tokens": len(reference) if match else position,
        "first_difference_new_token_1based": None if match else position + 1,
        "reference_token_at_difference": None if match or position >= len(reference) else reference[position],
        "actual_token_at_difference": None if match or position >= len(actual) else actual[position],
        "difference_kind": None if match else ("token" if position < min(len(reference), len(actual)) else "length"),
    }


def classify_output(reference, actual, reported_count, budget, prompt_match=True):
    result = compare_tokens(reference, actual)
    errors = []
    if reported_count != len(actual):
        errors.append("emitted_count_mismatch")
    if not 1 <= len(actual) <= budget:
        errors.append("invalid_output_length")
    if not prompt_match:
        errors.append("input_prefix_changed")
    result["accounting_match"] = reported_count == len(actual)
    result["structural_errors"] = errors
    result["status"] = "structural_error" if errors else ("exact_match" if result["output_match"] else "token_mismatch")
    return result


def summarize(report):
    names = [name for name in report["methods"] if name != "hf_target"]
    by_method = {}
    for name in names:
        rows = [m for c in report["cases"] for m in c["methods"] if m["name"] == name]
        by_method[name] = {
            "expected": report["expected_cases"], "attempted": len(rows),
            "exact_match": sum(m["status"] == "exact_match" for m in rows),
            "token_mismatch": sum(m["status"] == "token_mismatch" for m in rows),
            "errors": sum(m["status"] in ("runtime_error", "structural_error") for m in rows),
            "not_executed": report["expected_cases"] - len(rows),
        }
    return {
        "by_method": by_method,
        "attempted": sum(v["attempted"] for v in by_method.values()),
        "exact_match": sum(v["exact_match"] for v in by_method.values()),
        "token_mismatch": sum(v["token_mismatch"] for v in by_method.values()),
        "errors": sum(v["errors"] for v in by_method.values()),
        "not_executed": sum(v["not_executed"] for v in by_method.values()),
    }


def main():
    manifest, suite = verify_bundle()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = ROOT / "results" / f"frozen_consistency_audit_{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest["manifest_sha256"],
        "audit_script_sha256": hashlib.sha256((ROOT / "audit_frozen_evaluation.py").read_bytes()).hexdigest(),
        "purpose": "Strict token-equality audit. Continue token mismatches; stop on accounting/invariant/runtime errors. No performance or quality conclusions.",
        "protocol_deviation": "Separate audit harness continues output mismatches; frozen validator and generation implementations are unchanged.",
        "environment": manifest["environment"], "models": manifest["models"],
        "methods": manifest["methods"], "expected_cases": len(suite["cases"]),
        "expected_comparisons": len(suite["cases"]) * (len(manifest["methods"]) - 1),
        "cases": [], "complete": False, "all_outputs_match": False,
    }
    active = {"stage": "loading", "case": None, "method": None}
    entry = None

    def save():
        report["summary"] = summarize(report)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)

    save()
    print("审计报告：", path)
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import speculative_decode_cached as cached
        import online_adaptive
        import delayed_adaptive

        if not torch.cuda.is_available():
            raise RuntimeError("未检测到 CUDA GPU")
        report.update(gpu=torch.cuda.get_device_name(0), cuda_runtime=torch.version.cuda)
        cache_dir = str(ROOT / ".cache" / "huggingface")

        def model_args(role):
            spec = manifest["models"][role]
            return dict(pretrained_model_name_or_path=spec["repo_id"], revision=spec["revision"], cache_dir=cache_dir, local_files_only=True)

        tokenizer = AutoTokenizer.from_pretrained(**model_args("target"))
        draft_tokenizer = AutoTokenizer.from_pretrained(**model_args("draft"))
        if tokenizer.get_vocab() != draft_tokenizer.get_vocab():
            raise ValueError("起草和目标分词器映射不一致")
        print("加载冻结 FP16 起草模型……")
        draft = AutoModelForCausalLM.from_pretrained(**model_args("draft"), dtype=torch.float16, device_map="cuda", use_kernels=False).eval()
        print("加载冻结 FP16 目标模型……")
        target = AutoModelForCausalLM.from_pretrained(**model_args("target"), dtype=torch.float16, device_map="cuda", use_kernels=False).eval()
        report["attention_implementation"] = getattr(target.config, "_attn_implementation", None)
        report["float32_matmul_precision"] = torch.get_float32_matmul_precision()
        eos = target.generation_config.eos_token_id
        if eos is None:
            eos = tokenizer.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos]) - {None}
        with torch.inference_mode():
            for index, case in enumerate(suite["cases"]):
                active = {"stage": "reference", "case": case["id"], "method": None}
                inputs = tokenizer.apply_chat_template(
                    [{"role": "system", "content": manifest["system_prompt"]}, {"role": "user", "content": case["prompt"]}],
                    tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
                ).to("cuda")
                prompt_length = inputs["input_ids"].shape[1]
                prompt_cpu = inputs["input_ids"].cpu()
                budget = case["max_new_tokens"]
                generation = {k: v for k, v in manifest["generation"].items() if k not in ("batch_size", "dtype")}
                reference = target.generate(
                    **inputs, **generation, max_new_tokens=budget,
                    temperature=None, top_p=None, top_k=None,
                    eos_token_id=eos, pad_token_id=tokenizer.eos_token_id, bos_token_id=tokenizer.bos_token_id,
                ).cpu()
                expected = reference[0, prompt_length:].tolist()
                if not torch.equal(reference[:, :prompt_length], prompt_cpu) or not 1 <= len(expected) <= budget:
                    raise AssertionError("HF 参考输出形状或预算无效")
                entry = {
                    **case, "input_tokens": prompt_length, "reference_output_tokens": len(expected),
                    "reference_token_ids": expected, "reference_text": tokenizer.decode(expected, skip_special_tokens=True),
                    "ended_with_eos": expected[-1] in eos_ids, "reached_token_cap": len(expected) == budget,
                    "cap_without_eos": len(expected) == budget and expected[-1] not in eos_ids,
                    "methods": [],
                }
                report["cases"].append(entry)
                save()
                print(f"\n[{index + 1}/{len(suite['cases'])}] {case['id']} {case['task']}/{case['response_intent']}/{case['language']} | 参考输出={len(expected)} | EOS={entry['ended_with_eos']} | 无EOS触顶={entry['cap_without_eos']}")
                for method in manifest["methods"]:
                    if method == "hf_target":
                        continue
                    active = {"stage": "method", "case": case["id"], "method": method}
                    detail = None
                    if method in ("manual_target", "spec_k1"):
                        ids, trace = cached.speculative_greedy_cached(
                            draft, target, inputs["input_ids"], eos_ids, max_new_tokens=budget,
                            draft_length=manifest["policy"]["draft_length"], verbose=False,
                            profile=False, draft_logits_to_keep=1,
                            controller=TargetOnlyController() if method == "manual_target" else None,
                        )
                        prefix_count = 0
                    elif method == "online4":
                        ids, detail = online_adaptive.online_adaptive_greedy(
                            draft, target, inputs["input_ids"], eos_ids, max_new_tokens=budget,
                            **manifest["policy"], verbose=False,
                        )
                    else:
                        ids, detail = delayed_adaptive.delayed_adaptive_greedy(
                            draft, target, inputs["input_ids"], eos_ids, max_new_tokens=budget,
                            **manifest["policy"], verbose=False,
                            switch_after_tokens=manifest["delayed_thresholds"][method],
                            min_remaining_tokens=manifest["min_remaining_tokens"],
                        )
                    if detail is not None:
                        trace = detail["continuation_trace"]
                        prefix_count = detail["calibration_generated_tokens"]
                    actual = ids.cpu()
                    if actual.ndim != 2 or actual.shape[0] != 1:
                        raise AssertionError("生成结果张量形状无效")
                    output = actual[0, prompt_length:].tolist()
                    outcome = classify_output(expected, output, prefix_count + sum(r["emitted"] for r in trace), budget, torch.equal(actual[:, :prompt_length], prompt_cpu))
                    record = {
                        "name": method, **outcome, "output_token_ids": output,
                        "output_text": tokenizer.decode(output, skip_special_tokens=True),
                        "ended_with_eos": bool(output and output[-1] in eos_ids),
                        "reached_token_cap": len(output) == budget,
                        "cap_without_eos": len(output) == budget and bool(output) and output[-1] not in eos_ids,
                        "draft_started": any(r["drafted"] > 0 for r in trace),
                        "entry_reason": (detail or {}).get("entry_reason"),
                        "diagnostics": detail if detail is not None else {"trace": trace},
                    }
                    entry["methods"].append(record)
                    save()
                    if record["status"] == "structural_error":
                        raise AssertionError(f"{case['id']}/{method} 结构或计数异常：{record['structural_errors']}")
                    if record["status"] == "token_mismatch":
                        print(f"  {method:16s} 不一致，已记录并继续 | 首次位置={record['first_difference_new_token_1based']} | 类型={record['difference_kind']} | 长度={len(expected)}/{len(output)}")
                    else:
                        print(f"  {method:16s} 完全一致 | 输出={len(output)}")
                    del ids, actual, trace, detail
        active = {"stage": "final_integrity_check", "case": None, "method": None}
        verify_bundle()
        summary = summarize(report)
        if summary["attempted"] != report["expected_comparisons"] or summary["errors"]:
            raise AssertionError("审计覆盖数量不完整或存在结构异常")
        report["complete"] = True
        report["all_outputs_match"] = summary["token_mismatch"] == 0
        report["coverage"] = {
            "reference_cases": len(report["cases"]),
            "ended_with_eos": sum(c["ended_with_eos"] for c in report["cases"]),
            "cap_without_eos": sum(c["cap_without_eos"] for c in report["cases"]),
        }
        save()
    except (Exception, KeyboardInterrupt) as error:
        report["failure"] = {**active, "type": type(error).__name__, "message": str(error)}
        if active["stage"] == "method" and entry is not None and not any(m["name"] == active["method"] for m in entry["methods"]):
            entry["methods"].append({"name": active["method"], "status": "runtime_error", "error": report["failure"]})
        save()
        print("审计中止，已保留部分结果：", path)
        raise
    summary = report["summary"]
    print(f"\n审计完成：{summary['attempted']}/{report['expected_comparisons']}")
    print(f"完全一致：{summary['exact_match']} | token不一致：{summary['token_mismatch']} | 异常：{summary['errors']}")
    for name, counts in summary["by_method"].items():
        print(f"{name:16s} 一致={counts['exact_match']}/{counts['expected']} | 不一致={counts['token_mismatch']} | 异常={counts['errors']} | 未执行={counts['not_executed']}")
    print("参考输出覆盖：", report["coverage"])
    print("审计完成不等于全部通过；本轮不评价速度或语义正确性。")
    print("报告已保存：", path)


if __name__ == "__main__":
    main()
