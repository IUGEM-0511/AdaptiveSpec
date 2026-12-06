import json
from datetime import datetime, timezone
from pathlib import Path

from freeze_evaluation import ROOT, verify_bundle


class TargetOnlyController:
    def choose_draft_length(self):
        return 0

    def observe(self, *args):
        raise AssertionError("独立目标路径不应进行起草观测")


def main():
    # Reject changed files or dependencies before importing the model implementations.
    manifest, suite = verify_bundle()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import speculative_decode_cached as cached
    import online_adaptive
    import delayed_adaptive

    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA GPU")
    cache_dir = str(ROOT / ".cache" / "huggingface")

    def model_args(role):
        spec = manifest["models"][role]
        return dict(pretrained_model_name_or_path=spec["repo_id"], revision=spec["revision"], cache_dir=cache_dir, local_files_only=True)

    tokenizer = AutoTokenizer.from_pretrained(**model_args("target"))
    draft_tokenizer = AutoTokenizer.from_pretrained(**model_args("draft"))
    if tokenizer.get_vocab() != draft_tokenizer.get_vocab():
        raise ValueError("起草和目标分词器的 token 映射不一致")
    print("加载冻结版本的起草模型……")
    draft = AutoModelForCausalLM.from_pretrained(**model_args("draft"), dtype=torch.float16, device_map="cuda", use_kernels=False).eval()
    print("加载冻结版本的目标模型……")
    target = AutoModelForCausalLM.from_pretrained(**model_args("target"), dtype=torch.float16, device_map="cuda", use_kernels=False).eval()
    eos = target.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    eos_ids.discard(None)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = ROOT / "results" / f"frozen_validation_{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest["manifest_sha256"],
        "purpose": "Output equality and coverage only; no latency conclusions or task-quality claims",
        "gpu": torch.cuda.get_device_name(0), "cuda_runtime": torch.version.cuda,
        "environment": manifest["environment"], "models": manifest["models"],
        "expected_comparisons": len(suite["cases"]) * (len(manifest["methods"]) - 1),
        "passed_comparisons": 0, "cases": [], "complete": False,
    }

    def save():
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    save()
    print("正确性报告：", path)
    try:
        with torch.inference_mode():
            for index, case in enumerate(suite["cases"]):
                inputs = tokenizer.apply_chat_template(
                    [{"role": "system", "content": manifest["system_prompt"]},
                     {"role": "user", "content": case["prompt"]}],
                    tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
                ).to("cuda")
                prompt_length = inputs["input_ids"].shape[1]
                budget = case["max_new_tokens"]
                generation = {k: v for k, v in manifest["generation"].items() if k not in ("batch_size", "dtype")}
                reference = target.generate(
                    **inputs, **generation, max_new_tokens=budget,
                    temperature=None, top_p=None, top_k=None,
                    eos_token_id=eos, pad_token_id=tokenizer.eos_token_id,
                    bos_token_id=tokenizer.bos_token_id,
                ).cpu()
                expected_tokens = reference[0, prompt_length:].tolist()
                entry = {
                    **case, "input_tokens": prompt_length,
                    "reference_output_tokens": len(expected_tokens),
                    "reference_token_ids": expected_tokens,
                    "reference_text": tokenizer.decode(expected_tokens, skip_special_tokens=True),
                    "ended_with_eos": bool(expected_tokens and expected_tokens[-1] in eos_ids),
                    "reached_token_cap": len(expected_tokens) == budget,
                    "methods": [],
                }
                entry["cap_without_eos"] = entry["reached_token_cap"] and not entry["ended_with_eos"]
                report["cases"].append(entry)
                save()
                print(f"\n[{index + 1}/24] {case['id']} {case['task']}/{case['response_intent']}/{case['language']} | 输入={prompt_length} | 输出={len(expected_tokens)} | EOS={entry['ended_with_eos']} | 达到上限={entry['reached_token_cap']}")
                for method in manifest["methods"]:
                    if method == "hf_target":
                        continue  # The reference above is the HF run.
                    detail = None
                    if method in ("manual_target", "spec_k1"):
                        ids, trace = cached.speculative_greedy_cached(
                            draft, target, inputs["input_ids"], eos_ids,
                            max_new_tokens=budget, draft_length=manifest["policy"]["draft_length"],
                            verbose=False, profile=False, draft_logits_to_keep=1,
                            controller=TargetOnlyController() if method == "manual_target" else None,
                        )
                        prefix_count = 0
                    elif method == "online4":
                        ids, detail = online_adaptive.online_adaptive_greedy(
                            draft, target, inputs["input_ids"], eos_ids,
                            max_new_tokens=budget, **manifest["policy"], verbose=False,
                        )
                    else:
                        ids, detail = delayed_adaptive.delayed_adaptive_greedy(
                            draft, target, inputs["input_ids"], eos_ids,
                            max_new_tokens=budget, **manifest["policy"], verbose=False,
                            switch_after_tokens=manifest["delayed_thresholds"][method],
                            min_remaining_tokens=manifest["min_remaining_tokens"],
                        )
                    if detail is not None:
                        trace = detail["continuation_trace"]
                        prefix_count = detail["calibration_generated_tokens"]
                    actual = ids.cpu()
                    output = actual[0, prompt_length:].tolist()
                    match = torch.equal(reference, actual)
                    accounting = prefix_count + sum(r["emitted"] for r in trace) == len(output)
                    record = {
                        "name": method, "output_match": match, "accounting_match": accounting,
                        "output_token_ids": output,
                        "draft_started": any(r["drafted"] > 0 for r in trace),
                        "entry_reason": (detail or {}).get("entry_reason"),
                        "diagnostics": detail if detail is not None else {"trace": trace},
                    }
                    entry["methods"].append(record)
                    if not match or not accounting:
                        mismatch = next((i for i, (a, b) in enumerate(zip(expected_tokens, output)) if a != b), min(len(expected_tokens), len(output)))
                        record["first_difference_new_token_1based"] = mismatch + 1 if not match else None
                        save()
                        raise AssertionError(f"{case['id']}/{method} 输出或计数不一致；保留报告，不删除用例、不更改阈值")
                    report["passed_comparisons"] += 1
                    save()
                    print(f"  {method:16s} 一致=True | 启动起草={record['draft_started']}")
                    del ids, actual, trace, detail
        # Detect accidental edits during the run as well.
        verify_bundle()
        report["complete"] = True
        report["coverage"] = {
            "reference_cases": len(report["cases"]),
            "ended_with_eos": sum(c["ended_with_eos"] for c in report["cases"]),
            "cap_without_eos": sum(c["cap_without_eos"] for c in report["cases"]),
        }
        save()
    except Exception as error:
        report["failure"] = {"type": type(error).__name__, "message": str(error)}
        save()
        raise
    print(f"\n通过：{report['passed_comparisons']}/{report['expected_comparisons']}")
    print("覆盖：", report["coverage"])
    print("本轮只验证一致性；尚未评估速度或回答质量。")
    print("报告已保存：", path)


if __name__ == "__main__":
    main()
