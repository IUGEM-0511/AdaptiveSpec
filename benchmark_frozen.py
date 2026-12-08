"""Frozen generation-call wall time; continue token mismatches, stop errors."""
import argparse
import hashlib
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def order_for(methods, case_index, round_index, run_index):
    shift = (case_index + round_index + run_index - 1) % len(methods)
    return methods[shift:] + methods[:shift]


def outcome(reference, output, count, budget, prompt_match, eos_ids):
    require(prompt_match, "生成改变了输入前缀")
    require(1 <= len(output) <= budget, "输出长度超出预算")
    require(count == len(output), "轨迹输出计数不一致")
    require(not any(t in eos_ids for t in output[:-1]), "EOS 后仍有生成 token")
    same = reference == output
    pos = next((i for i, (a, b) in enumerate(zip(reference, output)) if a != b), min(len(reference), len(output)))
    eos = output[-1] in eos_ids
    return dict(output_match=same, first_difference_new_token_1based=None if same else pos + 1,
        output_tokens=len(output), ended_with_eos=eos, reached_token_cap=len(output) == budget,
        cap_without_eos=len(output) == budget and not eos)


def validate_coverage(report):
    methods = report["methods"]
    rounds = report["timing_protocol"]["measurement_rounds_per_method_case"]
    warmups = report["timing_protocol"]["warmup_rounds_per_method_case"]
    require(len(report["cases"]) == report["expected_cases"], "案例覆盖不完整")
    require(len({c["id"] for c in report["cases"]}) == len(report["cases"]), "重复案例")
    for case_index, case in enumerate(report["cases"]):
        records = case["records"]
        expected = {(phase, r, m) for phase, n in [("warmup", warmups), ("measurement", rounds)] for r in range(n) for m in methods}
        actual = [(s["phase"], s["round"], s["method"]) for s in records]
        require(len(actual) == len(set(actual)) and set(actual) == expected, f"{case['id']} 测量缺失或重复")
        ordered = [(phase, r, method) for phase, n in [("warmup", warmups), ("measurement", rounds)] for r in range(n) for method in order_for(methods, case_index, r, report["run_index"])]
        require(actual == ordered, "实际方法轮换顺序不符合计划")
        for row in records:
            require(math.isfinite(row["seconds"]) and row["seconds"] > 0, "计时无效")


def case_summary(case, methods):
    records = [r for r in case["records"] if r["phase"] == "measurement"]
    bases = {r["round"]: r for r in records if r["method"] == "manual_target"}
    result = {}
    for method in methods:
        rows = [r for r in records if r["method"] == method]
        if not rows:
            continue
        ratios = [bases[r["round"]]["seconds"] / r["seconds"] for r in rows if r["round"] in bases]
        pair_equal = [r["output_token_ids"] == bases[r["round"]]["output_token_ids"] for r in rows if r["round"] in bases]
        times = [r["seconds"] for r in rows]
        result[method] = dict(samples=len(rows), median_seconds=statistics.median(times), min_seconds=min(times), max_seconds=max(times),
            median_tokens_per_second=statistics.median(r["output_tokens"] / r["seconds"] for r in rows),
            output_length_min=min(r["output_tokens"] for r in rows), output_length_max=max(r["output_tokens"] for r in rows),
            match_saved_hf_samples=sum(r["output_match"] for r in rows),
            match_paired_manual_samples=sum(pair_equal), paired_samples=len(pair_equal),
            median_paired_latency_ratio_vs_manual=statistics.median(ratios) if ratios else None,
            eos_samples=sum(r["ended_with_eos"] for r in rows), cap_without_eos_samples=sum(r["cap_without_eos"] for r in rows))
    return result


class TargetOnlyController:
    def choose_draft_length(self):
        return 0

    def observe(self, *args):
        raise AssertionError("目标独立路径不应观测草稿")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--audit", default="results/frozen_consistency_audit_20261206T125253_870246Z.json")
    parser.add_argument("--check-only", action="store_true", help="仅检查冻结配置、参考审计和运行规模；不加载模型")
    args = parser.parse_args()
    from freeze_evaluation import ROOT, verify_bundle
    manifest, suite = verify_bundle()
    protocol = manifest["protocol"]["future_timing"]
    require(protocol["warmup_rounds_per_method_case"] == 1 and protocol["measurement_rounds_per_method_case"] == 7 and protocol["independent_runs"] == 3, "此脚本要求冻结的 1/7/3 测速协议")
    require(len(suite["cases"]) == 24 and len(manifest["methods"]) == 7, "冻结案例/方法数量不是 24/7")
    audit_path = Path(args.audit)
    if not audit_path.is_absolute():
        audit_path = ROOT / audit_path
    audit = json.loads(audit_path.read_text(encoding="utf-8-sig"))
    require(audit.get("complete") is True and audit["manifest_sha256"] == manifest["manifest_sha256"], "参考审计未完成或冻结版本不同")
    require([c["id"] for c in audit["cases"]] == [c["id"] for c in suite["cases"]], "参考审计案例顺序不一致")
    for case, ref in zip(suite["cases"], audit["cases"]):
        require(all(case[k] == ref[k] for k in ("prompt", "max_new_tokens", "task", "language", "response_intent")), "参考审计条件与冻结集不同")
        require(1 <= len(ref["reference_token_ids"]) <= case["max_new_tokens"], "参考输出长度无效")
    if args.check_only:
        print("检查通过：24 条提示，7 种方法，3 次独立运行。")
        print("每次运行：168 次预热请求 + 1176 次正式请求 = 1344 次生成调用。")
        print("三次合计：3528 次正式请求；每次请求均使用新缓存和新控制器。")
        print("计时范围：生成调用端到端，包含在线校准；不含模型加载、分词、外部检查和写文件。")
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = ROOT / "results" / f"frozen_benchmark_run{args.run}_{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    report = dict(schema_version=1, experiment="frozen_generation_wall_v1", run_index=args.run,
        created_at_utc=datetime.now(timezone.utc).isoformat(), manifest_sha256=manifest["manifest_sha256"],
        script_sha256=sha(Path(__file__)), source_audit=audit_path.name, source_audit_sha256=sha(audit_path),
        environment=manifest["environment"], models=manifest["models"], methods=manifest["methods"], timing_protocol=protocol,
        expected_cases=24, expected_measured_requests=1176, cases=[], complete=False,
        timing_scope="Synchronized wall time for generation call, including cache/controller creation, prompt processing, online calibration, draft/verify/fallback and built-in bookkeeping. Excludes model loading, tokenization, input transfer, external output checking, text decoding and report writing.",
        policy="Live timing controller, fresh caches/controller each request, both FP16 models resident; no fixed-trajectory replay, no extra profiling.",
        latency_ratio_label="Descriptive manual_target/method wall-time ratio on all requests; not an equivalent-output speedup guarantee.")
    active = {"stage": "loading"}

    def save():
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)

    save()
    print("本次报告：", path, flush=True)
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import speculative_decode_cached as cached
        import online_adaptive
        import delayed_adaptive
        require(torch.cuda.is_available(), "未检测到 CUDA")
        # Preserve the audited arithmetic setting, rather than silently changing it.
        torch.set_float32_matmul_precision(audit["float32_matmul_precision"])

        def config(role):
            item = manifest["models"][role]
            return dict(pretrained_model_name_or_path=item["repo_id"], revision=item["revision"], cache_dir=str(ROOT / ".cache" / "huggingface"), local_files_only=True)

        tokenizer = AutoTokenizer.from_pretrained(**config("target"))
        draft_tokenizer = AutoTokenizer.from_pretrained(**config("draft"))
        require(tokenizer.get_vocab() == draft_tokenizer.get_vocab(), "两个分词器映射不同")
        print("加载起草模型……", flush=True)
        draft = AutoModelForCausalLM.from_pretrained(**config("draft"), dtype=torch.float16, device_map="cuda", use_kernels=False).eval()
        print("加载目标模型……", flush=True)
        target = AutoModelForCausalLM.from_pretrained(**config("target"), dtype=torch.float16, device_map="cuda", use_kernels=False).eval()
        attention = getattr(target.config, "_attn_implementation", None)
        require(attention == audit["attention_implementation"], "目标注意力实现与原审计不同")
        report.update(gpu=torch.cuda.get_device_name(0), cuda_runtime=torch.version.cuda,
            attention_implementation=attention, draft_attention_implementation=getattr(draft.config, "_attn_implementation", None),
            float32_matmul_precision=torch.get_float32_matmul_precision())
        eos = target.generation_config.eos_token_id
        if eos is None:
            eos = tokenizer.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos]) - {None}
        generation = {k: v for k, v in manifest["generation"].items() if k not in ("batch_size", "dtype")}
        methods = manifest["methods"]
        with torch.inference_mode():
            for index, (case, reference) in enumerate(zip(suite["cases"], audit["cases"])):
                active = dict(stage="input", case=case["id"])
                inputs = tokenizer.apply_chat_template(
                    [{"role": "system", "content": manifest["system_prompt"]}, {"role": "user", "content": case["prompt"]}],
                    tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda")
                prompt_length = inputs["input_ids"].shape[1]
                prompt_cpu = inputs["input_ids"].cpu()
                require(prompt_length == reference["input_tokens"], "提示 token 数与参考审计不同")
                budget = case["max_new_tokens"]
                entry = dict(**case, input_tokens=prompt_length, reference_token_ids=reference["reference_token_ids"], records=[])
                report["cases"].append(entry)

                def generate(method):
                    if method == "hf_target":
                        ids = target.generate(**inputs, **generation, max_new_tokens=budget,
                            temperature=None, top_p=None, top_k=None, eos_token_id=eos,
                            pad_token_id=tokenizer.eos_token_id, bos_token_id=tokenizer.bos_token_id)
                        return ids, None, None
                    if method in ("manual_target", "spec_k1"):
                        ids, trace = cached.speculative_greedy_cached(draft, target, inputs["input_ids"], eos_ids,
                            max_new_tokens=budget, draft_length=manifest["policy"]["draft_length"], verbose=False,
                            profile=False, draft_logits_to_keep=1,
                            controller=TargetOnlyController() if method == "manual_target" else None)
                        return ids, trace, None
                    if method == "online4":
                        ids, detail = online_adaptive.online_adaptive_greedy(draft, target, inputs["input_ids"], eos_ids,
                            max_new_tokens=budget, **manifest["policy"], verbose=False)
                    else:
                        ids, detail = delayed_adaptive.delayed_adaptive_greedy(draft, target, inputs["input_ids"], eos_ids,
                            max_new_tokens=budget, **manifest["policy"], verbose=False,
                            switch_after_tokens=manifest["delayed_thresholds"][method], min_remaining_tokens=manifest["min_remaining_tokens"])
                    return ids, detail["continuation_trace"], detail

                print(f"\n[{index + 1}/24] {case['id']} {case['task']}/{case['response_intent']}/{case['language']} | 输入={prompt_length} | 输出上限={budget}", flush=True)
                for phase, rounds in [("warmup", 1), ("measurement", 7)]:
                    for round_index in range(rounds):
                        order = order_for(methods, index, round_index, args.run)
                        for slot, method in enumerate(order):
                            active = dict(stage="generation", case=case["id"], method=method, phase=phase, round=round_index)
                            torch.cuda.synchronize()
                            started = time.perf_counter()
                            ids, trace, detail = generate(method)
                            torch.cuda.synchronize()
                            seconds = time.perf_counter() - started
                            active["stage"] = "output_check"
                            require(math.isfinite(seconds) and seconds > 0, "计时无效")
                            actual = ids.cpu()
                            require(actual.ndim == 2 and actual.shape[0] == 1, "输出形状无效")
                            output = actual[0, prompt_length:].tolist()
                            count = len(output) if trace is None else (detail or {}).get("calibration_generated_tokens", 0) + sum(r["emitted"] for r in trace)
                            status = outcome(reference["reference_token_ids"], output, count, budget,
                                torch.equal(actual[:, :prompt_length], prompt_cpu), eos_ids)
                            row = dict(method=method, phase=phase, round=round_index, order=order, slot=slot,
                                seconds=seconds, output_token_ids=output, **status)
                            rows = trace or []
                            row["policy"] = dict(draft_started=any(r["drafted"] > 0 for r in rows),
                                drafted_tokens=sum(r["drafted"] for r in rows), accepted_draft_tokens=sum(r["accepted"] for r in rows),
                                target_only_steps=sum(r.get("mode") == "target_only" for r in rows),
                                calibration_generated_tokens=(detail or {}).get("calibration_generated_tokens", 0),
                                calibration_wall_seconds=(detail or {}).get("calibration_wall_seconds"),
                                calibration_decode_seconds_per_token=(detail or {}).get("calibration_decode_seconds_per_token"),
                                entry_reason=(detail or {}).get("entry_reason"), controller_final=(detail or {}).get("controller_final"),
                                # Compact, ordered trace; diagnostic bookkeeping is not timed again.
                                round_columns=["mode", "drafted", "accepted", "emitted", "adaptive_round_seconds"],
                                rounds=[[r.get("mode", "speculative"), r["drafted"], r["accepted"], r["emitted"], r.get("adaptive_round_seconds")] for r in rows])
                            entry["records"].append(row)
                            del ids, actual, trace, detail, rows
                        save()
                        mismatches = sum(not r["output_match"] for r in entry["records"] if r["phase"] == phase and r["round"] == round_index)
                        print(f"  {phase} {round_index + 1}/{rounds} 完成 | 对原 HF 参考不一致={mismatches}/7（已保留）", flush=True)
                entry["summary"] = case_summary(entry, methods)
                for method, result in entry["summary"].items():
                    print(f"  {method:14s} {result['median_seconds']:.3f}秒 | {result['median_tokens_per_second']:.1f} token/s | 对原HF一致={result['match_saved_hf_samples']}/7 | 输出={result['output_length_min']}～{result['output_length_max']} | 描述性耗时比={result['median_paired_latency_ratio_vs_manual']:.2f}x", flush=True)
                save()
                del inputs
        active = {"stage": "final_check"}
        verify_bundle()
        require(sha(audit_path) == report["source_audit_sha256"] and sha(Path(__file__)) == report["script_sha256"], "运行期间参考报告或测速脚本变化")
        validate_coverage(report)
        report["complete"] = True
        measured = [r for c in report["cases"] for r in c["records"] if r["phase"] == "measurement"]
        report["completed_measured_requests"] = len(measured)
        report["measured_token_mismatches_vs_saved_hf"] = sum(not r["output_match"] for r in measured)
        save()
    except (Exception, KeyboardInterrupt) as error:
        report["failure"] = dict(**active, type=type(error).__name__, message=str(error))
        save()
        print("已保存部分结果：", path, flush=True)
        raise
    print(f"\n运行 {args.run} 完成：{len(measured)}/1176 次正式测量。完成不等于全部输出一致。", flush=True)
    print("报告已保存：", path)


if __name__ == "__main__":
    main()
