"""Controlled precision experiment: fixed tokens, target calls and cache crops."""
import argparse
import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def first_difference(left, right):
    for index, (a, b) in enumerate(zip(left, right), 1):
        if a != b:
            return index
    return None if len(left) == len(right) else min(len(left), len(right)) + 1


def normalize_diagnostics(prompt_length, diagnostics, method):
    """Adapt spec_k1 without introducing a prefill/calibration model call."""
    require(type(prompt_length) is int and prompt_length > 0, "提示长度无效")
    require(isinstance(diagnostics, dict), "诊断字段不是字典")
    if method == "spec_k1":
        require("trace" in diagnostics, "spec_k1 缺少原始 trace")
        require(not any(k in diagnostics for k in ("calibration_steps", "continuation_trace", "calibration_token_ids")), "不能混用无校准和自适应轨迹")
        trace = diagnostics["trace"]
        require(isinstance(trace, list) and trace, "spec_k1 轨迹为空或格式错误")
        require(trace[0]["prefix_length"] == prompt_length and trace[0]["target_cache_start"] == 0, "spec_k1 必须从完整提示和空目标缓存开始")
        for index, row in enumerate(trace, 1):
            require(row["round"] == index, "spec_k1 轮次不连续")
            require(row.get("mode", "speculative") == "speculative", "spec_k1 不应包含校准或回退阶段")
            require(row["drafted"] == 1, "spec_k1 草稿长度应为 1")
        return dict(prompt_tokens=prompt_length, calibration_steps=[], calibration_token_ids=[],
            calibration_generated_tokens=0, continuation_trace=copy.deepcopy(trace))
    require(method in ("online4", "delay4_gate", "delay8_gate", "delay12_gate"), "不支持的方法")
    require("trace" not in diagnostics, "自适应方法不能使用无校准 trace")
    for key in ("prompt_tokens", "calibration_steps", "calibration_token_ids", "calibration_generated_tokens", "continuation_trace"):
        require(key in diagnostics, f"自适应轨迹缺少字段：{key}")
    require(diagnostics["calibration_steps"], "自适应轨迹缺少实际校准步骤")
    return copy.deepcopy(diagnostics)


def build_events(prompt_length, diagnostics, output_ids):
    """Normalize calibration + continuation, checking all saved accounting."""
    require(prompt_length > 0, "提示长度无效")
    events = []
    confirmed = prompt_length
    cache_length = 0
    emitted_all = []

    def add(stage, round_number, prefix, before, after, drafts, emitted, final):
        nonlocal confirmed, cache_length
        require(prefix == confirmed, "轨迹前缀长度不连续")
        require(before == cache_length, "目标缓存起始长度不连续")
        require(emitted and all(type(x) is int and x >= 0 for x in emitted + drafts), "token 列表无效")
        require(0 <= before < prefix, "缓存必须落后于已确认前缀")
        require(final == prefix + len(emitted), "轨迹确认长度无效")
        require(after == final - 1 and after <= prefix + len(drafts), "缓存结束长度无效")
        if stage != "speculative":
            require(not drafts and len(emitted) == 1, "单步生成轨迹无效")
        else:
            require(drafts and len(emitted) <= len(drafts) + 1, "推测输出数量无效")
            require(emitted[:-1] == drafts[:len(emitted) - 1], "已接受草稿前缀不一致")
        events.append(dict(
            call=len(events) + 1, stage=stage, round=round_number,
            prefix_length=prefix, cache_before=before, cache_after=after,
            draft_token_ids=list(drafts), emitted_token_ids=list(emitted),
            first_new_token=prefix - prompt_length + 1,
            last_new_token=final - prompt_length,
        ))
        emitted_all.extend(emitted)
        confirmed = final
        cache_length = after

    calibration = diagnostics["calibration_steps"]
    require(diagnostics["prompt_tokens"] == prompt_length, "校准提示长度不一致")
    for index, step in enumerate(calibration, 1):
        require(step["step"] == index, "校准步数不连续")
        add("calibration", index, confirmed, step["cache_before"], step["cache_after"], [], [step["token_id"]], step["confirmed_length"])
    require(emitted_all == diagnostics["calibration_token_ids"], "校准 token 不一致")
    require(len(calibration) == diagnostics["calibration_generated_tokens"], "校准计数不一致")
    for index, row in enumerate(diagnostics["continuation_trace"], 1):
        mode = row.get("mode", "speculative")
        require(mode in ("speculative", "target_only"), "未知轨迹模式")
        drafts = row.get("draft_token_ids", [])
        require(row["drafted"] == len(drafts), "草稿计数不一致")
        require(row["emitted"] == len(row["emitted_token_ids"]), "输出计数不一致")
        add(mode, row.get("round", index), row["prefix_length"], row["target_cache_start"], row["target_cache_end"], drafts, row["emitted_token_ids"], row["confirmed_length"])
    require(emitted_all == output_ids, "完整轨迹与报告输出不一致")
    return events


def locate_event(events, position):
    require(type(position) is int and position > 0, "输出位置必须为正整数")
    matches = [e for e in events if e["first_new_token"] <= position <= e["last_new_token"]]
    require(len(matches) == 1, "位置没有唯一对应的实际输出调用")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", required=True, choices=["fp16", "fp32"])
    parser.add_argument("--report", required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--method", required=True, choices=["spec_k1", "online4", "delay4_gate", "delay8_gate", "delay12_gate"])
    args = parser.parse_args()
    from freeze_evaluation import ROOT, verify_bundle
    manifest, suite = verify_bundle()
    source = Path(args.report)
    if not source.is_absolute():
        source = ROOT / source
    source_bytes = source.read_bytes()
    previous = json.loads(source_bytes.decode("utf-8-sig"))
    require(previous["manifest_sha256"] == manifest["manifest_sha256"], "报告冻结版本不一致")
    entry = next(c for c in previous["cases"] if c["id"] == args.case)
    case = next(c for c in suite["cases"] if c["id"] == args.case)
    failure = next(m for m in entry["methods"] if m["name"] == args.method)
    require(entry["prompt"] == case["prompt"] and entry["max_new_tokens"] == case["max_new_tokens"], "报告提示或预算与冻结评估集不一致")
    require(failure["status"] == "token_mismatch" and not failure["structural_errors"], "请选择无结构错误的 token 分歧记录")
    reference, actual = entry["reference_token_ids"], failure["output_token_ids"]
    position = first_difference(reference, actual)
    require(position == failure["first_difference_new_token_1based"], "首次分歧记录不一致")
    require(position is not None and position <= min(len(reference), len(actual)), "仅长度不一致需另外诊断")
    prompt_length = entry["input_tokens"]
    normalized = normalize_diagnostics(prompt_length, failure["diagnostics"], args.method)
    events = build_events(prompt_length, normalized, actual)
    selected = locate_event(events, position)
    expected_token, actual_token = reference[position - 1], actual[position - 1]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = ROOT / "results" / f"adaptive_precision_{args.case}_{args.method}_{args.dtype}_{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    result = dict(
        schema_version=1, trace_adapter_revision=2, dtype=args.dtype, experiment="fixed_trajectory_precision_v1", created_at_utc=datetime.now(timezone.utc).isoformat(),
        manifest_sha256=manifest["manifest_sha256"],
        source_report=str(source), source_report_sha256=hashlib.sha256(source_bytes).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        case_id=args.case, method=args.method, difference_new_token_1based=position,
        reference_token=expected_token, recorded_actual_token=actual_token,
        selected_event=selected, verified_calls=[], comparisons={}, complete=False,
        event_plan_sha256=hashlib.sha256(json.dumps(events, sort_keys=True).encode()).hexdigest(),
        replay_scope="Teacher-forced saved tokens and target-call schedule through original first divergence; predictions never change the path. Not free generation.",
        note="Diagnostic only; no automatic cause or speed conclusion. Frozen files are not changed.",
    )

    def save():
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    save()
    print("报告文件：", path)
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
        require(torch.cuda.is_available(), "未检测到 CUDA")
        model_info = manifest["models"]["target"]
        config = dict(pretrained_model_name_or_path=model_info["repo_id"], revision=model_info["revision"], cache_dir=str(ROOT / ".cache" / "huggingface"), local_files_only=True)
        torch.set_float32_matmul_precision("highest")
        tokenizer = AutoTokenizer.from_pretrained(**config)
        print(f"仅加载目标模型 {args.dtype}，固定 token、调用顺序及裁剪位置；FP32 matmul=highest……")
        target = AutoModelForCausalLM.from_pretrained(**config, dtype=torch.float16 if args.dtype == "fp16" else torch.float32, device_map="cuda", use_kernels=False).eval()
        attention = getattr(target.config, "_attn_implementation", None)
        require(attention == previous["attention_implementation"], "注意力实现与原审计不一致")
        result["environment"] = dict(torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(), attention_implementation=attention, float32_matmul_precision=torch.get_float32_matmul_precision())
        inputs = tokenizer.apply_chat_template(
            [{"role": "system", "content": manifest["system_prompt"]}, {"role": "user", "content": case["prompt"]}],
            tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
        ).to("cuda")
        prompt = inputs["input_ids"]
        require(prompt.shape[1] == prompt_length, "提示 token 数不一致")
        fixed = torch.cat([prompt, torch.tensor([reference[:position - 1]], dtype=torch.long, device="cuda")], dim=1)
        result["prompt_token_ids"] = prompt[0].tolist()
        result["reference_prefix_token_ids"] = fixed[0].tolist()

        def forward(ids, cache, keep):
            start = cache.get_seq_length()
            require(0 <= start < ids.shape[1], "没有待补算输入")
            output = target(input_ids=ids[:, start:], attention_mask=torch.ones_like(ids), cache=cache, use_cache=True, logits_to_keep=keep)
            require(cache.get_seq_length() == ids.shape[1], "前向后缓存长度错误")
            require(output.logits.shape[1] == (1 if keep else ids.shape[1] - start), "logits 位置数量错误")
            return output.logits

        def predict(ids, cache, keep):
            return forward(ids, cache, keep)[0, -1].detach().float().cpu().clone()

        def describe(vector):
            scores, indices = torch.topk(vector, 5)
            winner = int(vector.argmax())
            return dict(argmax_token=winner, argmax_text=tokenizer.decode([winner]),
                top1_top2_margin=float(scores[0] - scores[1]),
                reference_minus_actual=float(vector[expected_token] - vector[actual_token]),
                top5=[dict(id=int(i), text=tokenizer.decode([int(i)]), logit=float(v)) for i, v in zip(indices, scores)])

        print(f"首次分歧：第 {position} 个新 token；阶段={selected['stage']}，轮次={selected['round']}，目标调用={selected['call']}")
        with torch.inference_mode():
            cache = DynamicCache(config=target.config)
            confirmed = prompt.clone()
            captured = None
            for event in events[:selected["call"]]:
                require(cache.get_seq_length() == event["cache_before"], "重放缓存起点不一致")
                require(confirmed.shape[1] == event["prefix_length"], "重放前缀长度不一致")
                drafts = torch.tensor([event["draft_token_ids"]], dtype=torch.long, device="cuda")
                full = torch.cat([confirmed, drafts], dim=1)
                chosen = event["call"] == selected["call"]
                if chosen:
                    cache_before = copy.deepcopy(cache)
                    prefix_match = torch.equal(full[:, :fixed.shape[1]], fixed)
                    result["prefix_matches_reference"] = prefix_match
                    require(prefix_match, "捕获调用的条件前缀与参考不一致")
                keep = 0 if event["stage"] == "speculative" else 1
                logits = forward(full, cache, keep)
                offset = event["prefix_length"] - 1 - event["cache_before"] if keep == 0 else 0
                count = len(event["emitted_token_ids"])
                if chosen:
                    count = position - event["first_new_token"] + 1
                predictions = logits[0, offset:offset + count].argmax(-1).tolist()
                expected = event["emitted_token_ids"][:count]
                check = dict(call=event["call"], stage=event["stage"], round=event["round"], first_new_token=event["first_new_token"], expected=expected, observed=predictions, match=predictions == expected)
                result["verified_calls"].append(check)
                if predictions != expected and "first_prediction_drift" not in result:
                    result["first_prediction_drift"] = check
                if chosen:
                    captured = logits[0, offset + count - 1].detach().float().cpu().clone()
                    result["capture"] = dict(cache_before_length=event["cache_before"], pending_input_tokens=full.shape[1] - event["cache_before"], logits_to_keep=keep, logits_slot=offset + count - 1)
                    del logits
                    break
                remove = cache.get_seq_length() - event["cache_after"]
                require(remove >= 0, "缓存裁剪不能增加长度")
                if remove:
                    cache.crop(-remove)
                require(cache.get_seq_length() == event["cache_after"], "裁剪后缓存长度错误")
                emitted = torch.tensor([event["emitted_token_ids"]], dtype=torch.long, device="cuda")
                confirmed = torch.cat([confirmed, emitted], dim=1)
                del logits
            require(captured is not None, "未捕获指定位置")
            result["all_observed_predictions_match_saved_tokens"] = all(x["match"] for x in result["verified_calls"])
            result["prediction_drift_calls"] = sum(not x["match"] for x in result["verified_calls"])
            print(f"固定轨迹完成；条件前缀一致=True；预测偏离记录的调用数={result['prediction_drift_calls']}")
            vectors = {"A_recorded_path": captured}
            vectors["B_same_cache_prefix_all_logits"] = predict(fixed, copy.deepcopy(cache_before), 0)
            vectors["C_same_cache_prefix_last_logits"] = predict(fixed, copy.deepcopy(cache_before), 1)
            fresh = DynamicCache(config=target.config)
            sequential = predict(prompt, fresh, 1)
            for length in range(prompt_length + 1, fixed.shape[1] + 1):
                sequential = predict(fixed[:, :length], fresh, 1)
            vectors["D_fresh_sequential_reference_prefix"] = sequential
            vectors["E_fresh_full_reference_prefix"] = predict(fixed, DynamicCache(config=target.config), 1)
            for name, vector in vectors.items():
                detail = describe(vector)
                detail["max_abs_diff_vs_A"] = float((vector - captured).abs().max())
                result["comparisons"][name] = detail
                print(f"{name}: token={detail['argmax_token']} {detail['argmax_text']!r} | 前两名差={detail['top1_top2_margin']:.8f} | 参考减原输出={detail['reference_minus_actual']:.8f}")
            result["D_matches_recorded_reference_token"] = int(sequential.argmax()) == expected_token
            import numpy as np
            vector_path = path.with_suffix(".npz")
            np.savez_compressed(vector_path, **{name: vector.numpy() for name, vector in vectors.items()})
            result["logits_file"] = vector_path.name
        verify_bundle()
        result["complete"] = True
        save()
    except Exception as error:
        result["failure"] = dict(type=type(error).__name__, message=str(error))
        save()
        raise
    print("固定轨迹精度诊断完成；不是自由生成，也不是速度测试。")
    print("报告已保存：", path)


def validate_pair(left, right):
    """Reject incomplete or differently conditioned experiments."""
    require(left.get("dtype") == "fp16" and right.get("dtype") == "fp32", "需要按 FP16、FP32 顺序配对")
    for item in (left, right):
        require(item.get("complete") is True, "不能比较未完成报告")
        require(item.get("prefix_matches_reference") is True, "参考前缀未验证")
        require(item.get("experiment") == "fixed_trajectory_precision_v1", "不是本实验报告")
        require(item.get("environment", {}).get("float32_matmul_precision") == "highest", "矩阵计算精度设置不一致")
    keys = ["manifest_sha256", "source_report_sha256", "script_sha256", "event_plan_sha256", "case_id", "method", "difference_new_token_1based", "reference_token", "recorded_actual_token", "selected_event", "prompt_token_ids", "reference_prefix_token_ids", "capture", "environment"]
    for key in keys:
        require(key in left and key in right and left[key] == right[key], f"配对条件不同或缺失：{key}")
    for item in (left, right):
        require(len(item.get("verified_calls", [])) == item["selected_event"]["call"], "调用记录不完整")
    call_keys = ["call", "stage", "round", "first_new_token", "expected"]
    for a, b in zip(left["verified_calls"], right["verified_calls"]):
        for key in call_keys:
            require(key in a and key in b and a[key] == b[key], f"实际调用顺序或固定 token 不一致：{key}")


def compare_main():
    parser = argparse.ArgumentParser(description="Compare matching fixed-trajectory FP16 and FP32 runs")
    parser.add_argument("--case", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--fp16", help="可选：指定 FP16 JSON；默认选该案例最新报告")
    parser.add_argument("--fp32", help="可选：指定 FP32 JSON；默认选该案例最新报告")
    import sys
    args = parser.parse_args(sys.argv[2:])
    from freeze_evaluation import ROOT, verify_bundle
    manifest, _ = verify_bundle()

    def find_path(dtype, explicit):
        if explicit:
            path = Path(explicit)
            return path if path.is_absolute() else ROOT / path
        paths = sorted((ROOT / "results").glob(f"adaptive_precision_{args.case}_{args.method}_{dtype}_*.json"))
        require(bool(paths), f"缺少 {dtype} 报告")
        return paths[-1]

    paths = [find_path("fp16", args.fp16), find_path("fp32", args.fp32)]
    reports = [json.loads(p.read_text(encoding="utf-8-sig")) for p in paths]
    validate_pair(*reports)
    left, right = reports
    require(left["case_id"] == args.case and left["method"] == args.method, "报告与指定案例不同")
    require(left["manifest_sha256"] == manifest["manifest_sha256"], "当前冻结版本不同")
    import numpy as np
    names = ["A_recorded_path", "B_same_cache_prefix_all_logits", "C_same_cache_prefix_last_logits", "D_fresh_sequential_reference_prefix", "E_fresh_full_reference_prefix"]
    summary = dict(experiment="fixed_trajectory_precision_comparison_v1", case_id=args.case, method=args.method,
        manifest_sha256=manifest["manifest_sha256"], source_reports=[p.name for p in paths],
        source_report_hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
        difference_new_token_1based=left["difference_new_token_1based"], comparisons={}, within_precision={}, complete=False,
        note="Fixed tokens and target-call order. Prediction drift is allowed; no free-generation or speed conclusion.")
    print("配对报告：", [p.name for p in paths])
    arrays = []
    for path, report in zip(paths, reports):
        with np.load(path.parent / report["logits_file"], allow_pickle=False) as data:
            require(set(data.files) == set(names), "logits 文件字段不完整")
            vectors = {name: data[name].copy() for name in names}
        for name, values in vectors.items():
            require(values.ndim == 1 and np.isfinite(values).all(), "logits 形状或数值无效")
            require(int(values.argmax()) == report["comparisons"][name]["argmax_token"], "logits 文件与 JSON 不一致")
        arrays.append(vectors)
        a, d, e = [vectors[n] for n in [names[0], names[3], names[4]]]
        require(a.shape == d.shape == e.shape, "同精度向量长度不一致")
        summary["within_precision"][report["dtype"]] = dict(
            recorded_vs_fresh_sequential_argmax_equal=bool(a.argmax() == d.argmax()),
            recorded_vs_fresh_sequential_max_abs_diff=float(np.max(np.abs(a - d))),
            recorded_vs_fresh_full_argmax_equal=bool(a.argmax() == e.argmax()),
            recorded_vs_fresh_full_max_abs_diff=float(np.max(np.abs(a - e))),
            prediction_drift_calls=report["prediction_drift_calls"],
        )
    for name in names:
        a, b = arrays[0][name], arrays[1][name]
        require(a.shape == b.shape, "跨精度向量长度不同")
        detail = dict(fp16_token=int(a.argmax()), fp32_token=int(b.argmax()), argmax_equal=bool(a.argmax() == b.argmax()), max_abs_difference=float(np.max(np.abs(a - b))))
        summary["comparisons"][name] = detail
        print(f"{name}: FP16={detail['fp16_token']} | FP32={detail['fp32_token']} | 一致={detail['argmax_equal']} | 最大绝对差={detail['max_abs_difference']:.8f}")
    for dtype, details in summary["within_precision"].items():
        print(f"{dtype}: 原轨迹/新逐步 argmax一致={details['recorded_vs_fresh_sequential_argmax_equal']}，最大差={details['recorded_vs_fresh_sequential_max_abs_diff']:.8f}；预测偏离调用数={details['prediction_drift_calls']}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    destination = ROOT / "results" / f"adaptive_precision_comparison_{args.case}_{args.method}_{stamp}.json"
    summary["complete"] = True
    destination.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("比较报告已保存：", destination)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        compare_main()
    else:
        main()



