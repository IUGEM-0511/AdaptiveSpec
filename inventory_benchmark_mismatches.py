"""Offline inventory of every warmup/measured mismatch and compact policy path."""
import argparse
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def difference(reference, actual):
    position = next((i for i, (a, b) in enumerate(zip(reference, actual)) if a != b), min(len(reference), len(actual)))
    if reference == actual:
        return None
    return dict(position_1based=position + 1, kind="token" if position < min(len(reference), len(actual)) else "length",
        reference_token=reference[position] if position < len(reference) else None,
        actual_token=actual[position] if position < len(actual) else None)


def strategy_path(record):
    """Locate emitted token ranges, never discarded draft verification positions."""
    policy = record["policy"]
    require(record["output_tokens"] == len(record["output_token_ids"]), "输出 token 数错误")
    columns = policy["round_columns"]
    required = ["mode", "drafted", "accepted", "emitted", "adaptive_round_seconds"]
    require(len(columns) == len(set(columns)) and set(columns) == set(required), "精简轨迹列不匹配")
    count = policy["calibration_generated_tokens"]
    require(type(count) is int and 0 <= count <= record["output_tokens"], "校准输出计数无效")
    if record["method"] == "hf_target":
        require(count == 0 and not policy["rounds"], "HF 不应包含手写策略轨迹")
        return [dict(stage="hf_generate", first_new_token=1, last_new_token=record["output_tokens"], continuation_round_1based=None, target_call_1based=None)]
    nodes = []
    for step in range(1, count + 1):
        nodes.append(dict(stage="calibration", first_new_token=step, last_new_token=step,
            continuation_round_1based=None, calibration_step_1based=step, target_call_1based=step))
    drafted = accepted = target_only = 0
    for index, values in enumerate(policy["rounds"], 1):
        require(len(values) == len(columns), "精简轨迹行长度错误")
        row = dict(zip(columns, values))
        mode, k, a, emitted = [row[x] for x in ("mode", "drafted", "accepted", "emitted")]
        require(mode in ("speculative", "target_only"), "未知策略模式")
        require(all(type(x) is int for x in (k, a, emitted)) and 0 <= a <= k and emitted >= 1, "轨迹计数无效")
        if mode == "target_only":
            require(k == a == 0 and emitted == 1, "目标独立步骤计数错误")
            target_only += 1
        else:
            require(k >= 1 and a <= emitted <= a + 1, "接受数与实际输出数不一致")
        seconds = row["adaptive_round_seconds"]
        require(seconds is None or (isinstance(seconds, (int, float)) and math.isfinite(seconds) and seconds >= 0), "轮次时间无效")
        nodes.append(dict(stage=mode, first_new_token=count + 1, last_new_token=count + emitted,
            continuation_round_1based=index, target_call_1based=policy["calibration_generated_tokens"] + index,
            drafted=k, accepted=a, emitted=emitted, adaptive_round_seconds=seconds))
        drafted += k
        accepted += a
        count += emitted
    require(count == record["output_tokens"], "校准加续算输出总数不一致")
    require(drafted == policy["drafted_tokens"] and accepted == policy["accepted_draft_tokens"] and target_only == policy["target_only_steps"], "策略汇总计数与轨迹不一致")
    require(policy["draft_started"] == (drafted > 0), "起草标志与轨迹不一致")
    return nodes


def locate(nodes, position):
    require(type(position) is int and position > 0, "分歧位置无效")
    matches = [n for n in nodes if n["first_new_token"] <= position <= n["last_new_token"]]
    require(len(matches) <= 1, "输出区间重叠")
    if not matches:
        return dict(stage="actual_output_ended", continuation_round_1based=None, target_call_1based=None)
    node = dict(matches[0])
    node["offset_in_emission_1based"] = position - node["first_new_token"] + 1
    return node


def path_summary(nodes):
    signature = [{k: v for k, v in node.items() if k != "adaptive_round_seconds"} for node in nodes]
    phases = []
    for node in nodes:
        if phases and phases[-1]["stage"] == node["stage"]:
            phases[-1]["last_new_token"] = node["last_new_token"]
            phases[-1]["recorded_steps"] += 1
        else:
            phases.append(dict(stage=node["stage"], first_new_token=node["first_new_token"], last_new_token=node["last_new_token"], recorded_steps=1))
    seen_spec = False
    fallback = None
    for node in nodes:
        if node["stage"] == "speculative":
            seen_spec = True
        if seen_spec and node["stage"] == "target_only" and fallback is None:
            fallback = node["first_new_token"]
    return dict(segments=phases, first_fallback_new_token=fallback,
        compact_path_sha256=hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest())


def collect(reports, audit, filenames):
    """All records are checked; warmup and measurement counts remain separate."""
    audit_cases = {c["id"]: c for c in audit["cases"]}
    require(audit.get("complete") is True, "参考审计未完成")
    original = set()
    for case in audit["cases"]:
        for method in case["methods"]:
            require(method["status"] in ("exact_match", "token_mismatch"), "参考审计含结构或运行错误")
            changed = difference(case["reference_token_ids"], method["output_token_ids"]) is not None
            require(changed == (method["status"] == "token_mismatch"), "原审计状态与 token 不一致")
            if changed:
                original.add((case["id"], method["name"]))
    occurrences = []
    groups = {}
    scanned = Counter()
    for report in sorted(reports, key=lambda r: r["run_index"]):
        require(report["manifest_sha256"] == audit["manifest_sha256"], "冻结版本不同")
        require(report["methods"] == audit["methods"], "方法列表与审计不同")
        run = report["run_index"]
        measured_mismatches = 0
        for case in report["cases"]:
            old = audit_cases[case["id"]]
            for field in ("prompt", "input_tokens", "max_new_tokens", "reference_token_ids", "task", "response_intent", "language"):
                require(case[field] == old[field], f"案例与参考审计不同：{field}")
            for record in case["records"]:
                phase = record["phase"]
                require(phase in ("warmup", "measurement"), "未知测量阶段")
                scanned[phase] += 1
                diff = difference(case["reference_token_ids"], record["output_token_ids"])
                require(record["output_match"] == (diff is None), "输出一致性标志错误")
                require(record["first_difference_new_token_1based"] == (None if diff is None else diff["position_1based"]), "首次分歧位置与实际 token 不符")
                nodes = strategy_path(record)
                key = (case["id"], record["method"])
                if key not in groups:
                    groups[key] = dict(case_id=key[0], method=key[1], present_in_original_audit=key in original,
                        measurement_samples=0, measurement_mismatches=0, warmup_samples=0, warmup_mismatches=0,
                        first_difference_positions=[], occurrence_ids=[])
                group = groups[key]
                group[phase + "_samples"] += 1
                if diff is None:
                    continue
                group[phase + "_mismatches"] += 1
                measured_mismatches += phase == "measurement"
                if phase == "measurement":
                    group["first_difference_positions"].append(diff["position_1based"])
                occurrence_id = f"run{run}/{case['id']}/{record['method']}/{phase}/{record['round'] + 1}"
                group["occurrence_ids"].append(occurrence_id)
                policy = record["policy"]
                node = locate(nodes, diff["position_1based"])
                window_start = max(0, diff["position_1based"] - 6)
                window_end = diff["position_1based"] + 5
                occurrences.append(dict(id=occurrence_id, source_file=filenames[run], run_index=run,
                    case_id=case["id"], method=record["method"], phase=phase,
                    round_1based=record["round"] + 1, source_round_0based=record["round"],
                    execution_slot_1based=record["slot"] + 1, execution_order=record["order"],
                    present_in_original_audit=key in original, difference=diff, emitter=node,
                    reference_length=len(case["reference_token_ids"]), actual_length=len(record["output_token_ids"]),
                    seconds=record["seconds"], ended_with_eos=record["ended_with_eos"], cap_without_eos=record["cap_without_eos"],
                    token_window=dict(start_new_token_1based=window_start + 1, reference=case["reference_token_ids"][window_start:window_end], actual=record["output_token_ids"][window_start:window_end]),
                    calibration_generated_tokens=policy["calibration_generated_tokens"],
                    calibration_decode_seconds_per_token=policy.get("calibration_decode_seconds_per_token"),
                    entry_reason=policy.get("entry_reason"), controller_final=policy.get("controller_final"),
                    path_summary=path_summary(nodes), strategy_path=nodes))
        require(measured_mismatches == report["measured_token_mismatches_vs_saved_hf"], "运行报告不一致总数与重新计算不同")
        count = sum(r["phase"] == "measurement" for c in report["cases"] for r in c["records"])
        require(count == report["completed_measured_requests"], "运行报告正式请求总数不同")
    failed_groups = []
    for key in sorted(groups):
        group = groups[key]
        if group["measurement_mismatches"] or group["warmup_mismatches"]:
            group["first_difference_positions"] = sorted(set(group["first_difference_positions"]))
            failed_groups.append(group)
    measured = [o for o in occurrences if o["phase"] == "measurement"]
    new_groups = [g for g in failed_groups if g["measurement_mismatches"] and not g["present_in_original_audit"]]
    return dict(summary=dict(measured_requests=scanned["measurement"], warmup_requests=scanned["warmup"],
        measured_mismatches=len(measured), warmup_mismatches=len(occurrences) - len(measured),
        measured_mismatch_groups=sum(g["measurement_mismatches"] > 0 for g in failed_groups),
        original_audit_mismatch_groups=len(original), new_measured_mismatch_groups=len(new_groups),
        new_measured_mismatches=sum(g["measurement_mismatches"] for g in new_groups)),
        groups=failed_groups, occurrences=occurrences)


def load_sources(summary_path, audit_path):
    summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    audit = json.loads(audit_path.read_text(encoding="utf-8-sig"))
    require(summary.get("complete") is True, "测速汇总未完成")
    require(summary["manifest_sha256"] == audit["manifest_sha256"], "汇总与审计冻结版本不同")
    reports, provenance, filenames = [], [], {}
    for item in summary["input_files"]:
        require(Path(item["file"]).name == item["file"] and "\\" not in item["file"], "运行报告应为当前目录内文件名")
        path = summary_path.parent / item["file"]
        require(sha(path) == item["sha256"], f"运行报告哈希不匹配：{path.name}")
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        require(report["source_audit_sha256"] == sha(audit_path), "原审计哈希不匹配")
        reports.append(report)
        filenames[report["run_index"]] = path.name
        provenance.append(dict(file=path.name, sha256=sha(path)))
    from summarize_frozen_benchmark import validate_runs
    validate_runs(reports)
    return reports, audit, filenames, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--audit", default="results/frozen_consistency_audit_20261206T125253_870246Z.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    summary_path = Path(args.summary)
    audit_path = Path(args.audit)
    if not summary_path.is_absolute():
        summary_path = root / summary_path
    if not audit_path.is_absolute():
        audit_path = root / audit_path
    reports, audit, filenames, provenance = load_sources(summary_path, audit_path)
    result = collect(reports, audit, filenames)
    result.update(complete=True, manifest_sha256=audit["manifest_sha256"],
        created_at_utc=datetime.now(timezone.utc).isoformat(), source_runs=provenance,
        source_summary=dict(file=summary_path.name, sha256=sha(summary_path)),
        source_audit=dict(file=audit_path.name, sha256=sha(audit_path)), script_sha256=sha(Path(__file__)),
        limitations=["Offline inventory, not model replay, speed reanalysis or a causal diagnosis.",
            "Target call indices are inferred from recorded calibration counts and emitted rounds under the frozen implementation.",
            "Compact paths omit rejected draft token IDs, K/V tensors and logits. Equal path signatures do not establish equal cache contents or full computational paths.",
            "New means absent from the original single audit, not a newly introduced code defect. Warmup is counted separately."])
    lines = ["测速不一致离线清单", json.dumps(result["summary"], ensure_ascii=False), "", "正式测量中的新增组合："]
    for group in result["groups"]:
        if group["measurement_mismatches"] and not group["present_in_original_audit"]:
            lines.append(f"{group['case_id']}/{group['method']}: {group['measurement_mismatches']}/{group['measurement_samples']}，首次位置={group['first_difference_positions']}")
    lines.append("\n新增组合的每次正式不一致：轮次和执行位置均为从 1 开始")
    for item in result["occurrences"]:
        if item["phase"] != "measurement" or item["present_in_original_audit"]:
            continue
        emitter = item["emitter"]
        segments = " -> ".join(f"{s['stage']}[{s['first_new_token']}..{s['last_new_token']}]" for s in item["path_summary"]["segments"])
        lines.append(f"run{item['run_index']} | {item['case_id']}/{item['method']} | 测量轮次={item['round_1based']} | 执行位置={item['execution_slot_1based']} | 分歧token={item['difference']['position_1based']} | 阶段={emitter['stage']} | 续算轮次={emitter.get('continuation_round_1based')} | 推定目标调用={emitter.get('target_call_1based')}")
        lines.append("  路径：" + segments)
        lines.append(f"  参考token={item['difference']['reference_token']}，实际token={item['difference']['actual_token']}；来源={item['source_file']}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = summary_path.parent / f"benchmark_mismatch_inventory_{stamp}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    path.with_suffix(".txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("\n完整清单：", path)
    print("终端摘要：", path.with_suffix(".txt"))
    print("没有重跑模型、修改策略或改变原测速结果。精简路径不足以直接重放完整缓存历史。")


if __name__ == "__main__":
    main()
