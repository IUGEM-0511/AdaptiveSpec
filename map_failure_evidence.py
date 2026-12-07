"""Offline evidence inventory. Does not rerun models or change audit outcomes."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b), 1):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b)) + 1


def failures_from_audit(audit):
    require(audit.get("complete") is True, "审计未完成")
    rows = []
    seen = set()
    comparisons = 0
    for case in audit["cases"]:
        for method in case["methods"]:
            comparisons += 1
            key = (case["id"], method["name"])
            require(key not in seen, "审计含重复案例/方法")
            seen.add(key)
            require(method["status"] in ("exact_match", "token_mismatch"), "审计含运行或结构错误")
            position = first_difference(case["reference_token_ids"], method["output_token_ids"])
            if method["status"] == "exact_match":
                require(position is None, "exact_match 与 token 内容矛盾")
                continue
            require(not method.get("structural_errors"), "分歧记录含结构错误")
            require(position is not None and position == method["first_difference_new_token_1based"], "首次分歧位置错误")
            require(position <= min(len(case["reference_token_ids"]), len(method["output_token_ids"])), "当前汇总器不支持纯长度分歧")
            rows.append(dict(case_id=case["id"], method=method["name"], position=position,
                reference_token=case["reference_token_ids"][position - 1], actual_token=method["output_token_ids"][position - 1],
                reference_prefix=case["reference_token_ids"][:position - 1],
                prompt_tokens=case["input_tokens"], direct_replay=[], fixed_trajectory_precision=[], reference_prefix_precision=[], related_other_methods=[]))
    require(comparisons == audit["expected_comparisons"], "审计比较数量不完整")
    require(len(audit["cases"]) == audit["expected_cases"], "审计案例数量不完整")
    return rows, comparisons


def same_location(row, evidence):
    return all(row[k] == evidence[k] for k in ("case_id", "position", "reference_token", "actual_token"))


def attach(rows, evidence):
    matched = False
    for row in rows:
        if not same_location(row, evidence):
            continue
        if evidence.get("reference_prefix") != row["reference_prefix"]:
            continue
        matched = True
        ref = {k: evidence[k] for k in ("file", "sha256", "kind", "method", "dependencies", "scope")}
        if evidence["kind"] == "reference_prefix_precision":
            row["reference_prefix_precision"].append(ref)
        elif evidence["method"] == row["method"]:
            row[evidence["kind"]].append(ref)
        else:
            row["related_other_methods"].append(ref)
    require(matched, "没有匹配的失败位置及参考前缀")


def finalize(rows):
    for row in rows:
        row["direct_replay_covered"] = bool(row["direct_replay"])
        row["fixed_trajectory_precision_covered"] = bool(row["fixed_trajectory_precision"])
        row["missing"] = []
        if not row["direct_replay"]:
            row["missing"].append("method_specific_replay")
        if not row["fixed_trajectory_precision"]:
            row["missing"].append("method_specific_fixed_trajectory_fp16_fp32")
    return dict(failure_groups=len(rows), direct_replay_groups=sum(r["direct_replay_covered"] for r in rows),
        fixed_trajectory_precision_groups=sum(r["fixed_trajectory_precision_covered"] for r in rows),
        reference_prefix_precision_groups=sum(bool(r["reference_prefix_precision"]) for r in rows),
        groups_missing_direct_replay=sum(not r["direct_replay_covered"] for r in rows),
        groups_missing_fixed_trajectory_precision=sum(not r["fixed_trajectory_precision_covered"] for r in rows))


def inventory(audit_path, results_dir, expected_failures):
    audit = read(audit_path)
    rows, comparisons = failures_from_audit(audit)
    require(len(rows) == expected_failures, "失败组数与指定数量不一致，请核对审计文件")
    manifest = audit["manifest_sha256"]
    audit_hash = digest(audit_path)
    excluded, accepted = [], []

    def case_of(source, case_id):
        return next(c for c in source["cases"] if c["id"] == case_id)

    def local_file(name):
        # Resolve moved Windows report references inside the chosen results folder.
        basename = PureWindowsPath(name).name
        require(basename not in ("", ".", ".."), "无效文件引用")
        path = results_dir / basename
        require(path.is_file(), f"缺少依赖文件：{basename}")
        return path

    def dependency(name, hashes, expected=None):
        path = local_file(name)
        sha = digest(path)
        require(expected is None or sha == expected, f"依赖文件哈希不匹配：{path.name}")
        hashes[path.name] = sha
        return read(path)

    def link_source(run, method, hashes):
        require(run["manifest_sha256"] == manifest, "原始诊断冻结版本不同")
        source = dependency(run["source_report"], hashes, run.get("source_report_sha256"))
        require(source["manifest_sha256"] == manifest, "源报告冻结版本不同")
        a, b = case_of(audit, run["case_id"]), case_of(source, run["case_id"])
        for key in ("prompt", "input_tokens", "max_new_tokens", "reference_token_ids"):
            require(a[key] == b[key], f"源报告与本次审计条件不同：{key}")
        x = next(m for m in a["methods"] if m["name"] == method)
        y = next(m for m in b["methods"] if m["name"] == method)
        require(x["output_token_ids"] == y["output_token_ids"], "源报告与审计实际输出不同")
        return a, x

    def prefix_check(run, row_case, position):
        prefix = run.get("reference_prefix_token_ids")
        require(prefix is not None and len(prefix) == row_case["input_tokens"] + position - 1, "参考前缀长度错误")
        require(prefix[:row_case["input_tokens"]] == run["prompt_token_ids"], "提示 token 前缀错误")
        require(prefix[row_case["input_tokens"]:] == row_case["reference_token_ids"][:position - 1], "参考输出前缀错误")

    def vectors(run, hashes):
        name = run.get("logits_file", run.get("vectors_file"))
        require(name is not None, "缺少 logits 文件引用")
        path = local_file(name)
        sha = digest(path)
        require(run.get("vectors_sha256", sha) == sha, "原始向量文件哈希不匹配")
        hashes[path.name] = sha

    patterns = ["frozen_mismatch_diagnostic_*.json", "adaptive_trace_diagnostic_*.json", "adaptive_precision_comparison_*.json", "target_precision_comparison_*.json"]
    paths = sorted({path for pattern in patterns for path in results_dir.glob(pattern)})
    for path in paths:
        try:
            report = read(path)
            deps = {}
            legacy_prefix = path.name.startswith("target_precision_comparison_")
            require(legacy_prefix or report.get("complete") is True, "报告未完成或失败")
            if path.name.startswith("frozen_mismatch_diagnostic_"):
                require(report.get("diagnostic_revision") == 2, "仅支持已修正实际输出定位的 v2")
                require(report.get("reproduced_entire_previous_spec_output") is True and report.get("captured_argmax_matches_emitted") is True and report.get("capture", {}).get("prefix_matches_reference") is True, "旧版重放验证不完整")
                # Explicit adapter: v2 script exclusively diagnoses spec_k1.
                method, kind = "spec_k1", "direct_replay"
                case, actual = link_source(report, method, deps)
                require(report["replay_token_ids"] == actual["output_token_ids"], "重放序列不同")
                position = report["difference_new_token_1based"]
                ref, token = report["reference_token"], report["previous_spec_token"]
                require(report["actual_first_difference"] == position, "重放首次分歧位置不同")
                scope = "Legacy v2 spec_k1 adapter; source reference and full actual sequence matched to audit."
            elif path.name.startswith("adaptive_trace_diagnostic_"):
                method, kind = report["method"], "direct_replay"
                require(report.get("reproduced_recorded_tokens_through_difference") is True and report.get("prefix_matches_reference") is True, "重放或前缀检查未通过")
                require(report["verified_calls"] and all(c["match"] for c in report["verified_calls"]), "存在重放偏离")
                case, actual = link_source(report, method, deps)
                position = report["difference_new_token_1based"]
                prefix_check(report, case, position)
                vectors(report, deps)
                ref, token = report["reference_token"], report["recorded_actual_token"]
                require(report["comparisons"]["A_recorded_path"]["argmax_token"] == token, "捕获 argmax 不匹配")
                scope = "Method-specific saved trajectory replay through first difference only."
            elif path.name.startswith("adaptive_precision_comparison_"):
                from adaptive_trace_precision import validate_pair
                require(report.get("experiment") == "fixed_trajectory_precision_comparison_v1", "精度比较类型不匹配")
                require(len(report["source_reports"]) == len(report["source_report_hashes"]) == 2, "精度配对依赖不完整")
                runs = [dependency(name, deps, sha) for name, sha in zip(report["source_reports"], report["source_report_hashes"])]
                validate_pair(*runs)
                run = runs[0]
                method, kind = run["method"], "fixed_trajectory_precision"
                case, actual = link_source(run, method, deps)
                position = run["difference_new_token_1based"]
                require(report["case_id"] == run["case_id"] and report["method"] == method and report["difference_new_token_1based"] == position, "比较摘要身份与原始报告不同")
                for item in runs:
                    prefix_check(item, case, position)
                    vectors(item, deps)
                ref, token = run["reference_token"], run["recorded_actual_token"]
                scope = "Method-specific teacher-forced FP16/FP32 trajectory; not free-generation replay."
            else:
                require(len(report["reports"]) == 2, "参考前缀精度配对不完整")
                runs = [dependency(name, deps) for name in report["reports"]]
                require({r["dtype"] for r in runs} == {"fp16", "fp32"}, "参考前缀精度类型错误")
                require(all(r.get("complete") is True for r in runs), "参考前缀精度报告未完成")
                require(runs[0]["comparison_identity"] == runs[1]["comparison_identity"] == report["identity"], "参考前缀配对条件不同")
                run = runs[0]
                require(all(r["case_id"] == run["case_id"] for r in runs), "精度报告案例不同")
                case, actual = link_source(run, "spec_k1", deps)
                method, kind = None, "reference_prefix_precision"
                position = run["position_1based"]
                identity = report["identity"]
                require(identity["prompt_tokens"] == case["input_tokens"] and len(identity["prefix_token_ids"]) == case["input_tokens"] + position - 1, "参考前缀长度不匹配")
                require(identity["prefix_token_ids"][case["input_tokens"]:] == case["reference_token_ids"][:position - 1], "参考前缀内容不同")
                for item in runs:
                    vectors(item, deps)
                    require(item["position_1based"] == position, "参考前缀位置不同")
                ref, token = run["reference_token"], run["previous_spec_token"]
                scope = "Shared target-only reference-prefix evidence; no method-specific cache-history replay."
            evidence_manifest = report.get("manifest_sha256", report.get("identity", {}).get("manifest_sha256"))
            require(evidence_manifest == manifest, "证据冻结版本不同")
            evidence = dict(file=path.name, sha256=digest(path), kind=kind, method=method,
                case_id=case["id"], position=position, reference_token=ref, actual_token=token,
                reference_prefix=case["reference_token_ids"][:position - 1], dependencies=deps, scope=scope)
            attach(rows, evidence)
            accepted.append(evidence)
        except (ValueError, KeyError, StopIteration, OSError, TypeError, ImportError) as error:
            excluded.append(dict(file=path.name, reason=f"{type(error).__name__}: {error}"))
    summary = finalize(rows)
    return dict(created_at_utc=datetime.now(timezone.utc).isoformat(), manifest_sha256=manifest,
        source_audit=audit_path.name, source_audit_sha256=audit_hash,
        audit_comparisons=comparisons, audit_exact_matches=comparisons - len(rows),
        summary=summary, failures=rows, accepted_evidence=accepted, excluded_evidence=excluded,
        scan_patterns=patterns, inventory_complete=True, all_failure_groups_directly_replayed=all(r["direct_replay_covered"] for r in rows),
        limitations=["Inventory checks report metadata, provenance and referenced file hashes; it does not rerun models or recompute NPZ logits.", "Related methods and target-only prefix experiments do not count as direct method coverage.", "Legacy reports without original source hashes are linked by frozen version, prompt, reference tokens and actual output sequence; current hashes are recorded.", "Coverage is not proof of cause, cache correctness, answer quality, or full sequence equivalence."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--expected-failures", type=int, default=8)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    path = Path(args.audit)
    if not path.is_absolute():
        path = root / path
    result = inventory(path, path.parent, args.expected_failures)
    print("案例 / 方法 | 首次分歧 | 直接重放 | 固定轨迹精度 | 参考前缀精度 | 其他方法相关证据")
    for row in result["failures"]:
        print(f"{row['case_id']} / {row['method']} | {row['position']} | {bool(row['direct_replay'])} | {bool(row['fixed_trajectory_precision'])} | {bool(row['reference_prefix_precision'])} | {len(row['related_other_methods'])}")
    print("\n覆盖统计：", json.dumps(result["summary"], ensure_ascii=False))
    print("\n排除的证据文件：")
    for item in result["excluded_evidence"]:
        print(f"  {item['file']}: {item['reason']}")
    print("\n待补充的直接证据：")
    for row in result["failures"]:
        if row["missing"]:
            print(f"  {row['case_id']} / {row['method']}: {', '.join(row['missing'])}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    destination = path.parent / f"failure_evidence_inventory_{stamp}.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n映射报告已保存：", destination)
    print("本次仅整理证据；没有改变冻结审计结果，也没有作新的因果判断。")


if __name__ == "__main__":
    main()
