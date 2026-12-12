"""Group compact paths within case/method; never infer equal KV contents."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from inventory_benchmark_mismatches import collect, difference, load_sources, path_summary, require, sha, strategy_path


def token_hash(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def compare(reports, audit, filenames):
    # Recheck every saved outcome and accounting, including warmups.
    checked = collect(reports, audit, filenames)
    new_keys = {(g["case_id"], g["method"]) for g in checked["groups"] if g["measurement_mismatches"] and not g["present_in_original_audit"]}
    all_groups = {}
    for report in sorted(reports, key=lambda r: r["run_index"]):
        for case in report["cases"]:
            for record in case["records"]:
                if record["phase"] != "measurement":
                    continue
                key = (case["id"], record["method"])
                group = all_groups.setdefault(key, dict(case_id=key[0], method=key[1], newly_mismatching_combination=key in new_keys, paths={}))
                nodes = strategy_path(record)
                compact = path_summary(nodes)
                signature = compact["compact_path_sha256"]
                canonical = [{k: v for k, v in n.items() if k != "adaptive_round_seconds"} for n in nodes]
                bucket = group["paths"].setdefault(signature, dict(signature=signature, canonical_path=canonical,
                    segments=compact["segments"], first_fallback_new_token=compact["first_fallback_new_token"], members=[]))
                require(bucket["canonical_path"] == canonical, "路径哈希相同但内容不同")
                diff = difference(case["reference_token_ids"], record["output_token_ids"])
                bucket["members"].append(dict(source_file=filenames[report["run_index"]], run_index=report["run_index"],
                    round_1based=record["round"] + 1, source_round_0based=record["round"],
                    slot_1based=record["slot"] + 1, output_match=record["output_match"], difference=diff,
                    output_token_ids=record["output_token_ids"], output_sha256=token_hash(record["output_token_ids"]),
                    seconds=record["seconds"], calibration_decode_seconds_per_token=record["policy"].get("calibration_decode_seconds_per_token"),
                    entry_reason=record["policy"].get("entry_reason"), controller_final=record["policy"].get("controller_final")))
    groups = []
    for key in sorted(all_groups):
        group = all_groups[key]
        paths = list(group["paths"].values())
        for bucket in paths:
            members = bucket["members"]
            matched = [m for m in members if m["output_match"]]
            mismatched = [m for m in members if not m["output_match"]]
            bucket.update(samples=len(members), matches=len(matched), mismatches=len(mismatched),
                mixed_outcomes=bool(matched and mismatched), output_variants=len({tuple(m["output_token_ids"]) for m in members}))
            # Examples are the first chronological records, never selected by speed.
            bucket["first_match"] = matched[0] if matched else None
            bucket["first_mismatch"] = mismatched[0] if mismatched else None
            run_ids = sorted({m["run_index"] for m in members})
            bucket["within_run_mixed"] = [run for run in run_ids if {m["output_match"] for m in members if m["run_index"] == run} == {True, False}]
        group["paths"] = paths
        group.update(samples=sum(b["samples"] for b in paths), matches=sum(b["matches"] for b in paths),
            mismatches=sum(b["mismatches"] for b in paths), distinct_paths=len(paths),
            mixed_path_groups=sum(b["mixed_outcomes"] for b in paths),
            path_groups_with_multiple_outputs=sum(b["output_variants"] > 1 for b in paths))
        groups.append(group)
    return dict(groups=groups, summary=dict(case_method_groups=len(groups), measured_samples=sum(g["samples"] for g in groups),
        measured_mismatches=sum(g["mismatches"] for g in groups), compact_path_groups=sum(g["distinct_paths"] for g in groups),
        mixed_path_groups=sum(g["mixed_path_groups"] for g in groups),
        case_method_groups_with_mixed_paths=sum(g["mixed_path_groups"] > 0 for g in groups),
        newly_mismatching_combinations=len(new_keys),
        new_combinations_with_mixed_paths=sum(g["newly_mismatching_combination"] and g["mixed_path_groups"] > 0 for g in groups)),
        original_inventory_counts=checked["summary"])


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
    result = compare(reports, audit, filenames)
    require(result["summary"]["measured_samples"] == result["original_inventory_counts"]["measured_requests"], "正式样本覆盖不完整")
    result.update(complete=True, created_at_utc=datetime.now(timezone.utc).isoformat(), manifest_sha256=audit["manifest_sha256"],
        source_runs=provenance, source_summary=dict(file=summary_path.name, sha256=sha(summary_path)),
        source_audit=dict(file=audit_path.name, sha256=sha(audit_path)), script_sha256=sha(Path(__file__)),
        dependency_sha256={name: sha(root / name) for name in ("inventory_benchmark_mismatches.py", "benchmark_frozen.py", "summarize_frozen_benchmark.py")},
        signature_definition="Within the same case and method: calibration steps, stage, emitted token ranges, inferred call/round indices and drafted/accepted/emitted counts. Excludes timings, output IDs, final controller estimates and entry reason; these remain visible per member.",
        limitations=["Formal measurements only; warmups are checked but not pooled.",
            "Same compact signature does not mean same rejected draft IDs, logits, KV tensors or execution kernels; these were not recorded.",
            "Mixed outcomes show this signature alone does not distinguish consistency in these samples. No mixed group does not prove sufficiency or causation.",
            "Both matching and mismatching outputs are preserved. A mismatching-only group may contain multiple distinct outputs."])
    lines = ["同案例、同方法的精简策略路径对照", json.dumps(result["summary"], ensure_ascii=False), "", "新增不一致组合："]
    for group in result["groups"]:
        if not group["newly_mismatching_combination"]:
            continue
        lines.append(f"\n{group['case_id']}/{group['method']} | 一致={group['matches']}/{group['samples']} | 路径数={group['distinct_paths']} | 同路径混合结果组数={group['mixed_path_groups']}")
        for bucket in group["paths"]:
            segments = " -> ".join(f"{s['stage']}[{s['first_new_token']}..{s['last_new_token']}]" for s in bucket["segments"])
            lines.append(f"  路径={bucket['signature'][:12]} | 一致={bucket['matches']} | 不一致={bucket['mismatches']} | 不同输出数={bucket['output_variants']} | 同一次运行内出现混合结果的编号={bucket['within_run_mixed']}")
            lines.append("    " + segments)
            if bucket["mixed_outcomes"]:
                for label, member in [("首个一致示例", bucket["first_match"]), ("首个不一致示例", bucket["first_mismatch"])]:
                    position = member["difference"]["position_1based"] if member["difference"] else None
                    lines.append(f"    {label}: run{member['run_index']}，正式测量轮次={member['round_1based']}，执行位置={member['slot_1based']}，首次分歧={position}，来源={member['source_file']}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = summary_path.parent / f"benchmark_path_outcomes_{stamp}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    path.with_suffix(".txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("\n完整结果：", path)
    print("终端摘要：", path.with_suffix(".txt"))
    print("路径段摘要相同不一定是完整签名相同；完整签名还包括每轮接受与输出计数。相同签名也不证明缓存相同。")


if __name__ == "__main__":
    main()
