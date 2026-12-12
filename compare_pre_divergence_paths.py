"""Offline comparison of completed path history before a divergence token."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from inventory_benchmark_mismatches import (
    collect,
    difference,
    load_sources,
    require,
    sha,
    strategy_path,
)


def digest(value):
    data = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def prefix_signature(record, position):
    """Exclude the entire round emitting position, including its counters."""
    require(type(position) is int and position > 0, "分歧位置必须是正整数")
    require(position <= len(record["output_token_ids"]), "记录未生成该位置")

    nodes = strategy_path(record)
    completed = [
        {
            key: value
            for key, value in node.items()
            if key != "adaptive_round_seconds"
        }
        for node in nodes
        if node["last_new_token"] < position
    ]

    # No fields from the emitting round are added to this signature.
    payload = {
        "position_1based": position,
        "completed_nodes": completed,
    }
    return digest(payload), completed


def analyze(reports, audit, filenames):
    inventory = collect(reports, audit, filenames)

    records_by_key = {}
    references = {}
    cutoffs = {}
    skipped_length_mismatches = []

    for report in sorted(reports, key=lambda item: item["run_index"]):
        for case in report["cases"]:
            for record in case["records"]:
                if record["phase"] != "measurement":
                    continue

                key = (case["id"], record["method"])
                references[key] = case["reference_token_ids"]

                entry = {
                    "source_file": filenames[report["run_index"]],
                    "run_index": report["run_index"],
                    "record": record,
                }
                records_by_key.setdefault(key, []).append(entry)

                diff = difference(
                    case["reference_token_ids"], record["output_token_ids"]
                )
                if diff is None:
                    continue

                if diff["kind"] == "length":
                    skipped_length_mismatches.append({
                        "case_id": key[0],
                        "method": key[1],
                        "run_index": report["run_index"],
                        "round_1based": record["round"] + 1,
                        "difference": diff,
                    })
                    continue

                cutoffs.setdefault(key, set()).add(diff["position_1based"])

    comparisons = []

    for key in sorted(cutoffs):
        reference = references[key]
        entries = records_by_key[key]

        for position in sorted(cutoffs[key]):
            buckets = {}
            exclusions = {
                "earlier_prefix_mismatch": 0,
                "output_ended_before_position": 0,
            }

            for entry in entries:
                record = entry["record"]
                actual = record["output_token_ids"]

                common = min(len(actual), position - 1)
                if actual[:common] != reference[:common]:
                    exclusions["earlier_prefix_mismatch"] += 1
                    continue

                if len(actual) < position:
                    exclusions["output_ended_before_position"] += 1
                    continue

                require(
                    actual[:position - 1] == reference[:position - 1],
                    "纳入记录的参考前缀不一致",
                )

                signature, completed = prefix_signature(record, position)
                bucket = buckets.setdefault(signature, {
                    "signature": signature,
                    "completed_nodes": completed,
                    "completed_through_token": (
                        completed[-1]["last_new_token"] if completed else 0
                    ),
                    "members": [],
                })
                require(
                    bucket["completed_nodes"] == completed,
                    "签名相同但路径内容不同",
                )

                bucket["members"].append({
                    "source_file": entry["source_file"],
                    "run_index": entry["run_index"],
                    "round_1based": record["round"] + 1,
                    "execution_slot_1based": record["slot"] + 1,
                    "token_at_position": actual[position - 1],
                    "reference_token": reference[position - 1],
                    "token_matches_reference": (
                        actual[position - 1] == reference[position - 1]
                    ),
                })

            paths = []
            for bucket in buckets.values():
                members = sorted(
                    bucket["members"],
                    key=lambda item: (
                        item["run_index"],
                        item["round_1based"],
                        item["execution_slot_1based"],
                    ),
                )
                matching = [
                    item for item in members if item["token_matches_reference"]
                ]
                mismatching = [
                    item for item in members
                    if not item["token_matches_reference"]
                ]
                runs = sorted({item["run_index"] for item in members})

                bucket.update(
                    members=members,
                    samples=len(members),
                    token_matches=len(matching),
                    token_mismatches=len(mismatching),
                    mixed_outcomes=bool(matching and mismatching),
                    first_match=matching[0] if matching else None,
                    first_mismatch=mismatching[0] if mismatching else None,
                    within_run_mixed=[
                        run for run in runs
                        if {
                            item["token_matches_reference"]
                            for item in members
                            if item["run_index"] == run
                        } == {True, False}
                    ],
                )
                paths.append(bucket)

            eligible = sum(path["samples"] for path in paths)
            require(
                eligible + sum(exclusions.values()) == len(entries),
                "对照记录覆盖计数错误",
            )

            comparisons.append({
                "case_id": key[0],
                "method": key[1],
                "position_1based": position,
                "reference_prefix_sha256": digest(reference[:position - 1]),
                "reference_token": reference[position - 1],
                "source_records": len(entries),
                "eligible_records": eligible,
                "exclusions": exclusions,
                "distinct_pre_paths": len(paths),
                "mixed_pre_path_groups": sum(
                    path["mixed_outcomes"] for path in paths
                ),
                "paths": paths,
            })

    return {
        "summary": {
            "source_measured_records": inventory["summary"]["measured_requests"],
            "source_measured_mismatches": (
                inventory["summary"]["measured_mismatches"]
            ),
            "case_method_position_comparisons": len(comparisons),
            "eligible_record_comparison_pairs": sum(
                item["eligible_records"] for item in comparisons
            ),
            "pre_path_groups": sum(
                item["distinct_pre_paths"] for item in comparisons
            ),
            "mixed_pre_path_groups": sum(
                item["mixed_pre_path_groups"] for item in comparisons
            ),
            "comparisons_with_mixed_pre_paths": sum(
                item["mixed_pre_path_groups"] > 0 for item in comparisons
            ),
            "skipped_length_mismatch_records": len(skipped_length_mismatches),
        },
        "comparisons": comparisons,
        "skipped_length_mismatches": skipped_length_mismatches,
    }


def render(result):
    lines = [
        "首次分歧前的已完成轮次路径对照",
        json.dumps(result["summary"], ensure_ascii=False),
        "",
        "一致/不一致均指指定位置的 token，不代表完整回答。",
    ]

    for comparison in result["comparisons"]:
        lines.append(
            f"\n{comparison['case_id']}/{comparison['method']}"
            f" | 位置={comparison['position_1based']}"
            f" | 纳入={comparison['eligible_records']}"
            f"/{comparison['source_records']}"
            f" | 路径数={comparison['distinct_pre_paths']}"
            f" | 混合组数={comparison['mixed_pre_path_groups']}"
        )
        lines.append(
            "  排除：" + json.dumps(
                comparison["exclusions"], ensure_ascii=False
            )
        )

        for path in comparison["paths"]:
            lines.append(
                f"  签名={path['signature'][:12]}"
                f" | 已完成历史至 token={path['completed_through_token']}"
                f" | 该位置一致={path['token_matches']}"
                f" | 该位置不一致={path['token_mismatches']}"
                f" | 单次运行内混合={path['within_run_mixed']}"
            )

            if path["mixed_outcomes"]:
                for label, member in (
                    ("一致示例", path["first_match"]),
                    ("不一致示例", path["first_mismatch"]),
                ):
                    lines.append(
                        f"    {label}: run{member['run_index']}"
                        f"，测量轮次={member['round_1based']}"
                        f"，执行位置={member['execution_slot_1based']}"
                        f"，token={member['token_at_position']}"
                        f"，来源={member['source_file']}"
                    )

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True)
    parser.add_argument(
        "--audit",
        default="results/frozen_consistency_audit_20261206T125253_870246Z.json",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    summary_path = Path(args.summary)
    audit_path = Path(args.audit)
    if not summary_path.is_absolute():
        summary_path = root / summary_path
    if not audit_path.is_absolute():
        audit_path = root / audit_path

    reports, audit, filenames, provenance = load_sources(
        summary_path, audit_path
    )
    result = analyze(reports, audit, filenames)
    result.update(
        complete=True,
        schema_version=1,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        manifest_sha256=audit["manifest_sha256"],
        source_runs=provenance,
        source_summary={
            "file": summary_path.name,
            "sha256": sha(summary_path),
        },
        source_audit={
            "file": audit_path.name,
            "sha256": sha(audit_path),
        },
        script_sha256=sha(Path(__file__).resolve()),
        dependency_sha256={
            name: sha(root / name)
            for name in (
                "inventory_benchmark_mismatches.py",
                "summarize_frozen_benchmark.py",
            )
        },
        comparison_definition={
            "cutoffs": "Observed first token mismatches in formal measurements.",
            "eligibility": "Reference-identical tokens before the cutoff.",
            "outcome": "Token equality at the cutoff only.",
            "signature": (
                "Completed recorded nodes ending strictly before the cutoff; "
                "timings removed. Entire emitting round excluded."
            ),
        },
        limitations=[
            "Retrospective comparison, not an independent predictive test.",
            "Cutoffs are selected from observed mismatches.",
            "The same record may enter multiple cutoff comparisons.",
            "Length-only mismatches are listed separately, not compared.",
            "An emitting block may start before the cutoff; its entire round "
            "is excluded, so the signature may omit some earlier tokens.",
            "Equal signatures do not establish equal draft token IDs, "
            "KV tensors, logits, or actual kernel execution.",
            "The emitting round and its call shape are not compared.",
            "Mixed outcomes do not prove nondeterminism or identify a cause.",
        ],
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = summary_path.parent / f"pre_divergence_paths_{stamp}.json"
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    text = render(result)
    output.with_suffix(".txt").write_text(text, encoding="utf-8")
    print(text)
    print("\n完整报告：", output)
    print("终端摘要：", output.with_suffix(".txt"))
    print("这是已完成轮次的粗粒度历史对照，不是完整计算轨迹重放。")


if __name__ == "__main__":
    main()