"""Summarize three complete runs, retaining every case and token mismatch."""
import argparse
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path

from benchmark_frozen import case_summary, require, sha, validate_coverage


def geometric_mean(values):
    require(values and all(math.isfinite(x) and x > 0 for x in values), "耗时比无效")
    return math.exp(statistics.mean(math.log(x) for x in values))


def validate_runs(reports):
    require(len(reports) == 3 and {r["run_index"] for r in reports} == {1, 2, 3}, "必须提供编号为 1、2、3 的三次独立运行")
    first = reports[0]
    for report in reports:
        require(report.get("complete") is True, "不能汇总部分运行")
        require(report["experiment"] == "frozen_generation_wall_v1", "实验类型不同")
        validate_coverage(report)
        for key in ("manifest_sha256", "script_sha256", "source_audit_sha256", "environment", "models", "methods", "timing_protocol", "gpu", "cuda_runtime", "attention_implementation", "draft_attention_implementation", "float32_matmul_precision"):
            require(report[key] == first[key], f"运行条件不一致：{key}")
        require([c["id"] for c in report["cases"]] == [c["id"] for c in first["cases"]], "案例顺序不同")
        for a, b in zip(first["cases"], report["cases"]):
            for key in ("prompt", "input_tokens", "max_new_tokens", "task", "response_intent", "language", "reference_token_ids"):
                require(a[key] == b[key], f"案例条件不同：{key}")


def combine(reports):
    validate_runs(reports)
    methods = reports[0]["methods"]
    cases = []
    for index, case in enumerate(reports[0]["cases"]):
        per_run = [case_summary(r["cases"][index], methods) for r in reports]
        item = {k: case[k] for k in ("id", "task", "response_intent", "language", "input_tokens", "max_new_tokens")}
        item["methods"] = {}
        for method in methods:
            values = [s[method] for s in per_run]
            item["methods"][method] = dict(
                median_of_run_median_seconds=statistics.median(v["median_seconds"] for v in values),
                median_of_run_median_paired_ratio=statistics.median(v["median_paired_latency_ratio_vs_manual"] for v in values),
                median_of_run_median_tokens_per_second=statistics.median(v["median_tokens_per_second"] for v in values),
                samples=sum(v["samples"] for v in values), match_saved_hf_samples=sum(v["match_saved_hf_samples"] for v in values),
                match_paired_manual_samples=sum(v["match_paired_manual_samples"] for v in values),
                output_length_min=min(v["output_length_min"] for v in values), output_length_max=max(v["output_length_max"] for v in values),
                eos_samples=sum(v["eos_samples"] for v in values), cap_without_eos_samples=sum(v["cap_without_eos_samples"] for v in values),
                by_run=[dict(run_index=r["run_index"], **v) for r, v in zip(reports, values)])
        cases.append(item)

    def group_summary(selected):
        result = {}
        for method in methods:
            values = [c["methods"][method] for c in selected]
            result[method] = dict(prompts=len(values),
                geometric_mean_descriptive_latency_ratio=geometric_mean([v["median_of_run_median_paired_ratio"] for v in values]),
                mean_prompt_latency_seconds=statistics.mean(v["median_of_run_median_seconds"] for v in values),
                mean_prompt_tokens_per_second=statistics.mean(v["median_of_run_median_tokens_per_second"] for v in values),
                samples=sum(v["samples"] for v in values), match_saved_hf_samples=sum(v["match_saved_hf_samples"] for v in values),
                match_paired_manual_samples=sum(v["match_paired_manual_samples"] for v in values),
                all_samples_match_saved_hf_prompts=sum(v["match_saved_hf_samples"] == v["samples"] for v in values),
                eos_samples=sum(v["eos_samples"] for v in values), cap_without_eos_samples=sum(v["cap_without_eos_samples"] for v in values))
        return result

    groups = {"all": group_summary(cases)}
    for key in ("task", "response_intent", "language"):
        for value in sorted({c[key] for c in cases}):
            groups[f"{key}:{value}"] = group_summary([c for c in cases if c[key] == value])
    return dict(cases=cases, groups=groups,
        aggregation="Each run: median of 7 paired round latency ratios per prompt. Across 3 runs: median of those 3 prompt ratios. Group: geometric mean with equal prompt weight. All mismatches retained. Latency uses median of per-run medians; throughput uses actual emitted tokens including EOS.",
        primary="online4 versus manual_target", complete=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs=3, help="有重复或部分运行时，显式指定三份完整报告；不得按速度挑选")
    args = parser.parse_args()
    from freeze_evaluation import ROOT, verify_bundle
    manifest, _ = verify_bundle()
    if args.reports:
        paths = [Path(p) if Path(p).is_absolute() else ROOT / p for p in args.reports]
    else:
        paths = sorted((ROOT / "results").glob("frozen_benchmark_run[123]_*.json"))
        require(len(paths) == 3, "结果目录不是恰好三份运行报告。请保留所有报告，并用 --reports 显式指定编号1/2/3各一份完整报告；不要按速度挑选。")
    reports = sorted([json.loads(p.read_text(encoding="utf-8-sig")) for p in paths], key=lambda r: r["run_index"])
    result = combine(reports)
    require(reports[0]["manifest_sha256"] == manifest["manifest_sha256"], "当前冻结版本不同")
    result.update(created_at_utc=datetime.now(timezone.utc).isoformat(), manifest_sha256=manifest["manifest_sha256"],
        input_files=[dict(file=p.name, sha256=sha(p)) for p in paths], summary_script_sha256=sha(Path(__file__)),
        warning="Descriptive timing of the frozen methods. Output mismatches remain failures of strict equality; latency ratios are not equivalent-output speedup claims.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = ROOT / "results" / f"frozen_benchmark_summary_{stamp}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for group, values in result["groups"].items():
        print(f"\n分组：{group}")
        for method, value in values.items():
            print(f"{method:14s} 提示均值耗时={value['mean_prompt_latency_seconds']:.3f}秒 | 描述性耗时比={value['geometric_mean_descriptive_latency_ratio']:.3f}x | 对原HF一致={value['match_saved_hf_samples']}/{value['samples']} | 对同轮manual一致={value['match_paired_manual_samples']}/{value['samples']}")
    print("\n汇总已保存：", path)
    print("所有预定义提示均纳入；输出不同的请求没有被删除。")


if __name__ == "__main__":
    main()
