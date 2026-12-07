"""Run one remaining precision pair serially, comparing explicit new reports."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


PAIRS = {
    ("eval_03", "spec_k1"),
    ("eval_03", "online4"),
    ("eval_03", "delay4_gate"),
    ("eval_03", "delay8_gate"),
    ("eval_03", "delay12_gate"),
    ("eval_06", "delay4_gate"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--report", default="results/frozen_consistency_audit_20261206T125253_870246Z.json")
    args = parser.parse_args()
    if (args.case, args.method) not in PAIRS:
        parser.error("此运行工具仅用于本次剩余六组；其他组请直接使用精度脚本")
    root = Path(__file__).resolve().parent
    script = root / "adaptive_trace_precision.py"
    source = Path(args.report)
    if not source.is_absolute():
        source = root / source
    if not source.is_file() or not script.is_file():
        raise FileNotFoundError("缺少源审计报告或 adaptive_trace_precision.py")
    results = root / "results"
    reports = {}
    # Separate foreground processes release model memory between precisions.
    for dtype in ("fp16", "fp32"):
        pattern = f"adaptive_precision_{args.case}_{args.method}_{dtype}_*.json"
        before = set(results.glob(pattern))
        print(f"\n开始 {args.case}/{args.method}，精度={dtype}", flush=True)
        subprocess.run([sys.executable, str(script), "--dtype", dtype, "--report", str(source),
            "--case", args.case, "--method", args.method], cwd=root, check=True)
        created = set(results.glob(pattern)) - before
        if len(created) != 1:
            raise RuntimeError("无法唯一确定本次新报告；请勿并行运行同组实验")
        path = created.pop()
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if data.get("complete") is not True or data.get("dtype") != dtype or data.get("case_id") != args.case or data.get("method") != args.method:
            raise RuntimeError(f"本次报告未完成或身份不匹配：{path}")
        reports[dtype] = path
    print("\n两种精度已结束，显式配对本次新报告……", flush=True)
    subprocess.run([sys.executable, str(script), "compare", "--case", args.case, "--method", args.method,
        "--fp16", str(reports["fp16"]), "--fp32", str(reports["fp32"])], cwd=root, check=True)
    print(f"\n本组完成：{args.case}/{args.method}", flush=True)


if __name__ == "__main__":
    main()
