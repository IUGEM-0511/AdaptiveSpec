import argparse
import ast
import hashlib
import importlib.metadata
import itertools
import json
import platform
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "evaluation" / "frozen_v1"
SOURCES = [
    "adaptive_policy.py", "speculative_decode.py", "speculative_decode_cached.py",
    "online_adaptive.py", "delayed_adaptive.py", "freeze_evaluation.py",
    "validate_frozen_evaluation.py", "requirements.txt",
]
PACKAGES = ["torch", "transformers", "tokenizers", "huggingface_hub", "accelerate", "safetensors", "numpy"]


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def text_hash(path):
    # Normalize BOM and line endings so Git autocrlf alone cannot invalidate a freeze.
    text = Path(path).read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def environment():
    return {"python": platform.python_version(), "packages": {p: importlib.metadata.version(p) for p in PACKAGES}}


def validate_suite(suite, development_prompts=()):
    if suite.get("schema_version") != 1 or suite.get("suite_id") != "independent_v1":
        raise ValueError("评估集版本无效")
    cases = suite.get("cases", [])
    if len(cases) != 24:
        raise ValueError("应包含 24 条提示")
    ids, prompts, cells = set(), set(), set()
    normalize = lambda text: " ".join(text.split()).casefold()
    development = {normalize(p) for p in development_prompts}
    for case in cases:
        if not isinstance(case.get("id"), str) or not case["id"] or case["id"] in ids:
            raise ValueError("提示 ID 为空或重复")
        prompt = case.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("提示不能为空")
        normalized = normalize(prompt)
        if normalized in prompts or normalized in development:
            raise ValueError("提示重复或与开发提示完全重复")
        intent = case.get("response_intent")
        if case.get("max_new_tokens") != {"short": 32, "medium": 64, "long": 128}.get(intent):
            raise ValueError("输出上限与回答意图不一致")
        cell = (case.get("task"), intent, case.get("language"))
        if cell in cells:
            raise ValueError("分层单元重复")
        cells.add(cell)
        ids.add(case["id"])
        prompts.add(normalized)
    expected = set(itertools.product(
        ["explain", "code", "reasoning", "extract"], ["short", "medium", "long"], ["zh", "en"]
    ))
    if cells != expected:
        raise ValueError("任务、长度意图或语言分层不完整")


def development_prompts():
    tree = ast.parse((ROOT / "validate_decoding.py").read_text(encoding="utf-8-sig"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CASES" for t in node.targets):
            return [item["prompt"] for item in ast.literal_eval(node.value)]
    raise ValueError("无法读取原开发提示")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def locked_model(repo):
    from huggingface_hub import snapshot_download
    path = Path(snapshot_download(repo_id=repo, cache_dir=str(ROOT / ".cache" / "huggingface"), local_files_only=True))
    revision = path.name
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("无法从本地缓存确定模型提交版本：" + repo)
    if not (path / "config.json").is_file() or not list(path.glob("*.safetensors")):
        raise ValueError("本地模型缓存缺少配置或权重：" + repo)
    return {"repo_id": repo, "revision": revision}


def create_bundle():
    if BUNDLE.exists():
        raise FileExistsError("冻结目录已存在，不会覆盖。请使用 --check。")
    if git("diff", "--name-only") or git("diff", "--cached", "--name-only"):
        raise RuntimeError("已有已跟踪文件尚未提交；先检查并提交现有改动，再冻结。新评估文件可以暂未跟踪。")
    suite = json.loads((ROOT / "eval_suite_v1.json").read_text(encoding="utf-8-sig"))
    validate_suite(suite, development_prompts())
    hashes = {name: text_hash(ROOT / name) for name in SOURCES}
    manifest = {
        "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_git_commit": git("rev-parse", "HEAD"),
        "source_hash_format": "SHA256 of UTF-8 text without BOM, LF normalized",
        "source_sha256": hashes, "suite_sha256": digest(suite),
        "environment": environment(),
        "models": {"draft": locked_model("Qwen/Qwen2.5-0.5B-Instruct"), "target": locked_model("Qwen/Qwen2.5-1.5B-Instruct")},
        "system_prompt": "你是一个简洁、友好的助手。",
        "methods": ["hf_target", "manual_target", "spec_k1", "online4", "delay4_gate", "delay8_gate", "delay12_gate"],
        "policy": {"calibration_decode_steps": 3, "draft_length": 1, "min_probe_rounds": 3, "window_size": 6, "min_speedup": 1.05},
        "delayed_thresholds": {"delay4_gate": 4, "delay8_gate": 8, "delay12_gate": 12},
        "min_remaining_tokens": 8,
        "generation": {"batch_size": 1, "dtype": "float16", "do_sample": False, "num_beams": 1, "use_cache": True, "repetition_penalty": 1.0, "no_repeat_ngram_size": 0},
        "protocol": {
            "stage_now": "Correctness only; no speed conclusions from validation",
            "primary_comparison": "online4 versus manual_target; HF is a second baseline",
            "secondary_comparisons": "Fixed k=1 and all three delayed variants; report all, do not select best per prompt",
            "future_timing": {"warmup_rounds_per_method_case": 1, "measurement_rounds_per_method_case": 7, "independent_runs": 3, "order": "Rotate all seven methods; fresh caches and controller for every request"},
            "aggregation": "Equal weight per prompt; show task and response-intent strata and actual output lengths; include every predefined case and every run",
            "limits": "Authored evaluation set, not a public benchmark. Intent is not observed length. EOS and cap hits must be reported. Equality is not answer-quality evaluation.",
            "change_rule": "Do not tune on evaluation results. Preserve failures. Bug fixes require a new version and disclosure; reused prompts are no longer unseen.",
        },
    }
    manifest["manifest_sha256"] = digest(manifest)
    BUNDLE.mkdir(parents=True)
    (BUNDLE / "source").mkdir()
    for name in SOURCES:
        (BUNDLE / "source" / name).write_bytes((ROOT / name).read_bytes())
    (BUNDLE / "dataset.json").write_text(json.dumps(suite, ensure_ascii=False, indent=2), encoding="utf-8")
    (BUNDLE / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已创建冻结包：", BUNDLE)
    print("冻结 ID：", manifest["manifest_sha256"])
    print("提示：24 条；方法：7 种；参数及模型版本已记录。")


def verify_bundle(root=ROOT, bundle=BUNDLE, check_environment=True):
    root, bundle = Path(root), Path(bundle)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    recorded = manifest["manifest_sha256"]
    if digest({k: v for k, v in manifest.items() if k != "manifest_sha256"}) != recorded:
        raise ValueError("冻结清单内容发生变化")
    suite = json.loads((bundle / "dataset.json").read_text(encoding="utf-8"))
    validate_suite(suite)
    if digest(suite) != manifest["suite_sha256"]:
        raise ValueError("冻结数据集内容发生变化")
    for name, expected in manifest["source_sha256"].items():
        if text_hash(root / name) != expected or text_hash(bundle / "source" / name) != expected:
            raise ValueError("冻结源代码发生变化：" + name)
    if check_environment and environment() != manifest["environment"]:
        raise ValueError("Python 或核心依赖版本与冻结记录不一致")
    return manifest, suite


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not args.check:
        create_bundle()
    manifest, suite = verify_bundle()
    print(f"冻结校验通过：{len(suite['cases'])} 条提示，{len(manifest['methods'])} 种方法。")


if __name__ == "__main__":
    main()
