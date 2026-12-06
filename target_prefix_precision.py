import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from freeze_evaluation import ROOT, digest, verify_bundle


def reference_prefix(prompt_ids, output_ids, position):
    """To predict output token N, condition on prompt plus output tokens 1..N-1."""
    if type(position) is not int or not 1 <= position <= len(output_ids):
        raise ValueError("分歧位置必须落在参考输出内")
    if not prompt_ids:
        raise ValueError("提示不能为空")
    return list(prompt_ids) + list(output_ids[:position - 1])


def compare_identity(a, b):
    if a.get("dtype") != "fp16" or b.get("dtype") != "fp32":
        raise ValueError("必须分别提供 FP16 和 FP32 报告")
    if not a.get("complete") or not b.get("complete"):
        raise ValueError("存在未完成报告，请先检查失败原因")
    if a["comparison_identity"] != b["comparison_identity"]:
        raise ValueError("两份报告的前缀、模型、环境或诊断设置不同，不能直接比较")


def run(args):
    manifest, suite = verify_bundle()
    source = Path(args.report)
    if not source.is_absolute():
        source = ROOT / source
    previous = json.loads(source.read_text(encoding="utf-8"))
    if previous["manifest_sha256"] != manifest["manifest_sha256"]:
        raise ValueError("失败报告与当前冻结版本不一致")
    case = next(c for c in suite["cases"] if c["id"] == args.case)
    entry = next(c for c in previous["cases"] if c["id"] == args.case)
    failure = next(m for m in entry["methods"] if m["name"] == "spec_k1" and not m["output_match"])
    position = failure["first_difference_new_token_1based"]
    reference_id = entry["reference_token_ids"][position - 1]
    spec_id = failure["output_token_ids"][position - 1]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = ROOT / "results" / f"target_precision_{args.dtype}_{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "dtype": args.dtype, "case_id": args.case, "complete": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest["manifest_sha256"], "source_report": source.name,
        "position_1based": position, "reference_token": reference_id,
        "previous_spec_token": spec_id, "trials": [],
        "scope": "Only target model; teacher-forced identical reference prefix. Diagnostic, not speed benchmark or a new frozen evaluation.",
    }

    def save():
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    save()
    print("报告文件：", path)
    try:
        import numpy as np
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

        if not torch.cuda.is_available():
            raise RuntimeError("未检测到 CUDA")
        torch.set_float32_matmul_precision("highest")
        spec = manifest["models"]["target"]
        model_args = dict(pretrained_model_name_or_path=spec["repo_id"], revision=spec["revision"], cache_dir=str(ROOT / ".cache" / "huggingface"), local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(**model_args)
        inputs = tokenizer.apply_chat_template(
            [{"role": "system", "content": manifest["system_prompt"]}, {"role": "user", "content": case["prompt"]}],
            tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
        )
        prompt_ids = inputs["input_ids"][0].tolist()
        if len(prompt_ids) != entry["input_tokens"]:
            raise ValueError("提示 token 数与失败报告不一致")
        full_ids = reference_prefix(prompt_ids, entry["reference_token_ids"], position)
        prefix = torch.tensor([full_ids], dtype=torch.long, device="cuda")
        dtype = torch.float16 if args.dtype == "fp16" else torch.float32
        print(f"只加载目标模型：{args.dtype}，FP32 matmul precision=highest")
        model = AutoModelForCausalLM.from_pretrained(
            **model_args, dtype=dtype, device_map="cuda", use_kernels=False,
            attn_implementation="sdpa",
        ).eval()
        parameter_types = sorted({str(param.dtype) for param in model.parameters() if param.is_floating_point()})
        if parameter_types != [str(dtype)]:
            raise ValueError("模型参数精度与请求不一致：" + str(parameter_types))
        if any(param.device.type != "cuda" for param in model.parameters()):
            raise ValueError("检测到 CPU/offload 参数，本实验要求目标模型完整驻留 GPU")
        report["parameter_dtypes"] = parameter_types
        report["comparison_identity"] = {
            "manifest_sha256": manifest["manifest_sha256"], "model": spec,
            "prefix_token_ids": full_ids, "prefix_sha256": digest(full_ids),
            "prompt_tokens": len(prompt_ids), "position_1based": position,
            "reference_token": reference_id, "previous_spec_token": spec_id,
            "environment": manifest["environment"], "gpu": torch.cuda.get_device_name(0),
            "cuda_runtime": torch.version.cuda, "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "attention_implementation": getattr(model.config, "_attn_implementation", None),
            "sdpa_backend_policy": "automatic dispatch; concrete kernels may differ by dtype or input shape",
            "logits_to_keep": 1, "repeats": 2,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        save()

        def forward(full, cache):
            pending = full[:, cache.get_seq_length():]
            if pending.shape[1] < 1:
                raise ValueError("待计算输入为空")
            output = model(input_ids=pending, attention_mask=torch.ones_like(full), cache=cache, use_cache=True, logits_to_keep=1)
            if cache.get_seq_length() != full.shape[1]:
                raise AssertionError("缓存长度不正确")
            # Conversion happens AFTER model computation, only for comparison/storage.
            return output.logits[0, -1].detach().float().cpu().numpy().copy()

        def evaluate(mode):
            cache = DynamicCache(config=model.config)
            if mode == "full":
                vector = forward(prefix, cache)
                calls = 1
            else:
                vector = forward(prefix[:, :len(prompt_ids)], cache)
                calls = 1
                for length in range(len(prompt_ids) + 1, len(full_ids) + 1):
                    vector = forward(prefix[:, :length], cache)
                    calls += 1
            if not np.isfinite(vector).all():
                raise ValueError("logits 包含非有限数")
            return vector, calls, cache.get_seq_length()

        def describe(vector):
            ids = np.argsort(-vector, kind="stable")[:5]
            return {
                "argmax_token": int(vector.argmax()),
                "argmax_text": tokenizer.decode([int(vector.argmax())]),
                "top1_top2_margin": float(vector[ids[0]] - vector[ids[1]]),
                "reference_score": float(vector[reference_id]), "spec_score": float(vector[spec_id]),
                "reference_minus_spec": float(vector[reference_id] - vector[spec_id]),
                "top5": [{"id": int(i), "text": tokenizer.decode([int(i)]), "logit": float(vector[i])} for i in ids],
            }

        vectors = {}
        print(f"提示={len(prompt_ids)} token；固定参考输出前缀={position - 1} token；预测第 {position} 个 token")
        with torch.inference_mode():
            for repeat in range(2):
                for mode in (["sequential", "full"] if repeat == 0 else ["full", "sequential"]):
                    values, calls, cache_length = evaluate(mode)
                    vectors[f"{mode}_{repeat + 1}"] = values
                    detail = describe(values)
                    report["trials"].append({"repeat": repeat + 1, "mode": mode, "forward_calls": calls, "cache_length": cache_length, **detail})
                    print(f"{args.dtype} 第{repeat + 1}次 {mode:10s}: token={detail['argmax_token']} {detail['argmax_text']!r} | top1-top2={detail['top1_top2_margin']:.8f} | 参考减推测={detail['reference_minus_spec']:.8f}")
                    save()
        report["within_dtype"] = []
        for repeat in (1, 2):
            a, b = vectors[f"sequential_{repeat}"], vectors[f"full_{repeat}"]
            row = {"repeat": repeat, "same_argmax": bool(a.argmax() == b.argmax()), "max_abs_logit_difference": float(np.max(np.abs(a - b))), "mean_abs_logit_difference": float(np.mean(np.abs(a - b)))}
            report["within_dtype"].append(row)
            print(f"第{repeat}次逐步/整段：argmax一致={row['same_argmax']} | logits最大绝对差={row['max_abs_logit_difference']:.8f}")
        report["repeatability"] = {
            mode: {"exact_logits_equal": bool(np.array_equal(vectors[f"{mode}_1"], vectors[f"{mode}_2"])), "max_abs_difference": float(np.max(np.abs(vectors[f"{mode}_1"] - vectors[f"{mode}_2"])))}
            for mode in ("sequential", "full")
        }
        vector_path = path.with_suffix(".npz")
        np.savez_compressed(vector_path, **vectors)
        report["vectors_file"] = vector_path.name
        report["vectors_sha256"] = hashlib.sha256(vector_path.read_bytes()).hexdigest()
        report["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 1024**3
        verify_bundle()
        report["complete"] = True
        save()
        print("重复检查：", report["repeatability"])
        print("诊断完成：", path)
    except Exception as error:
        report["failure"] = {"type": type(error).__name__, "message": str(error)}
        save()
        raise


def compare(args):
    import numpy as np
    verify_bundle()
    paths = []
    reports = []
    vectors = []
    for dtype, supplied in [("fp16", args.fp16_report), ("fp32", args.fp32_report)]:
        if supplied:
            path = Path(supplied)
            if not path.is_absolute():
                path = ROOT / path
        else:
            candidates = sorted((ROOT / "results").glob(f"target_precision_{dtype}_*.json"))
            if not candidates:
                raise FileNotFoundError("缺少 " + dtype + " 报告")
            path = candidates[-1]
        paths.append(path)
        reports.append(json.loads(path.read_text(encoding="utf-8")))
    compare_identity(*reports)
    for path, report in zip(paths, reports):
        vector_path = path.with_name(report["vectors_file"])
        if hashlib.sha256(vector_path.read_bytes()).hexdigest() != report["vectors_sha256"]:
            raise ValueError("logits 文件校验失败")
        with np.load(vector_path, allow_pickle=False) as data:
            vectors.append({key: data[key].copy() for key in data.files})
    summary = {"reports": [path.name for path in paths], "identity": reports[0]["comparison_identity"], "cross_dtype": []}
    print("比较报告：", summary["reports"])
    for mode in ("sequential", "full"):
        for repeat in (1, 2):
            a, b = vectors[0][f"{mode}_{repeat}"], vectors[1][f"{mode}_{repeat}"]
            row = {"mode": mode, "repeat": repeat, "fp16_argmax": int(a.argmax()), "fp32_argmax": int(b.argmax()), "max_abs_difference": float(np.max(np.abs(a - b)))}
            summary["cross_dtype"].append(row)
            print(f"{mode} 第{repeat}次：FP16 token={row['fp16_argmax']} | FP32 token={row['fp32_argmax']} | 跨精度最大绝对差={row['max_abs_difference']:.8f}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = ROOT / "results" / f"target_precision_comparison_{stamp}.json"
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("汇总已保存：", output)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--dtype", choices=["fp16", "fp32"], required=True)
    run_parser.add_argument("--report", required=True)
    run_parser.add_argument("--case", default="eval_03")
    compare_parser = sub.add_parser("compare")
    compare_parser.add_argument("--fp16-report")
    compare_parser.add_argument("--fp32-report")
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
