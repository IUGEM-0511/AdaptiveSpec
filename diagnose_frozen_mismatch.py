import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from freeze_evaluation import ROOT, verify_bundle


def locate_emitting_round(trace, prompt_length, position):
    """Locate an actually emitted output, never a discarded verification position."""
    if type(position) is not int or position < 1:
        raise ValueError("输出位置必须为正整数")
    confirmed = prompt_length
    selected = None
    for index, record in enumerate(trace, 1):
        if record["prefix_length"] != confirmed:
            raise ValueError("轨迹前缀长度不连续")
        emitted = record["emitted"]
        if emitted != len(record["emitted_token_ids"]) or emitted < 1:
            raise ValueError("轨迹输出计数无效")
        before = confirmed - prompt_length
        confirmed += emitted
        if record["confirmed_length"] != confirmed:
            raise ValueError("轨迹确认长度无效")
        if before < position <= confirmed - prompt_length:
            selected = index
    if selected is None:
        raise ValueError("轨迹未输出指定位置")
    return selected


def first_difference(left, right):
    for index, (a, b) in enumerate(zip(left, right), 1):
        if a != b:
            return index
    return None if len(left) == len(right) else min(len(left), len(right)) + 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True)
    parser.add_argument("--case", default="eval_03")
    args = parser.parse_args()
    manifest, suite = verify_bundle()
    source_path = Path(args.report)
    if not source_path.is_absolute():
        source_path = ROOT / source_path
    previous = json.loads(source_path.read_text(encoding="utf-8"))
    if previous["manifest_sha256"] != manifest["manifest_sha256"]:
        raise ValueError("失败报告来自不同冻结版本")
    entry = next(c for c in previous["cases"] if c["id"] == args.case)
    failure = next(m for m in entry["methods"] if m["name"] == "spec_k1" and not m["output_match"])
    position = failure["first_difference_new_token_1based"]
    capture_round = locate_emitting_round(failure["diagnostics"]["trace"], entry["input_tokens"], position)
    case = next(c for c in suite["cases"] if c["id"] == args.case)
    expected_ids = entry["reference_token_ids"]
    expected_token = expected_ids[position - 1]
    previous_token = failure["output_token_ids"][position - 1]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import speculative_decode_cached as cached

    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA")
    cache_dir = str(ROOT / ".cache" / "huggingface")

    def config(role):
        model = manifest["models"][role]
        return dict(pretrained_model_name_or_path=model["repo_id"], revision=model["revision"], cache_dir=cache_dir, local_files_only=True)

    tokenizer = AutoTokenizer.from_pretrained(**config("target"))
    print("加载冻结模型，保留原 FP16 和注意力配置……")
    draft = AutoModelForCausalLM.from_pretrained(**config("draft"), dtype=torch.float16, device_map="cuda", use_kernels=False).eval()
    target = AutoModelForCausalLM.from_pretrained(**config("target"), dtype=torch.float16, device_map="cuda", use_kernels=False).eval()
    inputs = tokenizer.apply_chat_template(
        [{"role": "system", "content": manifest["system_prompt"]}, {"role": "user", "content": case["prompt"]}],
        tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
    ).to("cuda")
    prompt = inputs["input_ids"]
    if prompt.shape[1] != entry["input_tokens"]:
        raise ValueError("提示 token 数与失败报告不一致")
    known = torch.tensor([expected_ids[:position - 1]], device="cuda", dtype=torch.long)
    confirmed = torch.cat([prompt, known], dim=1)
    logit_global_position = confirmed.shape[1] - 1
    eos = target.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos]) - {None}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = ROOT / "results" / f"frozen_mismatch_diagnostic_{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "diagnostic_revision": 2,
        "planned_capture_round": capture_round,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest["manifest_sha256"],
        "source_report": source_path.name, "case_id": case["id"],
        "difference_new_token_1based": position,
        "reference_token": expected_token, "previous_spec_token": previous_token,
        "attention_implementation": getattr(target.config, "_attn_implementation", None),
        "note": "Diagnostic only. Changes no frozen strategy and makes no automatic numerical-error conclusion.",
        "comparisons": {}, "complete": False,
    }

    def save():
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    capture = {}
    original_forward = cached.forward_pending
    target_call_count = 0

    def intercept(model, full_ids, cache, last_logits_only=False):
        nonlocal target_call_count
        if model is target:
            target_call_count += 1
        start = cache.get_seq_length()
        relevant = model is target and target_call_count == capture_round
        if relevant and not start <= logit_global_position < full_ids.shape[1]:
            raise RuntimeError("指定轮次不再覆盖原分歧位置，重放路径可能变化")
        if not relevant:
            return original_forward(model, full_ids, cache, last_logits_only)
        capture["cache_before"] = copy.deepcopy(cache)
        capture["full_ids"] = full_ids.clone()
        capture["start"] = start
        capture["target_call"] = target_call_count
        capture["prefix_match"] = torch.equal(full_ids[:, :confirmed.shape[1]], confirmed)

        def hook(module, arguments, output):
            slot = logit_global_position - start
            capture["actual_block_logits"] = output.logits[0, slot].detach().float().cpu().clone()

        handle = target.register_forward_hook(hook)
        try:
            return original_forward(model, full_ids, cache, last_logits_only)
        finally:
            handle.remove()

    def predict(full_ids, cache, keep):
        start = cache.get_seq_length()
        pending = full_ids[:, start:]
        if pending.shape[1] == 0:
            raise ValueError("诊断没有新输入")
        output = target(input_ids=pending, attention_mask=torch.ones_like(full_ids), cache=cache, use_cache=True, logits_to_keep=keep)
        return output.logits[0, -1].detach().float().cpu().clone()

    def describe(values):
        scores, indices = torch.topk(values, 5)
        winner = int(values.argmax().item())
        return {
            "argmax_token": winner, "argmax_text": tokenizer.decode([winner]),
            "top1_top2_margin": float(scores[0] - scores[1]),
            "reference_token_score": float(values[expected_token]),
            "previous_spec_token_score": float(values[previous_token]),
            "reference_minus_previous_spec": float(values[expected_token] - values[previous_token]),
            "top5": [{"id": int(i), "text": tokenizer.decode([int(i)]), "logit": float(v)} for i, v in zip(indices, scores)],
        }

    save()
    print("报告文件：", path)
    try:
        with torch.inference_mode():
            print(f"重放原 spec_k1，捕获实际输出第 {position} 个 token 的第 {capture_round} 轮……")
            with patch.object(cached, "forward_pending", side_effect=intercept):
                replay, trace = cached.speculative_greedy_cached(
                    draft, target, prompt, eos_ids, max_new_tokens=case["max_new_tokens"],
                    draft_length=1, verbose=False, profile=False, draft_logits_to_keep=1,
                )
            replay_tokens = replay[0, prompt.shape[1]:].tolist()
            report["replay_token_ids"] = replay_tokens
            report["reproduced_entire_previous_spec_output"] = replay_tokens == failure["output_token_ids"]
            report["replay_matches_reference"] = replay_tokens == expected_ids
            report["actual_first_difference"] = first_difference(expected_ids, replay_tokens)
            replay_round = locate_emitting_round(trace, prompt.shape[1], position)
            report["actual_emitting_round"] = replay_round
            if report["actual_first_difference"] != position or replay_round != capture_round:
                raise RuntimeError("本次重放的首次分歧或实际输出轮次发生变化；已保存报告，不继续作同路径比较")
            if not capture:
                raise RuntimeError("重放没有到达原分歧位置")
            report["capture"] = {
                "target_call": capture["target_call"],
                "cache_before_length": capture["start"],
                "block_input_tokens": capture["full_ids"].shape[1] - capture["start"],
                "prefix_matches_reference": capture["prefix_match"],
            }
            if not capture["prefix_match"]:
                raise RuntimeError("实际输出轮次的条件前缀与参考不一致；已保存报告，需进一步检查捕获逻辑")
            actual_selected = int(capture["actual_block_logits"].argmax().item())
            report["captured_argmax_matches_emitted"] = actual_selected == replay_tokens[position - 1]
            if not report["captured_argmax_matches_emitted"]:
                raise RuntimeError("捕获的 logits 与实际输出 token 不一致；拒绝使用错误诊断位置")
            print(f"捕获轮次={capture['target_call']} | 缓存长度={capture['start']} | 前缀一致=True | logits 与实际输出一致=True")
            vectors = {"A_actual_spec_block": capture["actual_block_logits"]}
            vectors["B_same_cache_prefix_all_logits"] = predict(confirmed, copy.deepcopy(capture["cache_before"]), 0)
            vectors["C_same_cache_prefix_last_logits"] = predict(confirmed, copy.deepcopy(capture["cache_before"]), 1)
            fresh = cached.DynamicCache(config=target.config)
            sequential = predict(prompt, fresh, 1)
            for count in range(1, position):
                sequential = predict(confirmed[:, :prompt.shape[1] + count], fresh, 1)
            vectors["D_fresh_sequential_reference_prefix"] = sequential
            vectors["E_fresh_full_reference_prefix"] = predict(confirmed, cached.DynamicCache(config=target.config), 1)
            for name, vector in vectors.items():
                description = describe(vector)
                description["max_abs_diff_vs_A"] = float((vector - vectors["A_actual_spec_block"]).abs().max())
                report["comparisons"][name] = description
                print(f"{name}: token={description['argmax_token']} {description['argmax_text']!r} | 前两名差={description['top1_top2_margin']:.6f} | 两个分歧候选分数差={description['reference_minus_previous_spec']:.6f}")
            report["replay_round_count"] = len(trace)
        verify_bundle()
        report["complete"] = True
        save()
    except Exception as error:
        report["failure"] = {"type": type(error).__name__, "message": str(error)}
        save()
        raise
    print("是否完整重现旧推测输出：", report["reproduced_entire_previous_spec_output"])
    print("诊断完成，冻结文件保持不变。")
    print("报告已保存：", path)


if __name__ == "__main__":
    main()
