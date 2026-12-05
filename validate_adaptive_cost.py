import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import speculative_decode as original
import speculative_decode_cached as implementation
from adaptive_policy import AdaptiveDraftController
from validate_adaptive_forced import check_trace
from validate_decoding import CASES


MAX_NEW_TOKENS = 32


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("calibration_report", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA GPU")

    raw = args.calibration_report.read_bytes()
    calibration = json.loads(raw.decode("utf-8-sig"))
    if not calibration.get("complete"):
        raise ValueError("校准报告未完成")
    cost = calibration["candidate_target_seconds_per_token"]
    if not math.isfinite(cost) or cost <= 0:
        raise ValueError("校准成本必须为有限正数")
    expected_environment = {
        "draft_model": original.DRAFT_ID,
        "target_model": original.TARGET_ID,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "float16",
        "batch_size": 1,
        "both_models_resident": True,
        "target_logits_to_keep": 1,
    }
    for key, value in expected_environment.items():
        if calibration.get(key) != value:
            raise ValueError(f"环境与校准不一致：{key}，请重新校准")
    print(f"读取校准成本：{cost * 1000:.3f} ms/token")
    print("首轮不参与成本估计；仍计入生成总耗时。")

    tokenizer = AutoTokenizer.from_pretrained(original.TARGET_ID, cache_dir=original.CACHE_DIR)
    draft_tokenizer = AutoTokenizer.from_pretrained(original.DRAFT_ID, cache_dir=original.CACHE_DIR)
    if tokenizer.get_vocab() != draft_tokenizer.get_vocab():
        raise ValueError("分词器 token 编号映射不一致")

    def load_model(model_id):
        return AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.float16, device_map="cuda",
            cache_dir=original.CACHE_DIR, use_kernels=False,
        ).eval()

    print("加载起草模型……")
    draft = load_model(original.DRAFT_ID)
    print("加载目标模型……")
    target = load_model(original.TARGET_ID)
    eos = target.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    eos_ids.discard(None)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_path = Path(f"results/adaptive_cost_validation_{stamp}.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Cost-driven switching correctness validation, not a speed benchmark",
        **expected_environment,
        "calibration_file": args.calibration_report.name,
        "calibration_sha256": hashlib.sha256(raw).hexdigest(),
        "calibration_created_at_utc": calibration["created_at_utc"],
        "calibration_cost_seconds_per_token": cost,
        "calibration_mode": "Previously collected external calibration; not rerun per request",
        "previous_diagnostic_calibration_session_seconds": calibration.get(
            "calibration_session_seconds_excluding_model_loading"
        ),
        "policy": {
            "draft_length": 1, "min_probe_rounds": 3,
            "window_size": 6, "min_speedup": 1.05,
            "skip_initial_rounds": 1,
        },
        "max_new_tokens": MAX_NEW_TOKENS,
        "complete": False, "cases": [],
    }

    def save():
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    save()
    for case in CASES:
        inputs = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "你是一个简洁、友好的助手。"},
                {"role": "user", "content": case["prompt"]},
            ],
            tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to("cuda")
        prompt_length = inputs["input_ids"].shape[1]
        reference = target.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False, num_beams=1, use_cache=True,
            repetition_penalty=1.0, no_repeat_ngram_size=0,
            temperature=None, top_p=None, top_k=None,
            eos_token_id=eos, pad_token_id=tokenizer.eos_token_id,
            bos_token_id=tokenizer.bos_token_id,
        ).cpu()
        # 每条请求都使用新的控制器和缓存。
        controller = AdaptiveDraftController(cost, **report["policy"])
        torch.cuda.synchronize()
        started = time.perf_counter()
        ids, trace = implementation.speculative_greedy_cached(
            draft, target, inputs["input_ids"], eos_ids,
            max_new_tokens=MAX_NEW_TOKENS, draft_length=1,
            verbose=False, profile=False, controller=controller,
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        actual = ids.cpu()
        state = controller.snapshot()
        spec_rounds = sum(r["mode"] == "speculative" for r in trace)
        target_steps = sum(r["mode"] == "target_only" for r in trace)
        record = {
            **case, "input_tokens": prompt_length,
            "output_tokens_including_eos": actual.shape[1] - prompt_length,
            "output_match": torch.equal(actual, reference),
            "reference_token_ids": reference[0, prompt_length:].tolist(),
            "actual_token_ids": actual[0, prompt_length:].tolist(),
            "speculative_rounds": spec_rounds,
            "target_only_steps": target_steps,
            "fallback_executed": target_steps > 0,
            "controller_final": state,
            "generation_seconds_including_prefill_and_policy": elapsed,
            "trace": trace,
            "passed": False,
        }
        report["cases"].append(record)
        try:
            if not record["output_match"]:
                raise AssertionError("完整 token 序列不一致")
            check_trace(trace, prompt_length, record["output_tokens_including_eos"], spec_rounds)
            if state["received_rounds"] != spec_rounds:
                raise AssertionError("控制器收到的轮数不一致")
            if state["observed_rounds"] != max(0, spec_rounds - 1):
                raise AssertionError("首轮观测没有正确排除")
            if trace and trace[0]["controller_after"]["observed_rounds"] != 0:
                raise AssertionError("首轮错误进入成本窗口")
            record["passed"] = True
        except AssertionError as error:
            record["error"] = str(error)
            save()
            raise
        save()
        print(
            f"{case['name']}: 一致=True | 推测轮数={spec_rounds} | "
            f"有效成本观测={state['observed_rounds']} | "
            f"目标独立步数={target_steps} | "
            f"决定回退={state['fallback']} | 实际执行回退={target_steps > 0}"
        )
    report["complete"] = True
    save()
    print(f"\n通过：{len(report['cases'])}/{len(CASES)}")
    print("这是正确性验证，未进行充分预热和重复测速，不用于宣称加速。")
    print("报告已保存:", output_path)


if __name__ == "__main__":
    main()
