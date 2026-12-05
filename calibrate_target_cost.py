import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

import speculative_decode as original
from speculative_decode_cached import forward_pending


MAX_NEW_TOKENS = 32
WARMUP_ROUNDS = 3
REPEATS = 5
CALIBRATION_CASES = [
    ("calibration_chinese", "请用一段话描述从选书、阅读到整理读书笔记的过程，至少一百字。"),
    ("calibration_english", "Write a paragraph of at least eighty words describing how to plan a small community garden."),
    ("calibration_code", "Write a Python function that counts the frequency of each word in a string. Include a docstring and an example call."),
]


@torch.inference_mode()
def measure_target(model, input_ids, eos_ids):
    """逐步同步的诊断成本，包含选 token 和拼接，不是纯 GPU 内核时间。"""
    device = input_ids.device
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    ids = input_ids.clone()
    cache = DynamicCache(config=model.config)
    decode_seconds = []
    prefill_seconds = None
    for step in range(MAX_NEW_TOKENS):
        if step == 0:
            step_started = started
        else:
            torch.cuda.synchronize(device)
            step_started = time.perf_counter()
        predictions, _ = forward_pending(model, ids, cache, last_logits_only=True)
        token = predictions[:, -1:]
        token_id = token.item()
        ids = torch.cat([ids, token], dim=1)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - step_started
        if step == 0:
            prefill_seconds = elapsed
        else:
            decode_seconds.append(elapsed)
        if token_id in eos_ids:
            break
    total = time.perf_counter() - started
    return ids, {
        "prefill_and_first_token_seconds": prefill_seconds,
        "decode_step_seconds": decode_seconds,
        "decode_steps": len(decode_seconds),
        "decode_seconds_per_token": (
            sum(decode_seconds) / len(decode_seconds) if decode_seconds else None
        ),
        "generation_wall_seconds": total,
        "output_tokens_including_eos": ids.shape[1] - input_ids.shape[1],
    }


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA GPU")
    tokenizer = AutoTokenizer.from_pretrained(original.TARGET_ID, cache_dir=original.CACHE_DIR)

    def load_model(model_id):
        return AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.float16, device_map="cuda",
            cache_dir=original.CACHE_DIR, use_kernels=False,
        ).eval()

    print("加载起草模型，仅保持显存驻留……")
    draft = load_model(original.DRAFT_ID)
    print("加载目标模型……")
    target = load_model(original.TARGET_ID)
    assert draft is not None  # 整个校准期间保持两个模型驻留。
    eos = target.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    eos_ids.discard(None)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_path = Path(f"results/target_cost_calibration_{stamp}.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Diagnostic calibration, not an end-to-end speed benchmark",
        "draft_model": original.DRAFT_ID,
        "target_model": original.TARGET_ID,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "float16", "batch_size": 1,
        "both_models_resident": True, "target_logits_to_keep": 1,
        "max_new_tokens": MAX_NEW_TOKENS,
        "warmup_rounds_per_case": WARMUP_ROUNDS,
        "measurement_rounds_per_case": REPEATS,
        "timing_scope": (
            "First step includes cache initialization and first token. "
            "Decode includes pending forward, argmax, token extraction, concatenation "
            "and ending CUDA synchronization. Every step is synchronized."
        ),
        "cases": [], "complete": False,
    }

    def save_report():
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    save_report()
    print("报告文件:", output_path)
    torch.cuda.synchronize()
    calibration_started = time.perf_counter()
    for name, prompt in CALIBRATION_CASES:
        print(f"\n校准提示：{name}")
        inputs = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "你是一个简洁、友好的助手。"},
                {"role": "user", "content": prompt},
            ],
            tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to("cuda")
        reference = target.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False, num_beams=1, use_cache=True,
            repetition_penalty=1.0, no_repeat_ngram_size=0,
            temperature=None, top_p=None, top_k=None,
            eos_token_id=eos, pad_token_id=tokenizer.eos_token_id,
            bos_token_id=tokenizer.bos_token_id,
        ).cpu()
        prompt_length = inputs["input_ids"].shape[1]
        record = {
            "name": name, "prompt": prompt, "input_tokens": prompt_length,
            "reference_token_ids": reference[0, prompt_length:].tolist(), "samples": [],
        }
        report["cases"].append(record)

        def check(ids):
            if not torch.equal(ids.cpu(), reference):
                record["failure_actual_token_ids"] = ids[0, prompt_length:].tolist()
                save_report()
                raise AssertionError("校准路径与 HF 贪心输出不一致，已保存报告")

        print("预热中……")
        for _ in range(WARMUP_ROUNDS):
            ids, sample = measure_target(target, inputs["input_ids"], eos_ids)
            check(ids)
            del ids, sample
        print("正式校准中……")
        for repeat in range(REPEATS):
            ids, sample = measure_target(target, inputs["input_ids"], eos_ids)
            check(ids)
            sample.update({"repeat": repeat + 1, "output_match": True})
            record["samples"].append(sample)
            del ids
        costs = [s["decode_seconds_per_token"] for s in record["samples"] if s["decode_seconds_per_token"] is not None]
        if not costs:
            save_report()
            raise RuntimeError("该提示没有后续解码步骤，不能估计解码成本")
        prefill = statistics.median(s["prefill_and_first_token_seconds"] for s in record["samples"])
        cost = statistics.median(costs)
        record["summary"] = {
            "prefill_and_first_token_median_seconds": prefill,
            "decode_cost_median_seconds_per_token": cost,
            "decode_cost_min_seconds_per_token": min(costs),
            "decode_cost_max_seconds_per_token": max(costs),
        }
        print(f"输入长度：{prompt_length} token")
        print(f"提示处理与首 token：{prefill * 1000:.2f} ms（中位数）")
        print(f"后续每 token 成本：{cost * 1000:.2f} ms（各次生成平均成本的中位数）")
        print(f"各轮平均成本范围：{min(costs) * 1000:.2f}～{max(costs) * 1000:.2f} ms/token")
        save_report()
    candidate = statistics.median(c["summary"]["decode_cost_median_seconds_per_token"] for c in report["cases"])
    torch.cuda.synchronize()
    report["calibration_session_seconds_excluding_model_loading"] = time.perf_counter() - calibration_started
    report["calibration_session_scope"] = (
        "Includes tokenization, HF references, warmups, measurements, checks, printing "
        "and intermediate report writes. Excludes model/tokenizer loading and final report write."
    )
    report["candidate_target_seconds_per_token"] = candidate
    report["candidate_aggregation"] = "Median of per-case median decode costs"
    report["complete"] = True
    save_report()
    print(f"\n候选目标模型成本：{candidate:.6f} 秒/token")
    print("所有预热与正式测量的输出检查通过。")
    print("该数值为当前校准条件下的估计，不代表所有输入长度。")
    print("报告已保存:", output_path)


if __name__ == "__main__":
    main()
