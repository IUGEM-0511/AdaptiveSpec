import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import online_adaptive as online
import speculative_decode as original
import speculative_decode_cached as cached
from validate_decoding import CASES


MAX_NEW_TOKENS = 32
CALIBRATION_DECODE_STEPS = 3
DRAFT_LENGTH = 1


def check_trace(info, prompt_length, actual):
    tokens = actual[0, prompt_length:].tolist()
    count = info["calibration_generated_tokens"]
    assert tokens[:count] == info["calibration_token_ids"]
    assert count == len(info["calibration_steps"])
    assert info["handoff_confirmed_length"] == prompt_length + count
    assert info["handoff_target_cache_length"] == prompt_length + count - 1
    for index, step in enumerate(info["calibration_steps"]):
        assert step["confirmed_length"] == prompt_length + index + 1
        assert step["cache_after"] == step["confirmed_length"] - 1
        assert step["token_id"] == tokens[index]
    confirmed = prompt_length + count
    emitted = list(info["calibration_token_ids"])
    target_steps = 0
    spec_rounds = 0
    fallback = False
    for record in info["continuation_trace"]:
        assert record["prefix_length"] == confirmed
        assert record["target_cache_start"] == confirmed - 1
        assert record["emitted"] == len(record["emitted_token_ids"])
        confirmed += record["emitted"]
        emitted.extend(record["emitted_token_ids"])
        assert record["confirmed_length"] == confirmed
        assert record["target_cache_end"] == confirmed - 1
        if record["mode"] == "target_only":
            fallback = True
            target_steps += 1
            assert record["draft_cache_start"] == record["draft_cache_end"]
        else:
            assert record["mode"] == "speculative" and not fallback
            spec_rounds += 1
    assert emitted == tokens
    assert len(tokens) <= MAX_NEW_TOKENS
    assert confirmed == actual.shape[1]
    if info["continuation_started"]:
        assert info["final_target_cache_length"] == confirmed - 1
        assert info["controller_final"]["received_rounds"] == spec_rounds
    return spec_rounds, target_steps


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA GPU")
    tokenizer = AutoTokenizer.from_pretrained(original.TARGET_ID, cache_dir=original.CACHE_DIR)
    draft_tokenizer = AutoTokenizer.from_pretrained(original.DRAFT_ID, cache_dir=original.CACHE_DIR)
    if tokenizer.get_vocab() != draft_tokenizer.get_vocab():
        raise ValueError("两个分词器的 token 编号映射不同")

    def load(model_id):
        return AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.float16, device_map="cuda",
            cache_dir=original.CACHE_DIR, use_kernels=False,
        ).eval()

    print("加载起草模型……")
    draft = load(original.DRAFT_ID)
    print("加载目标模型……")
    target = load(original.TARGET_ID)
    eos = target.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    eos_ids.discard(None)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = Path(f"results/online_adaptive_validation_{stamp}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Correctness validation, not a performance benchmark",
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "dtype": "float16",
        "draft_model": original.DRAFT_ID, "target_model": original.TARGET_ID,
        "max_new_tokens": MAX_NEW_TOKENS, "draft_length": DRAFT_LENGTH,
        "calibration_decode_steps": CALIBRATION_DECODE_STEPS,
        "source_sha256": {
            Path(module.__file__).name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in (online, cached)
        },
        "complete": False, "cases": [],
    }

    def save():
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    save()
    print("报告文件:", path)
    for case in CASES:
        inputs = tokenizer.apply_chat_template(
            [{"role": "system", "content": "你是一个简洁、友好的助手。"},
             {"role": "user", "content": case["prompt"]}],
            tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt",
        ).to("cuda")
        prompt_length = inputs["input_ids"].shape[1]
        reference = target.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
            num_beams=1, use_cache=True, repetition_penalty=1.0,
            no_repeat_ngram_size=0, temperature=None, top_p=None, top_k=None,
            eos_token_id=eos, pad_token_id=tokenizer.eos_token_id,
            bos_token_id=tokenizer.bos_token_id,
        ).cpu()
        actual, info = online.online_adaptive_greedy(
            draft, target, inputs["input_ids"], eos_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            calibration_decode_steps=CALIBRATION_DECODE_STEPS,
            draft_length=DRAFT_LENGTH, verbose=False,
        )
        actual = actual.cpu()
        record = {
            "name": case["name"], "prompt": case["prompt"],
            "input_tokens": prompt_length,
            "output_match": torch.equal(actual, reference),
            "reference_token_ids": reference[0, prompt_length:].tolist(),
            "actual_token_ids": actual[0, prompt_length:].tolist(),
            "diagnostics": info, "passed": False,
        }
        report["cases"].append(record)
        try:
            assert record["output_match"], "与目标模型完整输出不一致"
            spec_rounds, target_steps = check_trace(info, prompt_length, actual)
            record.update(speculative_rounds=spec_rounds, target_only_steps=target_steps, passed=True)
        except AssertionError as error:
            record["error"] = str(error)
            save()
            raise
        save()
        cost = info["calibration_decode_seconds_per_token"]
        cost_text = "未获得解码样本" if cost is None else f"{cost * 1000:.2f} ms/token"
        print(
            f"{case['name']}: 一致=True | 校准输出={info['calibration_generated_tokens']} token"
            f" | 估计成本={cost_text} | 推测={spec_rounds}轮 | 后续目标独立={target_steps}步"
        )
    report["complete"] = True
    report["passed_cases"] = sum(record["passed"] for record in report["cases"])
    save()
    print(f"\n通过：{report['passed_cases']}/{len(CASES)}")
    print("这是正确性验证；成本样本少，回退轮数可能随运行变化。")
    print("报告已保存:", path)


if __name__ == "__main__":
    main()
