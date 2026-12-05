import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import speculative_decode as original
import speculative_decode_cached as implementation
from validate_decoding import CASES


MAX_NEW_TOKENS = 32
DRAFT_LENGTHS = [1, 2, 4]
SWITCH_AFTER_ROUNDS = [0, 1, 3]


class ForcedSwitchController:
    """仅用于正确性验证，不根据耗时作决策。每次生成创建新实例。"""

    def __init__(self, draft_length, switch_after):
        self.draft_length = draft_length
        self.switch_after = switch_after
        self.observed_rounds = 0

    def choose_draft_length(self):
        if self.observed_rounds >= self.switch_after:
            return 0
        return self.draft_length

    def observe(self, round_seconds, emitted_tokens):
        self.observed_rounds += 1

    def snapshot(self):
        return {
            "kind": "forced_switch_for_validation",
            "observed_rounds": self.observed_rounds,
            "switch_after": self.switch_after,
            "selected_draft_length": self.choose_draft_length(),
        }


def check_trace(trace, prompt_length, output_tokens, switch_after):
    """检查日志中的长度守恒、目标缓存长度及回退后的缓存状态。"""
    confirmed = prompt_length
    speculative_rounds = 0
    target_only_steps = 0
    fallback_started = False
    frozen_draft_length = None

    for record in trace:
        if record["prefix_length"] != confirmed:
            raise AssertionError("轮次输入长度不连续")
        if record["emitted"] != len(record["emitted_token_ids"]):
            raise AssertionError("输出计数与 token 列表不一致")
        confirmed += record["emitted"]
        if record["confirmed_length"] != confirmed:
            raise AssertionError("已确认长度不正确")
        if record["target_cache_end"] != confirmed - 1:
            raise AssertionError("目标模型缓存长度不正确")

        if record["mode"] == "speculative":
            if fallback_started:
                raise AssertionError("回退后重新进入了起草路径")
            speculative_rounds += 1
            if speculative_rounds > switch_after:
                raise AssertionError("超过指定轮数后仍在起草")
        elif record["mode"] == "target_only":
            if speculative_rounds != switch_after:
                raise AssertionError("没有在指定轮数回退")
            if not fallback_started:
                frozen_draft_length = record["draft_cache_start"]
            fallback_started = True
            target_only_steps += 1
            if record["drafted"] != 0 or record["emitted"] != 1:
                raise AssertionError("目标模型独立步骤的计数不正确")
            if not (
                record["draft_cache_start"]
                == record["draft_cache_end"]
                == frozen_draft_length
            ):
                raise AssertionError("回退后小模型缓存仍发生变化")
        else:
            raise AssertionError("未知的生成模式")

    if confirmed - prompt_length != output_tokens:
        raise AssertionError("总输出 token 数与逐轮记录不一致")
    return speculative_rounds, target_only_steps


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA GPU")

    tokenizer = AutoTokenizer.from_pretrained(
        original.TARGET_ID, cache_dir=original.CACHE_DIR
    )
    draft_tokenizer = AutoTokenizer.from_pretrained(
        original.DRAFT_ID, cache_dir=original.CACHE_DIR
    )
    if tokenizer.get_vocab() != draft_tokenizer.get_vocab():
        raise ValueError("两个分词器的 token 编号映射不同")

    def load_model(model_id):
        return AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.float16,
            device_map="cuda",
            cache_dir=original.CACHE_DIR,
            use_kernels=False,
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
    output_path = Path(f"results/adaptive_forced_validation_{stamp}.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Correctness only; forced switches, not cost-based decisions",
        "draft_model": original.DRAFT_ID,
        "target_model": original.TARGET_ID,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "float16",
        "batch_size": 1,
        "max_new_tokens": MAX_NEW_TOKENS,
        "draft_lengths": DRAFT_LENGTHS,
        "switch_after_rounds": SWITCH_AFTER_ROUNDS,
        "implementation_sha256": hashlib.sha256(
            Path(implementation.__file__).read_bytes()
        ).hexdigest(),
        "expected_groups": len(CASES) * len(DRAFT_LENGTHS) * len(SWITCH_AFTER_ROUNDS),
        "complete": False,
        "groups": [],
    }

    def save_report():
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    save_report()
    print("报告文件:", output_path)

    for case in CASES:
        print(f"\n提示：{case['name']}")
        inputs = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "你是一个简洁、友好的助手。"},
                {"role": "user", "content": case["prompt"]},
            ],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda")
        prompt_length = inputs["input_ids"].shape[1]
        reference = target.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            repetition_penalty=1.0,
            no_repeat_ngram_size=0,
            temperature=None,
            top_p=None,
            top_k=None,
            eos_token_id=eos,
            pad_token_id=tokenizer.eos_token_id,
            bos_token_id=tokenizer.bos_token_id,
        ).cpu()

        for length in DRAFT_LENGTHS:
            for switch_after in SWITCH_AFTER_ROUNDS:
                controller = ForcedSwitchController(length, switch_after)
                ids, trace = implementation.speculative_greedy_cached(
                    draft,
                    target,
                    inputs["input_ids"],
                    eos_ids,
                    max_new_tokens=MAX_NEW_TOKENS,
                    draft_length=length,
                    verbose=False,
                    profile=False,
                    draft_logits_to_keep=1,
                    controller=controller,
                )
                actual = ids.cpu()
                output_tokens = actual.shape[1] - prompt_length
                record = {
                    "name": case["name"],
                    "prompt": case["prompt"],
                    "draft_length": length,
                    "switch_after_rounds": switch_after,
                    "input_tokens": prompt_length,
                    "output_tokens_including_eos": output_tokens,
                    "output_match": torch.equal(actual, reference),
                    "reference_token_ids": reference[0, prompt_length:].tolist(),
                    "actual_token_ids": actual[0, prompt_length:].tolist(),
                    "trace": trace,
                    "passed": False,
                }
                report["groups"].append(record)
                try:
                    if not record["output_match"]:
                        raise AssertionError("与目标模型参考输出不一致")
                    speculative_rounds, target_steps = check_trace(
                        trace, prompt_length, output_tokens, switch_after
                    )
                    if controller.observed_rounds != speculative_rounds:
                        raise AssertionError("控制器收到的观测轮数不正确")
                    record.update({
                        "speculative_rounds": speculative_rounds,
                        "target_only_steps": target_steps,
                        "fallback_executed": target_steps > 0,
                        "coverage": (
                            "target_only_from_start" if switch_after == 0
                            else "switched_after_speculation" if target_steps > 0
                            else "generation_ended_before_fallback_step"
                        ),
                        "passed": True,
                    })
                except AssertionError as error:
                    record["error"] = str(error)
                    save_report()
                    raise

                save_report()
                print(
                    f"  k={length}，指定 {switch_after} 轮后回退 | "
                    f"一致=True | 推测轮数={speculative_rounds} | "
                    f"目标独立步数={target_steps} | "
                    f"实际执行回退={target_steps > 0}"
                )
                del ids, actual, trace

    passed = sum(g["passed"] for g in report["groups"])
    switched = sum(
        g["coverage"] == "switched_after_speculation" for g in report["groups"]
    )
    report["passed_groups"] = passed
    report["groups_with_actual_transition"] = switched
    report["complete"] = True
    save_report()
    print(f"\n通过：{passed}/{report['expected_groups']}")
    print(f"实际覆盖推测后切换的组合：{switched}")
    print("这是正确性验证，不是速度测试。")
    print("报告已保存:", output_path)


if __name__ == "__main__":
    main()
