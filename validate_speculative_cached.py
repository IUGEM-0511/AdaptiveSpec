import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import speculative_decode as original
from speculative_decode_cached import speculative_greedy_cached
from validate_decoding import CASES


DRAFT_LENGTHS = [1, 2, 4]
MAX_NEW_TOKENS = 32


def compare_tokens(expected, actual):
    """比较完整的新生成 token 序列，记录首次差异。"""
    if expected == actual:
        return {"match": True}

    position = next(
        (
            index
            for index, (left, right) in enumerate(zip(expected, actual))
            if left != right
        ),
        min(len(expected), len(actual)),
    )

    return {
        "match": False,
        "first_difference_new_token": position + 1,
        "expected_token_id": (
            expected[position] if position < len(expected) else None
        ),
        "actual_token_id": (
            actual[position] if position < len(actual) else None
        ),
        "expected_length": len(expected),
        "actual_length": len(actual),
    }


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA GPU")

    tokenizer = AutoTokenizer.from_pretrained(
        original.TARGET_ID,
        cache_dir=original.CACHE_DIR,
    )
    draft_tokenizer = AutoTokenizer.from_pretrained(
        original.DRAFT_ID,
        cache_dir=original.CACHE_DIR,
    )

    if tokenizer.get_vocab() != draft_tokenizer.get_vocab():
        raise ValueError("两个模型的 token 编号映射不同")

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

    records = []
    references = []
    passed = 0

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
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
        "reference": "target.generate, greedy, KV cache enabled",
        "expected_tests": len(CASES) * len(DRAFT_LENGTHS),
        "completed_tests": 0,
        "passed": 0,
        "complete": False,
        "references": references,
        "results": records,
    }

    output_path = Path("results/speculative_cached_validation.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def save_report():
        report["completed_tests"] = len(records)
        report["passed"] = passed
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # 创建本次报告；后续每完成一组便保存一次。
    save_report()

    for case in CASES:
        print(f"\n提示：{case['name']}")

        messages = [
            {"role": "system", "content": "你是一个简洁、友好的助手。"},
            {"role": "user", "content": case["prompt"]},
        ]

        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda")

        input_ids = inputs["input_ids"]
        prompt_length = input_ids.shape[1]

        # 每条提示只生成一次参考答案。
        reference_ids = target.generate(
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
        )

        reference_tokens = reference_ids[0, prompt_length:].tolist()

        references.append({
            "name": case["name"],
            "prompt": case["prompt"],
            "input_tokens": prompt_length,
            "token_ids": reference_tokens,
            "answer": tokenizer.decode(
                reference_tokens,
                skip_special_tokens=True,
            ),
        })

        for draft_length in DRAFT_LENGTHS:
            # 每次调用函数都会创建全新的两份缓存。
            actual_ids, rounds = speculative_greedy_cached(
                draft,
                target,
                input_ids,
                eos_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                draft_length=draft_length,
                verbose=False,
            )

            # 输入前缀也不能被修改。
            assert torch.equal(
                actual_ids[:, :prompt_length], input_ids
            )

            actual_tokens = actual_ids[0, prompt_length:].tolist()
            assert len(actual_tokens) <= MAX_NEW_TOKENS

            comparison = compare_tokens(
                reference_tokens, actual_tokens
            )

            drafted = sum(r["drafted"] for r in rounds)
            accepted = sum(r["accepted"] for r in rounds)
            acceptance_rate = accepted / drafted if drafted else 0.0

            # 不匹配的结果也保存，不通过改提示来避开问题。
            records.append({
                "name": case["name"],
                "draft_length": draft_length,
                "comparison": comparison,
                "output_tokens_including_eos": len(actual_tokens),
                "drafted_tokens": drafted,
                "accepted_tokens": accepted,
                "acceptance_rate": acceptance_rate,
                "target_verification_calls": len(rounds),
                "token_ids": actual_tokens,
                "answer": tokenizer.decode(
                    actual_tokens,
                    skip_special_tokens=True,
                ),
                "rounds": rounds,
            })

            if comparison["match"]:
                passed += 1

            save_report()

            print(
                f"  草稿长度={draft_length} | "
                f"一致={comparison['match']} | "
                f"输出={len(actual_tokens)} token | "
                f"接受率={acceptance_rate:.1%} | "
                f"目标验证={len(rounds)}次"
            )

            if not comparison["match"]:
                print(
                    "    首次差异：第 "
                    f"{comparison['first_difference_new_token']} "
                    "个新 token"
                )

    report["complete"] = True
    save_report()

    total = report["expected_tests"]
    print(f"\n通过：{passed}/{total}")
    print("报告已保存:", output_path)

    if passed != total:
        raise SystemExit(
            "存在输出差异，报告已保留；请先定位差异，再做性能评测。"
        )


if __name__ == "__main__":
    main()