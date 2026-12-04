import contextlib
import io
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from greedy_decode import (
    MODEL_ID,
    CACHE_DIR,
    MAX_NEW_TOKENS,
    greedy_decode,
    greedy_decode_cached,
)


CASES = [
    {
        "name": "chinese",
        "prompt": "请用一句话解释什么是机器学习。",
    },
    {
        "name": "english",
        "prompt": "Explain what a GPU does in one sentence.",
    },
    {
        "name": "code",
        "prompt": "写一个 Python 函数，返回两个整数的最大值。",
    },
    {
        "name": "arithmetic",
        "prompt": "计算 17 + 25，只输出结果。",
    },
    {
        "name": "longer_context",
        "prompt": (
            "项目记录：第一天配置 Python 环境；第二天验证 GPU；"
            "第三天加载语言模型；第四天实现贪心解码；"
            "第五天加入 KV 缓存。"
            "请根据记录回答：第三天和第五天分别完成了什么？"
        ),
    },
]


def compare_ids(expected, actual, prompt_length):
    """记录完整 token 序列的一致性及首次差异。"""
    same = torch.equal(expected, actual)
    result = {"match": same}

    if same:
        return result

    # 转到 CPU，便于记录差异。
    left = expected[0, prompt_length:].tolist()
    right = actual[0, prompt_length:].tolist()

    position = next(
        (i for i, (a, b) in enumerate(zip(left, right)) if a != b),
        min(len(left), len(right)),
    )

    result.update({
        "first_difference_new_token": position + 1,
        "expected_token_id": left[position] if position < len(left) else None,
        "actual_token_id": right[position] if position < len(right) else None,
        "expected_length": len(left),
        "actual_length": len(right),
    })
    return result


def main():
    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA GPU")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        cache_dir=CACHE_DIR,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        device_map="cuda",
        cache_dir=CACHE_DIR,
        use_kernels=False,
    )
    model.eval()

    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id

    eos_ids = set(eos if isinstance(eos, list) else [eos])
    eos_ids.discard(None)

    records = []

    for case in CASES:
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

        prompt_length = inputs["input_ids"].shape[1]

        # 暂时隐藏教学函数的形状打印，只显示每项验证结果。
        with contextlib.redirect_stdout(io.StringIO()):
            uncached = greedy_decode(
                model,
                inputs["input_ids"],
                inputs["attention_mask"],
                eos_ids,
            )
            cached = greedy_decode_cached(
                model,
                inputs["input_ids"],
                inputs["attention_mask"],
                eos_ids,
            )

        with torch.inference_mode():
            reference = model.generate(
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

        cache_check = compare_ids(uncached, cached, prompt_length)
        reference_check = compare_ids(reference, cached, prompt_length)

        record = {
            "name": case["name"],
            "prompt": case["prompt"],
            "input_tokens": prompt_length,
            "cached_vs_uncached": cache_check,
            "cached_vs_generate": reference_check,
            "cached_answer": tokenizer.decode(
                cached[0, prompt_length:],
                skip_special_tokens=True,
            ),
        }
        records.append(record)

        print(
            f"{case['name']}: "
            f"缓存版与无缓存版={cache_check['match']}, "
            f"缓存版与generate={reference_check['match']}"
        )

    passed = sum(
        r["cached_vs_uncached"]["match"]
        and r["cached_vs_generate"]["match"]
        for r in records
    )

    report = {
        "model": MODEL_ID,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "float16",
        "max_new_tokens": MAX_NEW_TOKENS,
        "passed": passed,
        "total": len(records),
        "cases": records,
    }

    output_path = Path("results/decoding_validation.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n通过：{passed}/{len(records)}")
    print(f"报告已保存：{output_path}")

    if passed != len(records):
        raise SystemExit("存在输出差异，请查看报告；暂不进行性能评测。")


if __name__ == "__main__":
    main()