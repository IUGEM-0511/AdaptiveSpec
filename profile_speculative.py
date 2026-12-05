import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import speculative_decode as original
from speculative_decode_cached import speculative_greedy_cached
from validate_decoding import CASES


MAX_NEW_TOKENS = 32
DRAFT_LENGTHS = [1, 2, 4]
WARMUP_ROUNDS = 3
REPEATS = 3
PHASES = ["draft", "verify", "accept_and_cache"]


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
    assert tokenizer.get_vocab() == draft_tokenizer.get_vocab()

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

    selected_cases = [
        case for case in CASES
        if case["name"] in {"chinese", "longer_context"}
    ]

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "draft_model": original.DRAFT_ID,
        "target_model": original.TARGET_ID,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "float16",
        "max_new_tokens": MAX_NEW_TOKENS,
        "warmup_rounds": WARMUP_ROUNDS,
        "repeats": REPEATS,
        "extra_gpu_synchronization": True,
        "purpose": "Diagnostic phase timing, not speedup benchmarking",
        "complete": False,
        "cases": [],
    }

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = Path(f"results/speculative_profile_{stamp}.json")
    path.parent.mkdir(parents=True, exist_ok=True)

    def save():
        path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    save()

    for case in selected_cases:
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

        def run(length):
            return speculative_greedy_cached(
                draft,
                target,
                inputs["input_ids"],
                eos_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                draft_length=length,
                verbose=False,
                profile=True,
            )

        print("预热中……")
        for _ in range(WARMUP_ROUNDS):
            for length in DRAFT_LENGTHS:
                ids, trace = run(length)
                assert torch.equal(ids.cpu(), reference)
                del ids, trace

        samples = {length: [] for length in DRAFT_LENGTHS}

        print("诊断测量中……")
        for repeat in range(REPEATS):
            offset = repeat % len(DRAFT_LENGTHS)
            order = DRAFT_LENGTHS[offset:] + DRAFT_LENGTHS[:offset]

            for length in order:
                torch.cuda.synchronize()
                started = time.perf_counter()

                ids, trace = run(length)

                torch.cuda.synchronize()
                wall_seconds = time.perf_counter() - started

                # 正确性检查在计时外执行。
                assert torch.equal(ids.cpu(), reference), (
                    f"{case['name']} / k={length} 输出不一致"
                )

                phase_seconds = {
                    phase: sum(
                        record["timing_seconds"][phase]
                        for record in trace
                    )
                    for phase in PHASES
                }

                samples[length].append({
                    "repeat": repeat + 1,
                    "wall_seconds": wall_seconds,
                    "phase_seconds": phase_seconds,
                    "other_seconds": (
                        wall_seconds - sum(phase_seconds.values())
                    ),
                    "output_match": True,
                    "rounds": trace,
                })
                del ids, trace

        for length in DRAFT_LENGTHS:
            runs = samples[length]
            wall_mean = statistics.mean(
                sample["wall_seconds"] for sample in runs
            )
            phase_means = {
                phase: statistics.mean(
                    sample["phase_seconds"][phase] for sample in runs
                )
                for phase in PHASES
            }
            other_mean = statistics.mean(
                sample["other_seconds"] for sample in runs
            )

            print(f"\n草稿长度={length}，诊断总耗时均值={wall_mean:.3f}秒")
            for phase in PHASES:
                value = phase_means[phase]
                print(
                    f"  {phase:18s}: {value:.3f}秒 "
                    f"({value / wall_mean:.1%})"
                )
            print(
                f"  {'other':18s}: {other_mean:.3f}秒 "
                f"({other_mean / wall_mean:.1%})"
            )

            report["cases"].append({
                "name": case["name"],
                "prompt": case["prompt"],
                "draft_length": length,
                "wall_seconds_mean": wall_mean,
                "phase_seconds_mean": phase_means,
                "other_seconds_mean": other_mean,
                "samples": runs,
            })

        save()

    report["complete"] = True
    save()
    print("\n全部输出检查通过。")
    print("诊断报告已保存:", path)


if __name__ == "__main__":
    main()