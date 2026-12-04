import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

DRAFT_ID = "Qwen/Qwen2.5-0.5B-Instruct"
TARGET_ID = "Qwen/Qwen2.5-1.5B-Instruct"
CACHE_DIR = ".cache/huggingface"

MAX_NEW_TOKENS = 32
DRAFT_LENGTH = 4


@torch.inference_mode()
def predict_ids(model, ids):
    """返回每个输入位置对下一个 token 的贪心预测。"""
    outputs = model(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        use_cache=False,
    )
    return outputs.logits.argmax(dim=-1)


@torch.inference_mode()
def target_greedy(model, input_ids, eos_ids):
    """目标模型独立生成，作为本阶段的正确性对照。"""
    ids = input_ids.clone()

    for _ in range(MAX_NEW_TOKENS):
        next_token = predict_ids(model, ids)[:, -1:]
        ids = torch.cat([ids, next_token], dim=1)

        if next_token.item() in eos_ids:
            break

    return ids


@torch.inference_mode()
def speculative_greedy(draft, target, input_ids, eos_ids):
    """单条、无 padding、无 KV 缓存的教学版推测解码。"""
    ids = input_ids.clone()
    prompt_length = ids.shape[1]
    rounds = []

    while ids.shape[1] - prompt_length < MAX_NEW_TOKENS:
        prefix_length = ids.shape[1]
        remaining = MAX_NEW_TOKENS - (prefix_length - prompt_length)
        draft_limit = min(DRAFT_LENGTH, remaining)

        # 1. 小模型逐个起草 token。
        proposed = ids.clone()
        draft_tokens = []

        for _ in range(draft_limit):
            token = predict_ids(draft, proposed)[:, -1:]
            token_id = token.item()
            draft_tokens.append(token_id)
            proposed = torch.cat([proposed, token], dim=1)

            if token_id in eos_ids:
                break

        k = len(draft_tokens)

        # 2. 目标模型一次前向计算，验证整段草稿。
        predictions = predict_ids(target, proposed)

        # 输入位置 L-1 的输出预测第一个草稿 token。
        # 再往后依次预测剩余草稿，最后一个位置预测 bonus token。
        target_tokens = predictions[
            0, prefix_length - 1:prefix_length + k
        ].tolist()

        # 3. 只接受连续匹配的前缀。
        accepted = 0
        emitted = []
        stopped = False

        for index, draft_token in enumerate(draft_tokens):
            if draft_token != target_tokens[index]:
                break

            emitted.append(draft_token)
            accepted += 1

            if draft_token in eos_ids:
                stopped = True
                break

        # 4. 遇到不匹配时纠正；全匹配时添加 bonus token。
        # 如果已遇到 EOS 或达到长度上限，就不再添加。
        extra_kind = None

        if not stopped and len(emitted) < remaining:
            extra_token = target_tokens[accepted]
            emitted.append(extra_token)
            extra_kind = "bonus" if accepted == k else "correction"

            if extra_token in eos_ids:
                stopped = True

        addition = torch.tensor(
            [emitted],
            dtype=ids.dtype,
            device=ids.device,
        )
        ids = torch.cat([ids, addition], dim=1)

        record = {
            "round": len(rounds) + 1,
            "drafted": k,
            "accepted": accepted,
            "emitted": len(emitted),
            "extra_kind": extra_kind,
            "draft_token_ids": draft_tokens,
            "emitted_token_ids": emitted,
        }
        rounds.append(record)

        print(
            f"第 {record['round']} 轮："
            f"起草 {k}，接受 {accepted}，"
            f"实际输出 {len(emitted)}，"
            f"附加类型 {extra_kind}"
        )

        if stopped:
            break

    return ids, rounds


def main():
    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA GPU")

    print("加载分词器……")
    tokenizer = AutoTokenizer.from_pretrained(
        TARGET_ID, cache_dir=CACHE_DIR
    )
    draft_tokenizer = AutoTokenizer.from_pretrained(
        DRAFT_ID, cache_dir=CACHE_DIR
    )

    # 本实现直接交换 token ID，因此必须检查编号映射。
    if tokenizer.get_vocab() != draft_tokenizer.get_vocab():
        raise ValueError("两个分词器的 token 编号映射不同")

    print("两个模型的 token 编号映射一致。")

    print("加载起草模型……")
    draft = AutoModelForCausalLM.from_pretrained(
        DRAFT_ID,
        dtype=torch.float16,
        device_map="cuda",
        cache_dir=CACHE_DIR,
        use_kernels=False,
    ).eval()

    print("加载目标模型，首次运行需要下载……")
    target = AutoModelForCausalLM.from_pretrained(
        TARGET_ID,
        dtype=torch.float16,
        device_map="cuda",
        cache_dir=CACHE_DIR,
        use_kernels=False,
    ).eval()

    eos = target.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    eos_ids.discard(None)

    prompt = "请用一句话解释什么是机器学习。"
    messages = [
        {"role": "system", "content": "你是一个简洁、友好的助手。"},
        {"role": "user", "content": prompt},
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

    print("\n目标模型独立生成……")
    reference = target_greedy(target, input_ids, eos_ids)

    print("\n推测解码生成……")
    speculative, rounds = speculative_greedy(
        draft, target, input_ids, eos_ids
    )

    reference_tokens = reference[0, prompt_length:].tolist()
    speculative_tokens = speculative[0, prompt_length:].tolist()
    matched = reference_tokens == speculative_tokens

    print("\n目标模型独立回答:")
    print(tokenizer.decode(reference_tokens, skip_special_tokens=True))

    print("\n推测解码回答:")
    print(tokenizer.decode(speculative_tokens, skip_special_tokens=True))

    drafted = sum(r["drafted"] for r in rounds)
    accepted = sum(r["accepted"] for r in rounds)

    print("\n完整 token 序列一致:", matched)
    print("草稿接受率:", f"{accepted / drafted:.1%}")
    print("目标模型独立生成的前向次数:", len(reference_tokens))
    print("推测解码的目标模型前向次数:", len(rounds))

    report = {
        "draft_model": DRAFT_ID,
        "target_model": TARGET_ID,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "float16",
        "use_cache": False,
        "prompt": prompt,
        "max_new_tokens": MAX_NEW_TOKENS,
        "draft_length": DRAFT_LENGTH,
        "match": matched,
        "reference_token_ids": reference_tokens,
        "speculative_token_ids": speculative_tokens,
        "drafted_tokens": drafted,
        "accepted_tokens": accepted,
        "acceptance_rate": accepted / drafted,
        "rounds": rounds,
    }

    path = Path("results/speculative_first_run.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("报告已保存:", path)

    if not matched:
        raise AssertionError(
            "输出不一致；保留报告，检查首次分歧，不要跳过验证。"
        )


if __name__ == "__main__":
    main()