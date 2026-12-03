import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
CACHE_DIR = ".cache/huggingface"
MAX_NEW_TOKENS = 64


@torch.inference_mode()
def greedy_decode(model, input_ids, attention_mask, eos_ids):
    """只支持单条输入的教学版贪心解码，不使用 KV 缓存。"""
    ids = input_ids.clone()
    mask = attention_mask.clone()

    for step in range(MAX_NEW_TOKENS):
        outputs = model(
            input_ids=ids,
            attention_mask=mask,
            use_cache=False,
        )

        # logits 形状：[批大小, 输入长度, 词表大小]
        # 最后一个位置的分数，用来预测下一个 token。
        next_token_scores = outputs.logits[:, -1, :]

        # 选择分数最高的 token，形状为 [1, 1]。
        next_token = next_token_scores.argmax(
            dim=-1,
            keepdim=True,
        )

        if step == 0:
            print("第一次前向计算的 logits 形状:", outputs.logits.shape)
            print("下一个 token 的形状:", next_token.shape)

        # 将新 token 接到序列末尾。
        ids = torch.cat([ids, next_token], dim=1)
        mask = torch.cat(
            [mask, torch.ones_like(next_token)],
            dim=1,
        )

        # 生成结束标记后停止。
        if next_token.item() in eos_ids:
            break

    return ids


def main():
    if not torch.cuda.is_available():
        raise SystemExit("没有检测到 CUDA GPU")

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

    messages = [
        {"role": "system", "content": "你是一个简洁、友好的中文助手。"},
        {"role": "user", "content": "请用一句话解释什么是机器学习。"},
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to("cuda")

    # 模型可能配置一个或多个结束标记。
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id

    eos_ids = set(eos if isinstance(eos, list) else [eos])
    eos_ids.discard(None)

    print("开始手写贪心生成……")
    manual_ids = greedy_decode(
        model,
        inputs["input_ids"],
        inputs["attention_mask"],
        eos_ids,
    )

    # 单独创建配置，避免模型自带的重复惩罚等设置影响比较。
    # 显式设置完整的对照参数，避免继承模型的重复惩罚。
    print("开始 generate() 对照验证……")
    with torch.inference_mode():
        reference_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=1,
            use_cache=False,
            repetition_penalty=1.0,
            no_repeat_ngram_size=0,
            temperature=None,
            top_p=None,
            top_k=None,
            eos_token_id=eos,
            pad_token_id=tokenizer.eos_token_id,
            bos_token_id=tokenizer.bos_token_id,
        )

    prompt_length = inputs["input_ids"].shape[1]

    print("\n手写循环的回答:")
    print(tokenizer.decode(
        manual_ids[0, prompt_length:],
        skip_special_tokens=True,
    ))

    print("\ngenerate() 的回答:")
    print(tokenizer.decode(
        reference_ids[0, prompt_length:],
        skip_special_tokens=True,
    ))

    matched = torch.equal(manual_ids, reference_ids)
    print("\nToken 编号是否完全一致:", matched)

    if not matched:
        raise AssertionError("两种实现输出不同，需要检查差异。")


if __name__ == "__main__":
    main()